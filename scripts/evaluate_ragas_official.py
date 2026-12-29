from pathlib import Path
import asyncio
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import AsyncOpenAI
import instructor
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from app.config import OLLAMA_URL
from app.rag import retrieve, answer

QUESTIONS = ROOT / "data" / "evaluation" / "golden_questions.json"
REPORTS = ROOT / "reports"
MODEL = "qwen2.5:3b"
TARGET = 0.85

ABSTENTION_PHRASES = (
    "i do not have enough information",
    "i don't have enough information",
    "not enough information in the indexed documents",
    "cannot determine from the provided context",
    "the provided context does not contain",
)

def is_abstention(response):
    text = response.strip().lower()
    return any(phrase in text for phrase in ABSTENTION_PHRASES)

async def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    client = AsyncOpenAI(
        api_key="ollama",
        base_url=OLLAMA_URL.rstrip("/") + "/v1",
        timeout=180
    )
    llm = llm_factory(
        MODEL,
        provider="openai",
        client=client,
        mode=instructor.Mode.MD_JSON,
        max_tokens=4096,
        temperature=0
    )
    metric = Faithfulness(llm=llm)

    results = []
    errors = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{len(questions)}] {question}", flush=True)

        try:
            hits = retrieve(question, top_k=5)
            generated = answer(question, top_k=5, hits=hits)
            response = generated.get("answer", "").strip()

            contexts = [
                f"Source: {hit['source']}\n{hit['text']}"
                for hit in hits
                if hit.get("text")
            ]

            abstained = (
                bool(generated.get("abstained"))
                or is_abstention(response)
            )

            if abstained:
                results.append({
                    "question": question,
                    "answer": response,
                    "status": "abstained",
                    "faithfulness_score": None,
                    "sources": [hit["source"] for hit in hits]
                })
                print("  Abstention: reported separately", flush=True)
                continue

            if not response or not contexts:
                raise ValueError("Missing answer or retrieved context.")

            score_result = await metric.ascore(
                user_input=question,
                response=response,
                retrieved_contexts=contexts
            )
            score = float(score_result.value)

            if not 0 <= score <= 1:
                raise ValueError(f"Invalid RAGAS score: {score}")

            results.append({
                "question": question,
                "answer": response,
                "status": "scored",
                "faithfulness_score": score,
                "sources": [hit["source"] for hit in hits]
            })
            print(f"  Official RAGAS Faithfulness: {score:.3f}", flush=True)

        except Exception as exc:
            errors.append({
                "question": question,
                "error": str(exc)
            })
            print(f"  ERROR: {exc}", flush=True)

    scored = [
        row["faithfulness_score"]
        for row in results
        if row["faithfulness_score"] is not None
    ]
    abstentions = sum(row["status"] == "abstained" for row in results)
    average = sum(scored) / len(scored) if scored else 0.0

    report = {
        "evaluation_type": "official_ragas_faithfulness",
        "ragas_version": "0.4.4",
        "evaluator_model": MODEL,
        "answer_model": "llama3.2:latest",
        "dataset_size": len(questions),
        "evaluated": len(results),
        "scored_answers": len(scored),
        "abstentions": abstentions,
        "failed": len(errors),
        "average_faithfulness": average,
        "target_faithfulness": TARGET,
        "target_met": bool(scored) and not errors and average >= TARGET,
        "score_note": "Official RAGAS 0.4.4 Faithfulness metric. Abstentions are reported separately and excluded from the average.",
        "results": results,
        "errors": errors
    }

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "ragas_faithfulness_official.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    lines = [
        "# Official RAGAS Faithfulness Evaluation",
        "",
        f"- RAGAS version: {report['ragas_version']}",
        f"- Evaluation metric: Faithfulness",
        f"- Evaluator model: {MODEL}",
        f"- Golden questions: {len(questions)}",
        f"- Evaluated: {len(results)}",
        f"- Successfully scored: {len(scored)}",
        f"- Abstentions: {abstentions}",
        f"- Failures: {len(errors)}",
        f"- Average official RAGAS Faithfulness: {average:.4f}",
        f"- Target: {TARGET:.2f}",
        f"- Target met: {'Yes' if report['target_met'] else 'No'}",
        "",
        report["score_note"],
        "",
        "## Individual results",
        ""
    ]

    for row in results:
        score = row["faithfulness_score"]
        score_text = "Not scored (abstention)" if score is None else f"{score:.4f}"
        lines.extend([
            f"### {row['question']}",
            f"- Status: {row['status']}",
            f"- Faithfulness: {score_text}",
            f"- Sources: {', '.join(row['sources'])}",
            ""
        ])

    if errors:
        lines.extend(["## Evaluation errors", ""])
        for error in errors:
            lines.append(f"- {error['question']}: {error['error']}")

    (REPORTS / "ragas_faithfulness_official.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\nFINAL OFFICIAL RAGAS RESULT")
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in ("results", "errors")
    }, indent=2))

    await client.close()

if __name__ == "__main__":
    asyncio.run(main())




