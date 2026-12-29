from pathlib import Path
import json
import urllib.request
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import (
    OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT,
    OLLAMA_TEMPERATURE, OLLAMA_TOP_P
)
from app.rag import retrieve, answer

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "evaluation" / "golden_questions.json"
REPORTS = ROOT / "reports"

def judge_faithfulness(question, response, context):
    prompt = f"""You are a strict factual-grounding evaluator.
Check every factual claim in the answer against the supplied context.
A claim is supported only when the context directly supports it.
Do not use outside knowledge.
Ignore citations and source labels when identifying factual claims.
Do not penalize an answer for being concise.
Return valid JSON only in this format:
{{"claims":[{{"claim":"short factual claim","supported":true}}]}}

Question:
{question}

Context:
{context}

Answer:
{response}
"""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "top_p": OLLAMA_TOP_P}
    }
    request = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as result:
        data = json.loads(result.read())
    evaluation = json.loads(data["response"])
    claims = evaluation.get("claims", [])
    if not isinstance(claims, list) or not claims:
        raise ValueError("Evaluator returned no factual claims.")
    supported = sum(1 for claim in claims if claim.get("supported") is True)
    return {
        "score": supported / len(claims),
        "supported_claims": supported,
        "total_claims": len(claims),
        "claims": claims
    }

def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    results = []
    errors = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{index}/{len(questions)}] {question}", flush=True)

        try:
            hits = retrieve(question, top_k=5)
            generated = answer(question, top_k=5)
            context = "\n\n".join(
                f"Source: {hit['source']}\n{hit['text']}"
                for hit in hits
            )

            if generated.get("abstained"):
                response = generated["answer"]
            else:
                response = generated["answer"]

            evaluation = judge_faithfulness(question, response, context)
            results.append({
                "question": question,
                "answer": response,
                "generation_method": generated.get("generation_method", "abstained"),
                "abstained": generated.get("abstained", False),
                "faithfulness_score": evaluation["score"],
                "supported_claims": evaluation["supported_claims"],
                "total_claims": evaluation["total_claims"],
                "claims": evaluation["claims"],
                "sources": [hit["source"] for hit in hits]
            })
            print(
                f"  Faithfulness: {evaluation['score']:.3f} "
                f"({evaluation['supported_claims']}/{evaluation['total_claims']})",
                flush=True
            )
        except Exception as exc:
            errors.append({"question": question, "error": str(exc)})
            print(f"  ERROR: {exc}", flush=True)

    scores = [row["faithfulness_score"] for row in results]
    average = sum(scores) / len(scores) if scores else 0.0
    target = 0.85

    report = {
        "evaluation_type": "local_llm_judge_faithfulness",
        "evaluator_model": OLLAMA_MODEL,
        "answer_model": OLLAMA_MODEL,
        "dataset_size": len(questions),
        "evaluated": len(results),
        "failed": len(errors),
        "average_faithfulness": average,
        "target_faithfulness": target,
        "target_met": bool(scores) and not errors and average >= target,
        "score_note": "Local LLM-judge estimate; not an official RAGAS metric.",
        "results": results,
        "errors": errors
    }

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "rag_faithfulness_local.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Local RAG Faithfulness Evaluation",
        "",
        f"- Evaluation type: {report['evaluation_type']}",
        f"- Evaluator model: {OLLAMA_MODEL}",
        f"- Questions: {len(questions)}",
        f"- Evaluated successfully: {len(results)}",
        f"- Failed: {len(errors)}",
        f"- Average faithfulness: {average:.3f}",
        f"- Target: {target:.2f}",
        f"- Target met: {'Yes' if report['target_met'] else 'No'}",
        "",
        "**Note:** This is a local LLM-judge estimate, not an official RAGAS score.",
        "",
        "## Individual results",
        ""
    ]
    for row in results:
        lines.extend([
            f"### {row['question']}",
            f"- Faithfulness: {row['faithfulness_score']:.3f}",
            f"- Generation: {row['generation_method']}",
            f"- Claims supported: {row['supported_claims']}/{row['total_claims']}",
            f"- Sources: {', '.join(row['sources'])}",
            ""
        ])
    if errors:
        lines.extend(["## Evaluation errors", ""])
        for error in errors:
            lines.append(f"- {error['question']}: {error['error']}")

    (REPORTS / "rag_faithfulness_local.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("\nFINAL RESULT")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("results", "errors")}, indent=2))

if __name__ == "__main__":
    main()
