from pathlib import Path
import json
import urllib.request
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, OLLAMA_TOP_P
from app.rag import retrieve, answer

QUESTIONS = ROOT / "data" / "evaluation" / "golden_questions.json"
REPORTS = ROOT / "reports"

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

def judge_faithfulness(question, response, context):
    prompt = f"""You are a careful factual-grounding evaluator.
Evaluate only factual claims actually asserted by the answer.
Use only the supplied context. Do not use outside knowledge.

Important rules:
- A clear statement that the documents do not contain enough information is an abstention, not a factual claim. Return an empty claims list for it.
- Evaluate negative statements correctly. For example, "Do not share personal data in public channels" is supported when the context explicitly prohibits sharing.
- Do not treat a correct paraphrase as unsupported merely because its wording differs.
- Split answers into individual factual claims.
- Mark a claim supported only if the context directly supports its meaning.
- For each supported claim, include a short exact evidence quotation from the context.
- If unsupported, explain briefly why.
- Ignore citation formatting and source labels.
- Return valid JSON only:
{{"claims":[{{"claim":"claim text","supported":true,"evidence":"exact context quotation","reason":"brief explanation"}}]}}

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
    if not isinstance(claims, list):
        raise ValueError("Evaluator returned invalid claims.")

    if not claims:
        return {
            "score": None,
            "supported_claims": 0,
            "total_claims": 0,
            "claims": [],
            "status": "no_factual_claims"
        }

    supported = sum(
        1 for claim in claims
        if isinstance(claim, dict) and claim.get("supported") is True
    )
    return {
        "score": supported / len(claims),
        "supported_claims": supported,
        "total_claims": len(claims),
        "claims": claims,
        "status": "scored"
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
            response = generated.get("answer", "").strip()

            context = "\n\n".join(
                f"Source: {hit['source']}\n{hit['text']}"
                for hit in hits
            )

            abstained = bool(generated.get("abstained")) or is_abstention(response)

            if abstained:
                evaluation = {
                    "score": None,
                    "supported_claims": 0,
                    "total_claims": 0,
                    "claims": [],
                    "status": "abstained"
                }
            else:
                evaluation = judge_faithfulness(question, response, context)

            results.append({
                "question": question,
                "answer": response,
                "generation_method": generated.get("generation_method", "unknown"),
                "abstained": abstained,
                "evaluation_status": evaluation["status"],
                "faithfulness_score": evaluation["score"],
                "supported_claims": evaluation["supported_claims"],
                "total_claims": evaluation["total_claims"],
                "claims": evaluation["claims"],
                "sources": [hit["source"] for hit in hits]
            })

            if evaluation["score"] is None:
                print("  Abstention: not included in factual-claim score", flush=True)
            else:
                print(
                    f"  Faithfulness: {evaluation['score']:.3f} "
                    f"({evaluation['supported_claims']}/{evaluation['total_claims']})",
                    flush=True
                )

        except Exception as exc:
            errors.append({"question": question, "error": str(exc)})
            print(f"  ERROR: {exc}", flush=True)

    scored = [
        row["faithfulness_score"]
        for row in results
        if row["faithfulness_score"] is not None
    ]
    abstentions = sum(1 for row in results if row["abstained"])
    average = sum(scored) / len(scored) if scored else 0.0
    target = 0.85

    report = {
        "evaluation_type": "local_llm_judge_faithfulness",
        "evaluator_model": OLLAMA_MODEL,
        "answer_model": OLLAMA_MODEL,
        "dataset_size": len(questions),
        "evaluated": len(results),
        "failed": len(errors),
        "scored_answers": len(scored),
        "abstentions": abstentions,
        "abstention_rate": abstentions / len(results) if results else 0.0,
        "average_faithfulness": average,
        "target_faithfulness": target,
        "target_met": bool(scored) and not errors and average >= target,
        "score_note": "Local LLM-judge estimate on non-abstained answers; not an official RAGAS metric.",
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
        f"- Scored answers: {len(scored)}",
        f"- Abstentions: {abstentions}",
        f"- Abstention rate: {report['abstention_rate']:.3f}",
        f"- Average faithfulness (non-abstained): {average:.3f}",
        f"- Target: {target:.2f}",
        f"- Target met: {'Yes' if report['target_met'] else 'No'}",
        "",
        "**Note:** Local LLM-judge estimate, not an official RAGAS metric. Abstentions are reported separately and excluded from factual-claim scoring.",
        "",
        "## Individual results",
        ""
    ]

    for row in results:
        score_text = (
            "Not scored (abstention)"
            if row["faithfulness_score"] is None
            else f"{row['faithfulness_score']:.3f}"
        )
        lines.extend([
            f"### {row['question']}",
            f"- Faithfulness: {score_text}",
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
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in ("results", "errors")
    }, indent=2))

if __name__ == "__main__":
    main()
