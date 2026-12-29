from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
"""Evaluate hybrid retrieval against the 30 supplied golden questions."""
import json, os
from pathlib import Path
os.environ.setdefault("RAG_HYDE", "false")
from app.rag import retrieve
import app.rag as rag_module

questions = json.loads(Path("data/evaluation/golden_questions.json").read_text(encoding="utf-8"))
rows, reciprocal_ranks, recall_hits = [], [], []
for item in questions:
    results = retrieve(item["question"], top_k=5)
    expected = item["expected_source"].lower()
    ranks = []
    for rank, hit in enumerate(results, start=1):
        candidates = [hit["source"], *hit.get("source_aliases", [])]
        if any(expected in source.lower() for source in candidates):
            ranks.append(rank)
            break
    reciprocal_ranks.append(1 / ranks[0] if ranks else 0)
    recall_hits.append(bool(ranks))
    rows.append({"question": item["question"], "expected_source": expected,
                 "hit_at_5": bool(ranks), "rank": ranks[0] if ranks else None,
                 "retrieved": [hit["source"] for hit in results]})

report = {
    "dataset_size": len(questions),
    "retrieval_method": rag_module._method,
    "hit_rate_at_5": sum(recall_hits) / max(1, len(recall_hits)),
    "mrr_at_5": sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)),
    "results": rows,
    "ragas": {
        "status": "not_run",
        "reason": "RAGAS faithfulness requires a configured evaluator LLM and reference answers; no score is fabricated.",
        "target_faithfulness": 0.85
    }
}
Path("reports").mkdir(exist_ok=True)
Path("reports/rag_retrieval_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
Path("reports/rag_retrieval_evaluation.md").write_text(
    "# RAG Retrieval Evaluation\n\n"
    f"- Questions: {report['dataset_size']}\n"
    f"- Hit rate @5: {report['hit_rate_at_5']:.3f}\n"
    f"- MRR @5: {report['mrr_at_5']:.3f}\n"
    "- RAGAS faithfulness: not run; evaluator LLM/reference answer configuration is required.\n",
    encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k != "results"}, indent=2))
