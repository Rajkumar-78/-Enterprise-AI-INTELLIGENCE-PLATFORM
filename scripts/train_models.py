from pathlib import Path
import sys, json
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.ml import train
from app.tickets import train_ticket_model, evaluate_ticket_model

if __name__ == "__main__":
    churn_revenue_metrics = train()
    train_ticket_model()
    ticket_metrics = evaluate_ticket_model()
    print(json.dumps({
        "customer_models": churn_revenue_metrics,
        "ticket_model_evaluation": {
            "accuracy": ticket_metrics["accuracy"],
            "macro_f1": ticket_metrics["macro_f1"],
            "dataset_rows": ticket_metrics["dataset_rows"]
        }
    }, indent=2))
