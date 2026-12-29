from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.tickets import evaluate_ticket_model
import json
print(json.dumps(evaluate_ticket_model(), indent=2))
