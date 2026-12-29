from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.advanced_nlp import run_optional_experiments
import json
print(json.dumps(run_optional_experiments(), indent=2))
