from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.analytics import make_eda
from pathlib import Path
Path("artifacts").mkdir(exist_ok=True)
make_eda()
print("EDA complete. See reports/ and artifacts/clean_merged.csv")
