from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.rag import chunks
print(f"Indexed corpus is loaded on demand. Document chunks available: {len(chunks())}")
