import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("API_KEY", "local-dev-key")
DATABASE_PATH = os.getenv("DATABASE_PATH", "data/platform.db")
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DOCS_DIR = os.getenv("DOCS_DIR", "data/corpus")
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
REPORTS_DIR = os.getenv("REPORTS_DIR", "reports")
MAX_AGENT_ITERATIONS = min(15, max(1, int(os.getenv("MAX_AGENT_ITERATIONS", "15"))))
MAX_RUNS_PER_HOUR = int(os.getenv("MAX_RUNS_PER_HOUR", "100"))
MAX_AGENT_RUNS_PER_HOUR = int(os.getenv("MAX_AGENT_RUNS_PER_HOUR", "5"))
MAX_AGENT_TOKEN_BUDGET = int(os.getenv("MAX_AGENT_TOKEN_BUDGET", "1200"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "90"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0"))
OLLAMA_TOP_P = float(os.getenv("OLLAMA_TOP_P", "0.9"))
