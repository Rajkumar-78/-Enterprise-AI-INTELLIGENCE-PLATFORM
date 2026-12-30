# Assessment Status

- Automated tests: Previously passed (35 tests).
- Database connection: Verified.
- LLM streaming: Implemented.
- RAGAS faithfulness: 0.72; target: 0.85 (not yet achieved).
- Local Ollama models are used.
- Sample data is used for demonstration.

## Run the application

python -m uvicorn app.main:app --reload

## Run tests

python -m pytest -q
