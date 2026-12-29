import json
import asyncio
import instructor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from app.config import OLLAMA_URL
from app.rag import retrieve, answer

async def main():
    q = json.loads(Path("data/evaluation/golden_questions.json").read_text(encoding="utf-8"))[0]["question"]
    h = retrieve(q, top_k=5)
    a = answer(q, top_k=5)
    contexts = [f"Source: {x['source']}\n{x['text']}" for x in h if x.get("text")]

    client = AsyncOpenAI(api_key="ollama", base_url=OLLAMA_URL.rstrip("/") + "/v1", timeout=180)
    llm = llm_factory("llama3.2:latest", provider="openai", client=client, mode=instructor.Mode.JSON, temperature=0)
    metric = Faithfulness(llm=llm)

    print("QUESTION:", q)
    print("ANSWER:", a.get("answer", ""))
    score = await metric.ascore(user_input=q, response=a.get("answer", ""), retrieved_contexts=contexts)
    print("FAITHFULNESS:", score.value)
    await client.close()

asyncio.run(main())
