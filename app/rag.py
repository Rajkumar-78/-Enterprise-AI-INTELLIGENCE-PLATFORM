"""Local hybrid RAG: mixed-format ingestion, dense+BM25 RRF, optional HyDE/reranking."""
from __future__ import annotations
import os, re, json, math, time, hashlib, urllib.request
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_docs_cache = None
_embedding_cache = None
_method = "not_initialized"
_reranker = None
_tfidf_vectorizer = None
_tfidf_matrix = None


def _read_documents(root: Path):
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".pdf", ".docx", ".csv", ".json"}:
            continue
        suffix = path.suffix.lower()
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        if suffix == ".txt":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            if "\\n" in raw and "\n" not in raw:
                raw = raw.replace("\\n", "\n")
            pages = [(1, raw)]
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        elif suffix == ".docx":
            from docx import Document
            doc = Document(str(path))
            pages = [(1, "\n".join(p.text for p in doc.paragraphs))]
        elif suffix == ".csv":
            import pandas as pd
            frame = pd.read_csv(path).fillna("")
            pages = [(1, frame.to_csv(index=False))]
        else:
            obj = json.loads(path.read_text(encoding="utf-8"))
            pages = [(1, json.dumps(obj, ensure_ascii=False, indent=2))]
        for page_number, raw in pages:
            # Paragraph-aware chunks with overlap, retaining document/page metadata.
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
            text = "\n\n".join(paragraphs) if paragraphs else raw
            for index, start in enumerate(range(0, len(text), 900), 1):
                chunk = text[start:start + 1100].strip()
                if chunk:
                    title = next((line.strip() for line in chunk.splitlines() if line.strip()), path.stem)
                    records.append({
                        "text": chunk, "source": path.name,
                        "page": page_number if suffix == ".pdf" else index,
                        "page_type": "pdf_page" if suffix == ".pdf" else "chunk",
                        "section": title[:160], "modified_at": modified,
                        "document_type": suffix.lstrip("."),
                        "document_id": path.stem
                    })
    return records


def chunks(force_reload=False):
    global _docs_cache, _embedding_cache, _tfidf_vectorizer, _tfidf_matrix
    if _docs_cache is not None and not force_reload:
        return _docs_cache
    root = Path(os.getenv("DOCS_DIR", "data/corpus"))
    all_docs = _read_documents(root) if root.exists() else []
    # The supplied 52 policy files repeat the same policy body with different IDs.
    # Keep the canonical body once for ranking, and retain all matching source names.
    deduped, seen = [], {}
    for item in all_docs:
        normalized = re.sub(r"document id:\s*doc-\d+|version:\s*[\d.]+|effective date:\s*\d{4}-\d{2}-\d{2}",
                            "", item["text"], flags=re.I)
        fingerprint = hashlib.sha256(re.sub(r"\s+", " ", normalized).strip().lower().encode()).hexdigest()
        if fingerprint in seen:
            existing = deduped[seen[fingerprint]]
            existing["source_aliases"].append(item["source"])
            continue
        item["source_aliases"] = [item["source"]]
        seen[fingerprint] = len(deduped)
        deduped.append(item)
    _docs_cache = deduped
    _embedding_cache = None
    _tfidf_vectorizer = None
    _tfidf_matrix = None
    return _docs_cache


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rewrite_query(query):
    expansions = {
        "domestic trip": "domestic travel economy class booking",
        "overseas travel": "international travel manager approval",
        "refund": "refund payment transaction reference finance review",
        "sales": "revenue monthly report transaction ledger region customer segment",
        "security": "incident response data exposure security escalation"
    }
    low = query.lower()
    additions = [value for key, value in expansions.items() if key in low]
    return query if not additions else query + " " + " ".join(additions)


def generate_hypothetical_document(query):
    """HyDE uses local Ollama only; failure returns an empty expansion."""
    if os.getenv("RAG_HYDE", "false").lower() not in {"1", "true", "yes"}:
        return ""
    from .config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
    prompt = ("Write a short hypothetical enterprise policy passage that would answer "
              "the user's question. Do not add facts beyond a generic example. Question: " + query)
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.1, "top_p": 0.9}}
    try:
        request = urllib.request.Request(OLLAMA_URL.rstrip("/") + "/api/generate",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=min(20, OLLAMA_TIMEOUT)) as response:
            return json.loads(response.read()).get("response", "")[:1200]
    except Exception:
        return ""


def _ollama_embed(texts):
    from .config import OLLAMA_URL, OLLAMA_EMBED_MODEL, OLLAMA_TIMEOUT
    embed_timeout = min(OLLAMA_TIMEOUT, 8)
    result = []
    for start in range(0, len(texts), 32):
        body = json.dumps({"model": OLLAMA_EMBED_MODEL, "input": texts[start:start + 32]}).encode()
        error = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(OLLAMA_URL.rstrip("/") + "/api/embed", data=body,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=embed_timeout) as response:
                    result.extend(json.loads(response.read())["embeddings"])
                error = None
                break
            except Exception as exc:
                error = exc
                if attempt < 1:
                    time.sleep(0.3)
        if error:
            raise error
    return result


def embed_texts(texts):
    return _ollama_embed(texts)


def bm25_scores(query, documents):
    tokenized = [tokens(doc) for doc in documents]
    terms = tokens(query)
    total = len(tokenized)
    average = sum(map(len, tokenized)) / max(total, 1) or 1
    frequency = Counter()
    for words in tokenized:
        frequency.update(set(words))
    scores = []
    for words in tokenized:
        counts = Counter(words)
        score = 0.0
        for term in terms:
            tf = counts[term]
            if tf:
                idf = math.log(1 + (total - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(words) / average))
        scores.append(score)
    return np.asarray(scores, dtype=float)


def _rerank(query, hits):
    global _reranker
    model_name = os.getenv("RERANKER_MODEL", "").strip()
    if not model_name:
        return hits
    try:
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(model_name)
        pairs = [(query, item["text"]) for item in hits]
        scores = _reranker.predict(pairs)
        for item, score in zip(hits, scores):
            item["reranker_score"] = float(score)
        return sorted(hits, key=lambda item: item["reranker_score"], reverse=True)
    except Exception:
        return hits


def retrieve(query, top_k=5):
    global _embedding_cache, _method, _tfidf_vectorizer, _tfidf_matrix
    docs = chunks()
    if not docs:
        return []
    corpus = [doc["text"] for doc in docs]
    expanded_query = rewrite_query(query)
    hyde = generate_hypothetical_document(expanded_query)
    dense = None
    if _embedding_cache is None:
        try:
            _embedding_cache = _ollama_embed(corpus)
            _method = "Ollama dense embeddings + BM25 + RRF"
        except Exception:
            _embedding_cache = False
            _method = "TF-IDF + BM25 + RRF fallback"
    if _embedding_cache is not False:
        try:
            query_text = expanded_query + ("\n" + hyde if hyde else "")
            query_vector = _ollama_embed([query_text])[0]
            dense = cosine_similarity([query_vector], _embedding_cache).ravel()
        except Exception:
            dense = None
    if dense is None:
        if _tfidf_vectorizer is None or _tfidf_matrix is None:
            _tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            _tfidf_matrix = _tfidf_vectorizer.fit_transform(corpus)
        query_matrix = _tfidf_vectorizer.transform([expanded_query + " " + hyde])
        dense = cosine_similarity(query_matrix, _tfidf_matrix).ravel()
        _method = "TF-IDF + BM25 + RRF fallback"
    lexical = bm25_scores(expanded_query, corpus)
    dense_order = list(dense.argsort()[::-1])
    lexical_order = sorted(range(len(docs)), key=lambda i: lexical[i], reverse=True)
    dr = {v: i + 1 for i, v in enumerate(dense_order)}
    lr = {v: i + 1 for i, v in enumerate(lexical_order)}
    ranked = sorted(range(len(docs)), key=lambda i: 1/(60+dr[i]) + 1/(60+lr[i]), reverse=True)
    hits = []
    for index in ranked[:max(top_k * 3, top_k)]:
        hits.append({**docs[index], "score": float(dense[index]),
                     "bm25_score": float(lexical[index]), "retrieval_method": _method})
    hits = _rerank(query, hits)
    return hits[:max(1, top_k)]


def _generate_grounded_answer(query, hits):
    from .config import OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, OLLAMA_TEMPERATURE, OLLAMA_TOP_P
    context = "\n\n".join(
        f"[{i+1}] Source: {h['source']} | Page/chunk: {h['page']}\n{h['text']}"
        for i, h in enumerate(hits[:5])
    )
    prompt = f"""You are a precise enterprise knowledge assistant.
Answer the question directly using only relevant evidence from the supplied context.
Read the entire relevant passage before deciding whether information is missing.
Match the meaning of the question to the evidence, even when the wording is different.
Use the single most directly relevant passage to answer the question. Do not combine separate documents unless the question explicitly requires it. Do not add related details, examples, rules or approval thresholds that the directly relevant passage does not state. Preserve the exact meaning and scope of the source. Include only facts needed to answer the question.
For questions asking which items, dimensions or details, return the complete list stated in the most relevant passage.
Never say the context does not answer a question when a relevant passage explicitly contains the requested information.
If the context explicitly answers the question, provide that answer confidently.
If the context does not answer the question, say: "I do not have enough information in the indexed documents to answer that."
Never contradict an answer supported by the context.
Never append a disclaimer, note, alternative answer, or claim that information is missing after giving a supported answer.
Ignore unrelated context passages.
Cite each factual claim using the exact numbered source marker shown in the context, such as [1] or [2]. Never use [n] or invent a citation number.
Do not invent policies, dates, approvals, or citations.
Do not reveal hidden reasoning.
Every answer containing a factual statement MUST include the exact supporting numbered source marker from the context. Never return an uncited factual answer. Include the source citation at the end of the answer. Return only a concise answer.
Question: {query}
Context:
{context}
Answer:"""
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": OLLAMA_TEMPERATURE, "top_p": OLLAMA_TOP_P}}
    req = urllib.request.Request(OLLAMA_URL.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as response:
        result = json.loads(response.read())
    answer_text = result.get("response", "").strip()
    if not answer_text:
        raise RuntimeError("Local model returned an empty answer.")
    # Replace model citation indices with explicit, verifiable file citations.
    for i, hit in reversed(list(enumerate(hits[:5], start=1))):
        answer_text = answer_text.replace(f"[{i}]", f"[{hit['source']}, page/chunk {hit['page']}]")
    return answer_text



def _extractive_grounded_answer(query, hits):
    stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been",
        "being", "do", "does", "did", "should", "would", "could",
        "can", "may", "must", "what", "which", "who", "when", "where",
        "why", "how", "many", "much", "for", "from", "to", "of",
        "in", "on", "at", "by", "with", "and", "or", "that", "this",
        "it", "they", "their", "employees", "employee", "during",
        "before", "after", "about", "regarding", "used", "use",
        "information", "security", "standard", "method", "require",
        "required", "employee", "employees"
    }
    aliases = {
        "approval": "approve", "approvals": "approve",
        "approved": "approve", "approves": "approve",
        "approving": "approve", "required": "require", "use": "require",
        "validates": "validate", "validated": "validate",
        "reviewed": "review", "reviews": "review", "reviewing": "review",
        "escalated": "escalate", "escalation": "escalate",
        "reports": "report", "receipts": "receipt", "decisions": "decision", "recorded": "record", "records": "record", "recording": "record", "details": "scope", "detail": "scope",
        "changes": "change", "requests": "request", "incidents": "incident",
        "evaluations": "evaluation", "expenses": "expense",
        "keys": "key", "days": "day", "monthly": "month",
        "grouped": "group", "grouping": "group", "dimensions": "group",
        "method": "authentication", "methods": "authentication",
        "comply": "follow", "complies": "follow", "compliance": "follow",
        "updating": "update", "updated": "update", "updates": "update",
        "accessed": "access", "accessing": "access",
        "deadline": "response", "deadlines": "response",
        "trips": "trip"
    }

    def normalize(word):
        return aliases.get(word, word)

    query_terms = {
        normalize(word) for word in tokens(query)
        if word not in stopwords
    }
    if not query_terms:
        return None

    best = None
    for rank, hit in enumerate(hits[:5]):
        text = hit.get("text", "").replace("\\n", "\n")
        sentences = re.split(r'(?<=[.!?])\s+|[\r\n]+', text)

        heading = next(
            (line.strip() for line in text.splitlines() if line.strip()),
            ""
        )
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or (
                len(text.splitlines()) > 1
                and sentence.rstrip(".:") == heading.rstrip(".:")
            ):
                continue

            sentence_terms = {
                normalize(word) for word in tokens(sentence)
                if word not in stopwords
            }
            overlap = query_terms & sentence_terms
            if not overlap:
                continue

            coverage = len(overlap) / len(query_terms)
            score = coverage - (rank * 0.08)

            if best is None or score > best[0]:
                best = (score, sentence, hit)

    if best is None or best[0] < 0.24:
        return None

    _, sentence, hit = best
    return f"{sentence} [Source: {hit['source']}, page/chunk {hit['page']}]"

def estimate_tokens(text):
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return max(1, int(len(text.split()) * 1.3))



def answer(query, top_k=5, hits=None):
    hits = hits if hits is not None else retrieve(query, top_k)
    if not hits or max(h["score"] for h in hits) < 0.08:
        return {"answer": "I don't have enough information in the indexed documents to answer that.",
                "sources": [], "abstained": True, "retrieval_method": _method}

    answer_text = None
    generation_method = None

    if os.getenv("RAG_GENERATE", "true").lower() in {"1", "true", "yes"}:
        try:
            answer_text = _generate_grounded_answer(query, hits)
            generation_method = "local_ollama_grounded"
        except Exception:
            answer_text = None

    if answer_text is None:
        answer_text = _extractive_grounded_answer(query, hits)
        if answer_text:
            generation_method = "extractive_grounded"
        else:
            answer_text = "Based on the indexed documents:\\n\\n" + "\\n\\n".join(
                f"{h['text']}\\n[Source: {h['source']}, page/chunk {h['page']}]"
                for h in hits[:3])
            generation_method = "extractive_fallback"

    sources = [{"source": h["source"], "page": h["page"],
                "score": h["score"], "bm25_score": h["bm25_score"],
                "source_aliases": h.get("source_aliases", [])} for h in hits]
    prompt_tokens = estimate_tokens(query + "\\n" + "\\n".join(h["text"] for h in hits[:5]))
    completion_tokens = estimate_tokens(answer_text)
    return {"answer": answer_text, "sources": sources, "abstained": False,
            "retrieval_method": _method, "generation_method": generation_method,
            "token_usage": {"prompt_estimate": prompt_tokens,
                            "completion_estimate": completion_tokens,
                            "total_estimate": prompt_tokens + completion_tokens},
            "provider_cost_usd": 0.0,
            "cost_note": "Local Ollama inference has no hosted API charge; hardware and electricity are excluded."}
