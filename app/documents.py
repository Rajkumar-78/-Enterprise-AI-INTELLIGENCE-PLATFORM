import re
import json
import urllib.request
from io import BytesIO
from pathlib import Path

import spacy
from pydantic import BaseModel, Field, ValidationError
from typing import Optional
from pypdf import PdfReader
from docx import Document

try:
    NLP = spacy.load("en_core_web_sm")
except (OSError, ImportError):
    NLP = None

class DocumentAnalysisSchema(BaseModel):
    document_type: str
    candidate_name: str | None = None
    email: str | None = None
    skills: list[str] = Field(default_factory=list)
    job_suitability_score: int = Field(ge=0, le=100)
    score_type: str = "keyword_coverage_heuristic_not_a_hiring_decision"
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    reasoning: str
    word_count: int = Field(ge=0)
    entities: list[dict] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    monetary_amounts: list[str] = Field(default_factory=list)
    email_addresses: list[str] = Field(default_factory=list)
    ner_enabled: bool
    llm_used: bool
    analysis_method: str


SKILL_LIST = [
    "python", "sql", "machine learning", "project management",
    "communication", "fastapi", "pytorch", "excel",
    "deep learning", "data analysis", "scikit-learn",
    "tensorflow", "java", "javascript", "aws", "azure",
    "docker", "kubernetes", "power bi", "tableau"
]

def extract_file_text(content, filename):
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if extension == ".docx":
        document = Document(BytesIO(content))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    if extension == ".txt":
        return content.decode("utf-8-sig", errors="replace")

    raise ValueError("Unsupported file. Upload PDF, DOCX or TXT.")


def _llm_enrich(text, base_result):
    from .config import (OLLAMA_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT,
                        OLLAMA_TEMPERATURE, OLLAMA_TOP_P)

    prompt = f"""Analyze the document and return only valid JSON.
Use only facts explicitly stated in the document. Never invent qualifications,
experience, achievements, skills, employers, or personal details.
Return exactly these fields:
{{
  "candidate_name": null,
  "strengths": [],
  "gaps": [],
  "reasoning": ""
}}
For strengths, list up to 5 specific skills or strengths supported by the text.
For gaps, always provide at least one useful observation. If no target job
description is supplied, state that job-specific requirements cannot be assessed.
Do not describe something as missing unless the document supports that conclusion.
Reasoning must be a concise explanation based on evidence in the document.
Keep candidate_name null if the name is uncertain.
Few-shot format example:
Input: "Asha Rao\\nPython and SQL experience"
Output: {{"candidate_name":"Asha Rao","strengths":["Python","SQL"],"gaps":["Role requirements were not supplied."],"reasoning":"The text explicitly lists Python and SQL."}}
Never infer protected characteristics or make a hiring decision.
Document type: {base_result["document_type"]}
Document:
{text[:12000]}
"""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": OLLAMA_TEMPERATURE, "top_p": OLLAMA_TOP_P}
    }
    request = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=OLLAMA_TIMEOUT) as response:
            raw = json.loads(response.read().decode("utf-8"))
        result = json.loads(raw.get("response", "{}"))
        if not isinstance(result, dict):
            return None
        cleaned = {}
        name = result.get("candidate_name")
        if isinstance(name, str) and 1 <= len(name.strip()) <= 100:
            cleaned["candidate_name"] = name.strip()
        for field in ("strengths", "gaps"):
            value = result.get(field)
            if isinstance(value, list):
                cleaned[field] = [
                    item.strip()[:300] for item in value
                    if isinstance(item, str) and item.strip()
                ][:8]
        reasoning = result.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            cleaned["reasoning"] = reasoning.strip()[:1500]
        return cleaned or None
    except Exception:
        return None

def analyze(text, document_type="resume"):
    if not isinstance(text, str) or len(text.strip()) < 10:
        raise ValueError("Document text must contain at least 10 characters.")

    text = text[:20000]
    lower_text = text.lower()

    words = re.findall(r"[A-Za-z][A-Za-z0-9+.#-]*", text)
    emails = [e.rstrip(".,;:!?") for e in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)]
    dates = re.findall(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"\d{4}-\d{2}-\d{2}|"
        r"\d{4}\s*(?:-|to)\s*\d{4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\s+\d{4})\b",
        text,
        re.IGNORECASE
    )
    amounts = re.findall(
        r"(?:â‚¹|Rs\.?|INR|\$|USD|â‚¬|Â£)\s?\d[\d,]*(?:\.\d{1,2})?",
        text,
        re.IGNORECASE
    )

    skills = [skill for skill in SKILL_LIST if skill in lower_text]

    entities = []
    if NLP:
        doc = NLP(text[:20000])
        for entity in doc.ents:
            entities.append({
                "text": entity.text,
                "label": entity.label_,
                "description": spacy.explain(entity.label_) or entity.label_
            })

    people = []
    if document_type.lower() == "resume":
        for line in text.splitlines()[:8]:
            candidate = line.strip(" \t|:-")
            if not candidate or "@" in candidate or re.search(
                r"\b(phone|email|mobile|address|linkedin|github)\b",
                candidate, re.IGNORECASE
            ):
                continue
            candidate = re.sub(r"\s+", " ", candidate)
            if re.fullmatch(
                r"(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
                r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){1,3}|"
                r"[A-Z][A-Z .'-]{2,40})",
                candidate
            ):
                people = [candidate.title() if candidate.isupper() else candidate]
                break

    if not people:
        people = [
            e["text"] for e in entities
            if e["label"] == "PERSON"
            and len(e["text"].split()) >= 2
            and "@" not in e["text"]
        ]

    technology_terms = {
        "python", "java", "javascript", "react", "node.js", "sql",
        "fastapi", "pytorch", "tensorflow", "nlp", "opencv", "html",
        "css", "spring", "docker", "kubernetes", "excel", "aws",
        "azure", "power bi", "tableau", "scikit-learn", "machine learning"
    }

    def is_technology_entity(value):
        normalized = value.strip().lower()
        return (
            normalized in technology_terms
            or any(term in normalized for term in technology_terms)
        )

    organizations = list(dict.fromkeys(
        e["text"] for e in entities
        if e["label"] == "ORG"
        and not is_technology_entity(e["text"])
        and "@" not in e["text"]
    ))
    locations = list(dict.fromkeys(
        e["text"] for e in entities
        if e["label"] in ["GPE", "LOC"]
        and not is_technology_entity(e["text"])
    ))

    score = min(100, 35 + len(skills) * 5)

    result = {
        "document_type": document_type,
        "candidate_name": people[0] if people else "Not reliably identified",
        "email": emails[0] if emails else None,
        "skills": skills,
        "job_suitability_score": score,
        "score_type": "keyword_coverage_heuristic_not_a_hiring_decision",
        "strengths": skills[:5],
        "gaps": [
            "Validate experience and qualifications against the actual role.",
            "Review the original document before making any decision."
        ],
        "reasoning": (
            "Transparent keyword-based assessment. The suitability score "
            "is a heuristic, not an employment decision."
        ),
        "word_count": len(words),
        "entities": entities,
        "organizations": organizations,
        "locations": locations,
        "dates": list(dict.fromkeys(dates)),
        "monetary_amounts": list(dict.fromkeys(amounts)),
        "email_addresses": list(dict.fromkeys(emails)),
        "ner_enabled": NLP is not None,
        "llm_used": False,
        "analysis_method": "spaCy NER and deterministic keyword extraction"
    }


    llm_result = _llm_enrich(text, result)
    if llm_result:
        llm_name = llm_result.get("candidate_name")
        if llm_name and llm_name.casefold() in text.casefold():
            result["candidate_name"] = llm_name
        if llm_result.get("strengths"):
            result["strengths"] = llm_result["strengths"]
        if llm_result.get("gaps"):
            result["gaps"] = llm_result["gaps"]
        if llm_result.get("reasoning"):
            result["reasoning"] = llm_result["reasoning"]
        result["llm_used"] = True
        result["analysis_method"] = "Llama 3.2 structured analysis with spaCy NER"

    try:
        return DocumentAnalysisSchema.model_validate(result).model_dump()
    except ValidationError as exc:
        raise ValueError(f"Document analysis failed schema validation: {exc}") from exc


def analyze_file(content, filename, document_type="resume"):
    text = extract_file_text(content, filename)

    if not text.strip():
        raise ValueError("No readable text found in the uploaded document.")

    result = analyze(text, document_type)
    result["filename"] = Path(filename).name
    result["file_type"] = Path(filename).suffix.lower()
    result["extracted_text_length"] = len(text)
    return result

