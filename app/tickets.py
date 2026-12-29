"""Ticket NLP baseline plus rule-based attributes and optional spaCy NER."""
import os, re, joblib
try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
except Exception:
    _NLP = None
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAIN = [
    ("Cannot login to my account after password reset", "technical"),
    ("App crashes when I open reports", "technical"),
    ("Please refund my last payment", "billing"),
    ("I was charged twice this month", "billing"),
    ("How can I change my subscription plan", "account"),
    ("Please update my company address", "account"),
    ("The delivery is late and I am unhappy", "delivery"),
    ("Package has not arrived yet", "delivery"),
    ("Payment failed at checkout", "billing"),
    ("I cannot access dashboard", "technical")
]
LABELS = [item[1] for item in TRAIN]


def load_labeled_tickets():
    import pandas as pd
    examples = list(TRAIN)
    data_path = "data/raw/support_tickets_expanded.csv"
    if os.path.exists(data_path):
        frame = pd.read_csv(data_path)
        examples.extend((str(row.text), str(row.category)) for row in frame.itertuples())
    # Stable de-duplication avoids overweighting repeated text.
    return list(dict.fromkeys(examples))


def train_ticket_model():
    examples = load_labeled_tickets()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit([item[0] for item in examples], [item[1] for item in examples])
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/ticket_tfidf.joblib")
    return model


def classify(text):
    path = "artifacts/ticket_tfidf.joblib"
    model = joblib.load(path) if os.path.exists(path) else train_ticket_model()
    category = model.predict([text])[0]
    low = text.lower()
    priority = "high" if any(w in low for w in [
        "urgent", "cannot", "failed", "charged twice", "security", "breach"
    ]) else "normal"
    sentiment = "negative" if any(w in low for w in [
        "unhappy", "angry", "late", "failed", "cannot", "problem", "frustrated"
    ]) else ("positive" if any(w in low for w in ["thank you", "great", "excellent"]) else "neutral")
    if "refund" in low:
        intent = "refund"
    elif any(word in low for word in ["charged", "payment", "invoice", "billing"]):
        intent = "billing_query"
    elif category == "technical":
        intent = "troubleshoot"
    elif category == "delivery":
        intent = "delivery_status"
    elif any(word in low for word in ["change", "update", "subscription", "address"]):
        intent = "account_update"
    else:
        intent = "general_support"
    entities = {
        "emails": re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text),
        "dates": re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text),
        "amounts": re.findall(r"[$₹€]\s?\d+(?:\.\d{1,2})?", text),
        "named_entities": []
    }
    if _NLP:
        doc = _NLP(text[:5000])
        entities["named_entities"] = [
            {"text": ent.text, "label": ent.label_} for ent in doc.ents
        ]
    return {
        "category": category, "priority": priority, "sentiment": sentiment,
        "intent": intent, "entities": entities, "ner_enabled": _NLP is not None,
        "model": "TF-IDF + LogisticRegression baseline"
    }



def evaluate_ticket_model():
    import json
    from pathlib import Path
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    examples = load_labeled_tickets()
    texts = [item[0] for item in examples]
    labels = [item[1] for item in examples]
    min_count = min(labels.count(label) for label in set(labels))
    folds = min(4, min_count)
    if folds < 2:
        raise ValueError("At least two examples per ticket category are required.")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    predictions = cross_val_predict(model, texts, labels,
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42))
    report = {
        "dataset_rows": len(texts), "folds": folds,
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "classification_report": classification_report(labels, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=sorted(set(labels))).tolist(),
        "labels": sorted(set(labels)),
        "limitation": "Small demonstration dataset; cross-validation metrics are not production generalization estimates."
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/ticket_model_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
