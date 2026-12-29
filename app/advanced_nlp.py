"""Optional advanced NLP experiments: Word2Vec, PyTorch and DistilBERT.

Heavy libraries are optional. Each experiment fails with an actionable message
rather than preventing the core FastAPI service from starting.
"""
from __future__ import annotations
import json, re, os
from pathlib import Path
import pandas as pd
try:
    from torch.utils.data import Dataset as _TorchDataset
except Exception:
    class _TorchDataset:
        pass

from .tickets import load_labeled_tickets


class TicketDataset(_TorchDataset):
    """Small dependency-free dataset wrapper used by optional PyTorch training."""
    def __init__(self, texts, labels, vocabulary=None):
        self.texts = list(texts)
        self.labels = list(labels)
        tokens = [self.tokenize(t) for t in self.texts]
        self.vocabulary = vocabulary or {
            word: index + 2 for index, word in enumerate(
                sorted({word for row in tokens for word in row})
            )
        }
        self.encoded = [[self.vocabulary.get(w, 1) for w in row] or [1] for row in tokens]
        self.label_map = {label: i for i, label in enumerate(sorted(set(self.labels)))}

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-z0-9]+", str(text).lower())

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        import torch
        return (torch.tensor(self.encoded[index], dtype=torch.long),
                torch.tensor(self.label_map[self.labels[index]], dtype=torch.long))


def train_word2vec(data_path="data/raw/support_tickets.csv", output="artifacts/ticket_word2vec.model"):
    try:
        from gensim.models import Word2Vec
    except Exception as exc:
        raise RuntimeError("Install the optional gensim dependency to run Word2Vec.") from exc
    examples = load_labeled_tickets()
    sentences = [TicketDataset.tokenize(text) for text, _ in examples]
    model = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=1,
                     workers=1, sg=1, epochs=100, seed=42)
    Path(output).parent.mkdir(exist_ok=True)
    model.save(output)
    return {"model": "Word2Vec skip-gram", "documents": len(sentences),
            "vocabulary_size": len(model.wv), "artifact": output,
            "note": "Tiny demonstration corpus; vectors are exploratory, not a production embedding model."}


def train_pytorch_classifier(data_path="data/raw/support_tickets.csv",
                             output="artifacts/ticket_pytorch.pt", epochs=30):
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except Exception as exc:
        raise RuntimeError("Install the optional torch dependency to train the PyTorch classifier.") from exc
    examples = load_labeled_tickets()
    dataset = TicketDataset([text for text, _ in examples], [label for _, label in examples])
    if len(dataset) < 8 or min(pd.Series(dataset.labels).value_counts()) < 2:
        raise ValueError("The labeled ticket set is too small for a reliable train/evaluation split; add more labeled examples first.")
    loader = DataLoader(dataset, batch_size=4, shuffle=True,
                        collate_fn=lambda rows: (
                            nn.utils.rnn.pad_sequence([r[0] for r in rows], batch_first=True),
                            torch.stack([r[1] for r in rows])))
    class Model(nn.Module):
        def __init__(self, vocab_size, classes):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size + 2, 48, padding_idx=0)
            self.dropout = nn.Dropout(0.2)
            self.output = nn.Linear(48, classes)
        def forward(self, token_ids):
            mask = (token_ids != 0).unsqueeze(-1)
            pooled = (self.embedding(token_ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.output(self.dropout(pooled))
    model = Model(len(dataset.vocabulary), len(dataset.label_map))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    history = []
    for epoch in range(epochs):
        losses = []
        for token_ids, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(token_ids), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / max(1, len(losses)))
    Path(output).parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocabulary": dataset.vocabulary,
                "label_map": dataset.label_map, "embedding_dim": 48}, output)
    return {"model": "PyTorch EmbeddingBag-style mean pooled classifier",
            "dataset_rows": len(dataset), "epochs": epochs,
            "final_training_loss": history[-1], "checkpoint": output,
            "limitation": "Training metrics are not a held-out evaluation; dataset is too small for a reliable performance claim."}


def fine_tune_distilbert(data_path="data/raw/support_tickets.csv",
                         output_dir="artifacts/distilbert_ticket", epochs=2):
    try:
        from datasets import Dataset
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                                  Trainer, TrainingArguments)
        import numpy as np
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, f1_score
    except Exception as exc:
        raise RuntimeError("Install optional transformers and datasets dependencies to fine-tune DistilBERT.") from exc
    examples = load_labeled_tickets()
    frame = pd.DataFrame(examples, columns=["text", "category"])
    labels = sorted(frame["category"].astype(str).unique())
    label_map = {label: i for i, label in enumerate(labels)}
    train_frame, test_frame = train_test_split(frame, test_size=0.25, random_state=42,
                                                stratify=frame["category"])
    checkpoint = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    def prepare(part):
        ds = Dataset.from_dict({"text": part["text"].astype(str).tolist(),
                                "label": [label_map[x] for x in part["category"].astype(str)]})
        return ds.map(lambda row: tokenizer(row["text"], truncation=True, padding="max_length",
                                            max_length=128), batched=True)
    train_ds, test_ds = prepare(train_frame), prepare(test_frame)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=len(labels))
    args = TrainingArguments(output_dir=output_dir, num_train_epochs=epochs,
        per_device_train_batch_size=4, per_device_eval_batch_size=4,
        eval_strategy="epoch", save_strategy="epoch", logging_steps=5,
        report_to=[], load_best_model_at_end=False)
    def metrics(eval_pred):
        logits, gold = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(gold, pred),
                "macro_f1": f1_score(gold, pred, average="macro", zero_division=0)}
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=test_ds, processing_class=tokenizer,
                      compute_metrics=metrics)
    trainer.train()
    result = trainer.evaluate()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return {"model": checkpoint, "evaluation": result, "labels": labels,
            "artifact": output_dir,
            "limitation": "The 56-row demonstration ticket dataset is small; results should not be generalized to production data."}



def explore_glove(glove_path):
    """Load a supplied GloVe text file; never downloads a pretrained embedding."""
    path = Path(glove_path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}")
    vocabulary_size = 0
    dimension = None
    sample_words = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.rstrip().split()
            if len(parts) < 3:
                continue
            dimension = dimension or len(parts) - 1
            if len(parts) - 1 != dimension:
                continue
            vocabulary_size += 1
            if len(sample_words) < 10:
                sample_words.append(parts[0])
    return {"embedding": "GloVe pretrained text vectors",
            "vocabulary_size": vocabulary_size, "dimension": dimension,
            "sample_tokens": sample_words,
            "source_file": str(path),
            "note": "Uses a user-supplied embedding file; no vectors are downloaded."}

def run_optional_experiments():
    results = {}
    for name, fn in [("word2vec", train_word2vec),
                     ("pytorch", train_pytorch_classifier),
                     ("distilbert", fine_tune_distilbert)]:
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"status": "not_run", "reason": str(exc)}
    glove_file = os.getenv("GLOVE_FILE", "").strip()
    if glove_file:
        try:
            results["glove"] = explore_glove(glove_file)
        except Exception as exc:
            results["glove"] = {"status": "not_run", "reason": str(exc)}
    else:
        results["glove"] = {"status": "not_run",
                            "reason": "Set GLOVE_FILE to a locally supplied GloVe text file."}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/advanced_nlp_experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

