"""Leakage-aware churn, revenue and customer-segmentation modelling."""
from __future__ import annotations
import json, os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, mean_absolute_error, accuracy_score, precision_score, recall_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

BASE_FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "contract"]
NUM = ["tenure_months", "monthly_spend", "support_tickets",
       "tenure_spend_interaction", "log_monthly_spend", "tickets_per_tenure",
       "signup_month", "signup_year"]
CAT = ["contract"]
FEATURES = BASE_FEATURES


class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates interaction/log features without learning from the target."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=BASE_FEATURES)
        frame = frame.copy()
        for col in BASE_FEATURES:
            if col not in frame:
                frame[col] = "Unknown" if col == "contract" else 0
        tenure = pd.to_numeric(frame["tenure_months"], errors="coerce").fillna(0).clip(lower=0)
        spend = pd.to_numeric(frame["monthly_spend"], errors="coerce").fillna(0).clip(lower=0)
        tickets = pd.to_numeric(frame["support_tickets"], errors="coerce").fillna(0).clip(lower=0)
        frame["tenure_spend_interaction"] = tenure * spend
        frame["log_monthly_spend"] = np.log1p(spend)
        frame["tickets_per_tenure"] = tickets / tenure.clip(lower=1)
        # A signup date is not present in the supplied customer table. If one is
        # added later, derive calendar features without using the churn label.
        if "signup_date" in frame:
            dates = pd.to_datetime(frame["signup_date"], errors="coerce")
            frame["signup_month"] = dates.dt.month
            frame["signup_year"] = dates.dt.year
        else:
            frame["signup_month"] = 0.0
            frame["signup_year"] = 0.0
        return frame[NUM + CAT]


def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), NUM),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), CAT)
    ])


def make_pipeline(model):
    return Pipeline([
        ("features", CustomerFeatureEngineer()),
        ("prep", make_preprocessor()),
        ("model", model)
    ])


def train():
    df = pd.read_csv("data/raw/customers.csv")
    X, y = df[FEATURES].copy(), df["churn"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    models = {
        "logistic": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=160, class_weight="balanced", random_state=42)
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            eval_metric="logloss", random_state=42, n_jobs=1
        )

    metrics = {
        "classification": {}, "regression": {},
        "customer_segmentation": {}, "leakage_audit": {
            "split_before_fit": True,
            "preprocessing_inside_pipeline": True,
            "target_excluded_from_features": True,
            "date_fields_available_in_source": "signup_date" in df.columns,
            "note": "No signup/transaction date exists in customers.csv; date features are only derived if a date field is later supplied."
        }
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        pipe = make_pipeline(model)
        search_info = {}
        if name in {"logistic", "random_forest"}:
            grid = ({"model__C": [0.1, 1.0, 5.0]} if name == "logistic" else
                    {"model__n_estimators": [100, 160], "model__max_depth": [None, 5, 8]})
            search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=1, refit=True)
            search.fit(Xtr, ytr)
            pipe = search.best_estimator_
            search_info = {"best_params": search.best_params_, "best_cv_f1": float(search.best_score_)}
        else:
            cv_scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1")
            pipe.fit(Xtr, ytr)
            search_info = {"cross_validation_f1_mean": float(cv_scores.mean()),
                           "cross_validation_f1_std": float(cv_scores.std())}
        pred = pipe.predict(Xte)
        prob = pipe.predict_proba(Xte)[:, 1]
        metrics["classification"][name] = {
            "accuracy": float(accuracy_score(yte, pred)),
            "precision": float(precision_score(yte, pred, zero_division=0)),
            "recall": float(recall_score(yte, pred, zero_division=0)),
            "f1": float(f1_score(yte, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(yte, prob)),
            "confusion_matrix": confusion_matrix(yte, pred).tolist(),
            **search_info
        }
        if name in {"logistic", "random_forest"}:
            joblib.dump(pipe, f"artifacts/{name}_churn.joblib")

    # The supplied data has no realized customer revenue label. This proxy is
    # explicitly documented and must not be presented as observed revenue.
    revenue_target = (df["monthly_spend"] * df["tenure_months"] * 0.8
                      + df["support_tickets"] * 5)
    Xr, Xt, yr, yt = train_test_split(X, revenue_target, test_size=0.25, random_state=42)
    for name, model in {
        "linear_regression": LinearRegression(), "ridge": Ridge(), "lasso": Lasso(max_iter=10000)
    }.items():
        pipe = make_pipeline(model)
        scores = cross_val_score(pipe, Xr, yr, cv=KFold(n_splits=5, shuffle=True, random_state=42),
                                 scoring="neg_mean_absolute_error")
        pipe.fit(Xr, yr)
        prediction = pipe.predict(Xt)
        metrics["regression"][name] = {
            "mae": float(mean_absolute_error(yt, prediction)),
            "cross_validation_mae_mean": float(-scores.mean()),
            "cross_validation_mae_std": float(scores.std()),
            "target_note": "Synthetic proxy generated from customer attributes; not transaction revenue."
        }
        if name == "ridge":
            joblib.dump(pipe, "artifacts/revenue_ridge.joblib")

    # Standardization is fit only on the unsupervised dataset itself.
    cluster_frame = df[NUM[:3]].copy()
    scaler = StandardScaler()
    cluster_data = scaler.fit_transform(cluster_frame)
    elbow = []
    for k in range(2, min(9, len(df))):
        candidate = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = candidate.fit_predict(cluster_data)
        elbow.append({"k": k, "inertia": float(candidate.inertia_),
                      "silhouette": float(silhouette_score(cluster_data, labels))})
    best_k = max(elbow, key=lambda row: row["silhouette"])["k"] if elbow else 3
    cluster = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = cluster.fit_predict(cluster_data)
    joblib.dump({"scaler": scaler, "model": cluster}, "artifacts/customer_kmeans.joblib")
    metrics["customer_segmentation"] = {
        "selected_k_by_silhouette": int(best_k),
        "silhouette_score": float(silhouette_score(cluster_data, labels)),
        "elbow_curve": elbow
    }

    for filename in ("model_metrics.json", "model_comparison.json"):
        Path("reports", filename).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict_churn(data):
    path = "artifacts/random_forest_churn.joblib"
    if not os.path.exists(path):
        train()
    pipe = joblib.load(path)
    frame = pd.DataFrame([{key: data.get(key) for key in FEATURES}])
    probability = float(pipe.predict_proba(frame)[0, 1])
    return {"churn_probability": probability, "prediction": int(probability >= 0.5),
            "model": "RandomForestClassifier pipeline"}

def predict_revenue(data):
    path = "artifacts/revenue_ridge.joblib"
    if not os.path.exists(path):
        train()
    pipe = joblib.load(path)
    frame = pd.DataFrame([{key: data.get(key) for key in FEATURES}])
    prediction = float(pipe.predict(frame)[0])
    return {
        "estimated_revenue_proxy": round(prediction, 2),
        "model": "Ridge regression pipeline",
        "target_note": "Synthetic proxy based on customer attributes; not actual transaction revenue."
    }


def predict_segment(data):
    path = "artifacts/customer_kmeans.joblib"
    if not os.path.exists(path):
        train()
    artifacts = joblib.load(path)
    frame = pd.DataFrame([{
        "tenure_months": data.get("tenure_months", 0),
        "monthly_spend": data.get("monthly_spend", 0),
        "support_tickets": data.get("support_tickets", 0)
    }])
    scaled = artifacts["scaler"].transform(frame)
    segment = int(artifacts["model"].predict(scaled)[0])
    return {
        "segment": segment,
        "model": "KMeans customer segmentation",
        "features": ["tenure_months", "monthly_spend", "support_tickets"]
    }
