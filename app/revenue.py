import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

NUMERIC = ["tenure_months", "monthly_spend", "support_tickets", "month_index"]
CATEGORICAL = ["contract", "segment", "region"]


def prepare_features(sales=None, customers=None):
    root = Path(__file__).resolve().parent.parent
    sales = sales if sales is not None else pd.read_csv(root / "data/raw/sales.csv")
    customers = customers if customers is not None else pd.read_csv(root / "data/raw/customers.csv")

    data = sales.merge(customers, on="customer_id", how="inner", validate="many_to_one")
    data["month_date"] = pd.to_datetime(data["month"] + "-01", errors="coerce")
    data["month_index"] = (
        (data["month_date"].dt.year - data["month_date"].dt.year.min()) * 12
        + data["month_date"].dt.month
    )
    data = data.dropna(subset=["revenue", "month_date"]).copy()
    data["revenue"] = pd.to_numeric(data["revenue"], errors="coerce")
    data = data.dropna(subset=["revenue"])
    return data


def make_pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL)
    ])
    return Pipeline([("preprocess", prep), ("model", model)])


def train_revenue_models():
    root = Path(__file__).resolve().parent.parent
    artifacts = root / "artifacts"
    reports = root / "reports"
    artifacts.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)

    data = prepare_features()
    months = sorted(data["month"].unique())
    if len(months) < 3:
        raise ValueError("At least three distinct months are required.")

    train = data[data["month"] < months[-1]].copy()
    test = data[data["month"] == months[-1]].copy()
    if len(train) < 20 or len(test) < 5:
        raise ValueError("Insufficient transactions for a chronological holdout.")

    X_train, y_train = train[NUMERIC + CATEGORICAL], train["revenue"]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test["revenue"]

    models = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=0.1, max_iter=10000),
        "random_forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=1
        )
    }
    if XGBRegressor is not None:
        models["xgboost"] = XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", random_state=42, n_jobs=1
        )

    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = make_pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": float(r2_score(y_test, pred)),
            "test_month": str(months[-1]),
            "train_transactions": int(len(train)),
            "test_transactions": int(len(test))
        }
        fitted[name] = pipe

    best_name = min(results, key=lambda name: results[name]["mae"])
    best_model = fitted[best_name]
    joblib.dump(best_model, artifacts / "revenue_transaction_best.joblib")

    best_predictions = best_model.predict(X_test)
    comparison = {
        "target": "Observed transaction revenue from data/raw/sales.csv",
        "feature_columns": NUMERIC + CATEGORICAL,
        "split": "Chronological: earlier months train, latest month test",
        "train_months": [str(m) for m in months[:-1]],
        "test_month": str(months[-1]),
        "best_model": best_name,
        "models": results,
        "data_quality": {
            "transactions": int(len(data)),
            "customer_match_rate": float(data["customer_id"].isin(
                pd.read_csv(root / "data/raw/customers.csv")["customer_id"]
            ).mean()),
            "missing_target_rows_removed": int(len(sales_rows()) - len(data))
        },
        "limitations": [
            "The dataset contains only six months of history.",
            "The latest month is a holdout, not an independent future period.",
            "Results describe this supplied dataset and may not generalize."
        ]
    }
    (reports / "revenue_model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    names = list(results)
    plt.bar(names, [results[n]["mae"] for n in names])
    plt.ylabel("Mean Absolute Error")
    plt.title("Revenue Model Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(reports / "revenue_model_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, best_predictions, alpha=0.7)
    low = float(min(y_test.min(), best_predictions.min()))
    high = float(max(y_test.max(), best_predictions.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual transaction revenue")
    plt.ylabel("Predicted transaction revenue")
    plt.title("Actual vs Predicted Revenue")
    plt.tight_layout()
    plt.savefig(reports / "revenue_actual_vs_predicted.png", dpi=150)
    plt.close()

    monthly = data.groupby("month", as_index=False)["revenue"].sum()
    monthly.to_csv(artifacts / "revenue_monthly_history.csv", index=False)
    x = np.arange(len(monthly)).reshape(-1, 1)
    y = monthly["revenue"].to_numpy()
    trend = LinearRegression().fit(x, y)
    forecast = float(trend.predict([[len(monthly)]])[0])
    monthly_report = {
        "historical_monthly_revenue": [
            {"month": str(row.month), "revenue": round(float(row.revenue), 2)}
            for row in monthly.itertuples()
        ],
        "next_month": str((pd.Period(months[-1], freq="M") + 1)),
        "exploratory_trend_forecast": round(forecast, 2),
        "warning": "Exploratory linear trend only; six months of data is insufficient for a reliable seasonal forecast."
    }
    (reports / "monthly_revenue_forecast.json").write_text(
        json.dumps(monthly_report, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(monthly["month"], monthly["revenue"], marker="o", label="Actual")
    plt.scatter([monthly_report["next_month"]], [forecast], marker="x",
                s=90, label="Exploratory forecast")
    plt.xlabel("Month")
    plt.ylabel("Total revenue")
    plt.title("Monthly Revenue History and Exploratory Forecast")
    plt.xticks(rotation=30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports / "monthly_revenue_forecast.png", dpi=150)
    plt.close()

    return comparison, monthly_report


def sales_rows():
    root = Path(__file__).resolve().parent.parent
    return pd.read_csv(root / "data/raw/sales.csv")


def predict_transaction_revenue(data):
    root = Path(__file__).resolve().parent.parent
    path = root / "artifacts/revenue_transaction_best.joblib"
    if not path.exists():
        train_revenue_models()
    model = joblib.load(path)
    month = pd.Period(data["month"], freq="M")
    frame = pd.DataFrame([{
        "tenure_months": data["tenure_months"],
        "monthly_spend": data["monthly_spend"],
        "support_tickets": data["support_tickets"],
        "month_index": (month.year - int(pd.read_csv(root / "data/raw/sales.csv")["month"].min()[:4])) * 12 + month.month,
        "contract": data["contract"],
        "segment": data["segment"],
        "region": data["region"]
    }])
    prediction = float(model.predict(frame)[0])
    return {
        "predicted_transaction_revenue": round(max(0.0, prediction), 2),
        "model": "Best chronological-holdout regression pipeline",
        "target": "Transaction revenue"
    }
