"""Reusable data-ingestion, cleaning, enrichment, joining and EDA pipeline."""
from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class IngestionResult:
    source: str
    rows: int
    columns: list[str]


_REST_CACHE = {}


class DataIngestionPipeline:
    """OOP ingestion pipeline for CSV, Excel and JSON data sources."""
    SUPPORTED = {".csv", ".xlsx", ".xls", ".json"}

    def load_file(self, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            frame = pd.read_csv(path)
        elif suffix in {".xlsx", ".xls"}:
            frame = pd.read_excel(path)
        elif suffix == ".json":
            frame = pd.read_json(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
        return frame

    def load_many(self, paths: Iterable[str | Path]) -> tuple[dict[str, pd.DataFrame], list[IngestionResult]]:
        tables, report = {}, []
        for item in paths:
            path = Path(item)
            frame = self.load_file(path)
            tables[path.stem] = frame
            report.append(IngestionResult(str(path), len(frame), list(frame.columns)))
        return tables, report

    @staticmethod
    def clean(frame: pd.DataFrame) -> pd.DataFrame:
        cleaned = frame.copy()
        cleaned = cleaned.drop_duplicates()
        for col in cleaned.select_dtypes(include=["object", "string"]).columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()
            cleaned[col] = cleaned[col].replace("", pd.NA).fillna("Unknown")
        for col in cleaned.select_dtypes(include=[np.number]).columns:
            if cleaned[col].notna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
        return cleaned

    @staticmethod
    def enrich_rest(url: str, timeout: float = 5, retries: int = 3,
                    backoff: float = 0.5, headers: dict | None = None) -> dict:
        """GET enrichment with timeout, status validation and bounded exponential retry."""
        cache_key = (url, tuple(sorted((headers or {}).items())))
        if cache_key in _REST_CACHE:
            return _REST_CACHE[cache_key]
        last_error = None
        for attempt in range(max(1, retries)):
            try:
                request = urllib.request.Request(url, headers=headers or {"Accept": "application/json"})
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    if not 200 <= response.status < 300:
                        raise RuntimeError(f"REST enrichment returned HTTP {response.status}")
                    result = json.loads(response.read().decode("utf-8"))
                    _REST_CACHE[cache_key] = result
                    return result
            except Exception as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(backoff * (2 ** attempt))
        raise RuntimeError(f"REST enrichment failed after {retries} attempts: {last_error}") from last_error

    @staticmethod
    def join(left: pd.DataFrame, right: pd.DataFrame, on: str,
             how: str = "left") -> pd.DataFrame:
        if how not in {"inner", "left", "right", "outer"}:
            raise ValueError("Join type must be inner, left, right or outer.")
        return left.merge(right, on=on, how=how, suffixes=("_left", "_right"))

    @staticmethod
    def aggregate(frame: pd.DataFrame, group_by: list[str],
                  metrics: dict[str, str] | None = None) -> pd.DataFrame:
        metrics = metrics or {"revenue": "sum"}
        return frame.groupby(group_by, dropna=False).agg(metrics).reset_index()


def load_table(path):
    return DataIngestionPipeline().load_file(path)


def clean_frame(df):
    return DataIngestionPipeline.clean(df)


def make_eda():
    root = Path(".")
    raw = root / "data" / "raw"
    artifacts = root / "artifacts"
    reports = root / "reports"
    artifacts.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    pipeline = DataIngestionPipeline()
    tables, ingestion = pipeline.load_many([
        raw / "customers.csv", raw / "sales.csv", raw / "support_tickets.csv",
        raw / "employees.json"
    ])
    customers = pipeline.clean(tables["customers"])
    sales = pipeline.clean(tables["sales"])
    tickets = pipeline.clean(tables["support_tickets"])
    employees = tables["employees"]
    if isinstance(employees, pd.DataFrame):
        employees = pipeline.clean(employees)
    merged_left = pipeline.join(sales, customers, "customer_id", "left")
    merged_inner = pipeline.join(sales, customers, "customer_id", "inner")
    merged_outer = pipeline.join(sales, customers, "customer_id", "outer")
    merged_left.to_csv(artifacts / "clean_merged.csv", index=False)
    merged_inner.to_csv(artifacts / "sales_customers_inner.csv", index=False)
    merged_outer.to_csv(artifacts / "sales_customers_outer.csv", index=False)
    pipeline.aggregate(sales, ["month", "region"], {"revenue": "sum", "transaction_id": "count"}).to_csv(
        artifacts / "sales_month_region_aggregation.csv", index=False
    )

    charts = [
        ("01_revenue_line.png", lambda ax: sales.groupby("month")["revenue"].sum().plot(ax=ax), "Monthly Revenue"),
        ("02_region_bar.png", lambda ax: sales.groupby("region")["revenue"].sum().plot(kind="bar", ax=ax), "Revenue by Region"),
        ("03_revenue_histogram.png", lambda ax: sales["revenue"].plot(kind="hist", bins=12, ax=ax), "Revenue Distribution"),
        ("04_tenure_spend_scatter.png", lambda ax: ax.scatter(customers["tenure_months"], customers["monthly_spend"]), "Tenure vs Monthly Spend"),
        ("05_segment_bar.png", lambda ax: customers.groupby("segment")["monthly_spend"].mean().plot(kind="bar", ax=ax), "Average Spend by Segment"),
    ]
    for filename, draw, title in charts:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        draw(ax)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(reports / filename, dpi=140)
        plt.close(fig)

    summary = [
        "# Exploratory Data Analysis Report", "",
        "## Source inventory",
        *[f"- {r.source}: {r.rows} rows; columns: {', '.join(r.columns)}" for r in ingestion],
        "", "## Data quality",
        f"- Customers: {len(customers)} rows after duplicate removal.",
        f"- Sales: {len(sales)} rows after duplicate removal.",
        f"- Support tickets: {len(tickets)} rows after duplicate removal.",
        f"- Missing numeric values are median-imputed; missing text values are labeled Unknown.",
        "- Join outputs include left, inner and outer joins on customer_id.",
        "", "## Sales overview",
        f"- Total transaction revenue: {sales['revenue'].sum():,.2f}.",
        f"- Unique customers in sales: {sales['customer_id'].nunique()}.",
        f"- Monthly revenue groups: {sales['month'].nunique()}.",
        "", "## Limitations",
        "- Sample records are synthetic and should not be interpreted as production customer data.",
        "- External REST enrichment is implemented as an opt-in helper; no third-party service is called during this offline EDA run.",
        "", "## Visualizations", *[f"- {title}: reports/{filename}" for filename, _, title in charts]
    ]
    (reports / "eda_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (reports / "ingestion_report.json").write_text(
        json.dumps([r.__dict__ for r in ingestion], indent=2), encoding="utf-8"
    )
    return merged_left
