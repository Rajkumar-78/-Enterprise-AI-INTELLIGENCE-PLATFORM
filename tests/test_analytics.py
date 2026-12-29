import json
import pandas as pd
import pytest

from app.analytics import DataIngestionPipeline, make_eda


def test_csv_and_json_ingestion(tmp_path):
    csv_file = tmp_path / "sample.csv"
    json_file = tmp_path / "sample.json"

    pd.DataFrame({"id": [1, 2]}).to_csv(csv_file, index=False)
    json_file.write_text(json.dumps([{"id": 1}, {"id": 2}]), encoding="utf-8")

    pipeline = DataIngestionPipeline()

    assert len(pipeline.load_file(csv_file)) == 2
    assert len(pipeline.load_file(json_file)) == 2


def test_clean_removes_duplicates_and_handles_missing_values():
    source = pd.DataFrame({
        "amount": [10.0, None, 10.0],
        "category": [" Sales ", None, " Sales "]
    })

    result = DataIngestionPipeline.clean(source)

    assert len(result) == 2
    assert result["amount"].isna().sum() == 0
    assert "Unknown" in result["category"].tolist()
    assert "Sales" in result["category"].tolist()


def test_clean_does_not_modify_original_dataframe():
    source = pd.DataFrame({"name": [" Sales ", None]})
    DataIngestionPipeline.clean(source)

    assert source.iloc[0]["name"] == " Sales "
    assert pd.isna(source.iloc[1]["name"])


def test_aggregation_calculates_revenue():
    source = pd.DataFrame({
        "region": ["North", "North", "South"],
        "revenue": [100, 200, 300]
    })

    result = DataIngestionPipeline.aggregate(
        source, ["region"], {"revenue": "sum"}
    )

    totals = dict(zip(result["region"], result["revenue"]))
    assert totals == {"North": 300, "South": 300}


def test_join_rejects_invalid_join_type():
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1]})

    with pytest.raises(ValueError):
        DataIngestionPipeline.join(left, right, "id", "invalid")


def test_rest_enrichment_caches_successful_response(monkeypatch):
    import app.analytics as analytics

    analytics._REST_CACHE.clear()
    calls = []

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"status": "ok"}'

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return FakeResponse()

    monkeypatch.setattr(analytics.urllib.request, "urlopen", fake_urlopen)

    first = DataIngestionPipeline.enrich_rest("https://example.com/test")
    second = DataIngestionPipeline.enrich_rest("https://example.com/test")

    assert first == {"status": "ok"}
    assert second == first
    assert len(calls) == 1


def test_eda_generates_reports_and_visualizations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "tenure_months": [12, 24],
        "monthly_spend": [100, 200],
        "segment": ["Basic", "Premium"]
    }).to_csv(raw / "customers.csv", index=False)

    pd.DataFrame({
        "transaction_id": ["T1", "T2"],
        "customer_id": ["C1", "C2"],
        "month": ["Jan", "Feb"],
        "region": ["North", "South"],
        "revenue": [1000, 2000]
    }).to_csv(raw / "sales.csv", index=False)

    pd.DataFrame({
        "ticket_id": ["A1"],
        "text": ["Test ticket"],
        "category": ["Support"],
        "priority": ["High"]
    }).to_csv(raw / "support_tickets.csv", index=False)

    (raw / "employees.json").write_text(
        json.dumps([{"employee_id": "E1", "department": "Sales",
                     "tenure_years": 3}]),
        encoding="utf-8"
    )

    result = make_eda()

    assert len(result) == 2
    assert (tmp_path / "reports" / "eda_summary.md").exists()
    assert (tmp_path / "reports" / "ingestion_report.json").exists()

    charts = list((tmp_path / "reports").glob("*.png"))
    assert len(charts) == 5

    assert (tmp_path / "artifacts" / "clean_merged.csv").exists()
    assert (tmp_path / "artifacts" / "sales_customers_inner.csv").exists()
    assert (tmp_path / "artifacts" / "sales_customers_outer.csv").exists()
def test_excel_ingestion(tmp_path):
    import pandas as pd
    from app.analytics import DataIngestionPipeline

    source = tmp_path / "sample.xlsx"
    expected = pd.DataFrame({"customer_id": ["C001", "C002"], "revenue": [100.5, 200.0]})
    expected.to_excel(source, index=False)

    actual = DataIngestionPipeline().load_file(source)

    pd.testing.assert_frame_equal(actual, expected)

def test_rest_enrichment_retries_after_failure(monkeypatch):
    import json
    import app.analytics as analytics

    calls = {"count": 0}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps({"status": "ok"}).encode("utf-8")

    def fake_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] < 3:
            raise OSError("Temporary network error")
        return FakeResponse()

    monkeypatch.setattr(analytics.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(analytics.time, "sleep", lambda seconds: None)
    analytics._REST_CACHE.clear()

    result = analytics.DataIngestionPipeline.enrich_rest(
        "https://example.test/retry",
        retries=3,
        backoff=0
    )

    assert result == {"status": "ok"}
    assert calls["count"] == 3
