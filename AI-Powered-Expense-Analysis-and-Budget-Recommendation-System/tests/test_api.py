"""API tests for FastAPI backend endpoints using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app


client = TestClient(app)


def test_health_and_workspace_endpoints() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    ws = client.get("/api/workspace")
    assert ws.status_code == 200
    data = ws.json()
    assert data["quality_report"]["accepted_rows"] == 500
    assert len(data["all_months"]) == 12


def test_overview_and_budget_deficit_with_50k_income() -> None:
    client.post("/api/dataset/select", json={"source": "sample"})
    client.put("/api/settings", json={"monthly_income": 50000.0, "savings_goal_pct": 20.0})

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    payload = ov.json()
    assert payload["summary"]["is_deficit"] is True
    assert payload["charts"]["monthly_trend"].startswith("data:image/png;base64,")
    assert payload["recommendations"][0]["severity"] == "Critical"
    assert "deficit" in payload["recommendations"][0]["title"].lower()


def test_transaction_override_and_export() -> None:
    res = client.post("/api/transactions/override", json={"row_id": 0, "category": "Travel"})
    assert res.status_code == 200
    assert res.json()["override_count"] >= 1

    exp = client.get("/api/transactions/export")
    assert exp.status_code == 200
    assert "text/csv" in exp.headers["content-type"]

    reset = client.post("/api/transactions/reset-overrides")
    assert reset.status_code == 200
    assert reset.json()["override_count"] == 0


def test_eda_ml_and_file_question_endpoints() -> None:
    eda = client.get("/api/eda")
    assert eda.status_code == 200
    assert eda.json()["charts"]["heatmap"].startswith("data:image/png;base64,")

    ml = client.get("/api/ml")
    assert ml.status_code == 200
    assert ml.json()["metadata"]["selected_model"] == "Complement Naive Bayes"

    pred = client.post("/api/ml/predict", json={"description": "Apollo pharmacy medicines"})
    assert pred.status_code == 200
    assert pred.json()["predicted_category"] == "Health"

    q = client.post("/api/budget/question", json={"question": "Where is most of my money going?"})
    assert q.status_code == 200
    assert "top 3 spending categories" in q.json()["answer"].lower()

    rep = client.get("/api/report/download")
    assert rep.status_code == 200
    assert "text/markdown" in rep.headers["content-type"]
    assert "financial_summary_report.md" in rep.headers["content-disposition"]
    assert "Executive Cash-Flow Summary" in rep.text
