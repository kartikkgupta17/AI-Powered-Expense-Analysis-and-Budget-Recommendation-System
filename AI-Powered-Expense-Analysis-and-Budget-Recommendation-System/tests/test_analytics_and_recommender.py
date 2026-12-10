"""Tests for financial metrics, anomaly detection, forecasting, and budget recommendations."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import SAMPLE_DATA_PATH
from src.data_processor import DataProcessor
from src.predictor import FinancialAnalytics
from src.recommender import BudgetRecommender


def _make_sample_df(months: int = 3, monthly_spend: float = 20000.0) -> pd.DataFrame:
    rows = []
    for m in range(1, months + 1):
        rows.append(
            {
                "date": f"2024-{m:02d}-10",
                "description": "Swiggy food order",
                "amount": monthly_spend * 0.4,
                "category": "Food",
            }
        )
        rows.append(
            {
                "date": f"2024-{m:02d}-15",
                "description": "Amazon shopping",
                "amount": monthly_spend * 0.6,
                "category": "Shopping",
            }
        )
    return DataProcessor().clean(pd.DataFrame(rows))


def test_sample_dataset_with_50k_income_triggers_deficit_warning() -> None:
    dp = DataProcessor()
    df = dp.load(SAMPLE_DATA_PATH)
    analytics = FinancialAnalytics()
    summary = analytics.savings_analysis(df, income=50000.0)

    assert summary["is_deficit"] is True
    assert summary["monthly_surplus"] < 0
    assert summary["savings_rate_%"] < 0
    assert summary["income_utilization_%"] > 200.0

    recs = BudgetRecommender(analytics=analytics).generate(df, income=50000.0)
    assert len(recs) >= 1
    assert recs[0].severity == "Critical"
    assert "deficit" in recs[0].title.lower()
    assert all("well balanced" not in r.explanation.lower() for r in recs)


def test_zero_income_handled_gracefully() -> None:
    df = _make_sample_df(months=2, monthly_spend=15000.0)
    analytics = FinancialAnalytics()
    summary = analytics.savings_analysis(df, income=0.0)

    assert summary["savings_rate_%"] is None
    assert summary["income_utilization_%"] is None
    recs = BudgetRecommender(analytics=analytics).generate(df, income=0.0)
    assert any("income not configured" in r.title.lower() for r in recs)


def test_negative_savings_and_category_overrun() -> None:
    df = _make_sample_df(months=2, monthly_spend=30000.0)
    budgets = {"Food": 5000.0, "Shopping": 8000.0}
    analytics = FinancialAnalytics()
    variance = analytics.budget_variance(df, budgets)

    food_row = variance.loc[variance["category"] == "Food"].iloc[0]
    shop_row = variance.loc[variance["category"] == "Shopping"].iloc[0]
    assert food_row["status"] == "Over Budget"
    assert shop_row["status"] == "Over Budget"

    recs = BudgetRecommender(analytics=analytics).generate(
        df, income=25000.0, category_budgets=budgets
    )
    titles = [r.title.lower() for r in recs]
    assert any("deficit" in t for t in titles)
    assert any("overrun" in t for t in titles)


def test_forecasting_requires_minimum_months_and_evaluates_mae_rmse() -> None:
    analytics = FinancialAnalytics()

    short_df = _make_sample_df(months=4, monthly_spend=12000.0)
    short_fc = analytics.forecast_next_month(short_df, min_months=6)
    assert short_fc.available is False
    assert "Insufficient monthly history" in short_fc.reason

    long_df = _make_sample_df(months=8, monthly_spend=12000.0)
    long_fc = analytics.forecast_next_month(long_df, min_months=6)
    assert long_fc.available is True
    assert long_fc.point_estimate is not None
    assert long_fc.mae is not None and long_fc.mae >= 0.0
    assert long_fc.rmse is not None and long_fc.rmse >= 0.0
    assert len(long_fc.model_comparisons) == 3


def test_file_aware_advisory_and_question_answering() -> None:
    df = DataProcessor().load(SAMPLE_DATA_PATH)
    recommender = BudgetRecommender()
    advisory = recommender.generate_file_advisory(
        df, income=50000.0, savings_goal_pct=20.0, source_name="sample_data.csv"
    )
    assert "deficit" in advisory.headline.lower()
    assert "sample_data.csv" in advisory.diagnosis
    assert len(advisory.control_targets) >= 3
    assert advisory.projected_monthly_spend < 101502.45

    ans = recommender.answer_file_question(
        df, "Where is most of my money going?", income=50000.0
    )
    assert "Food" in ans or "Shopping" in ans
    merch_ans = recommender.answer_file_question(
        df, "Which merchants cost me the most?", income=50000.0
    )
    assert "Top 5 merchants" in merch_ans


def test_markdown_financial_summary_report_generation() -> None:
    from src.report_generator import ReportGenerator

    df = DataProcessor().load(SAMPLE_DATA_PATH)
    md = ReportGenerator().generate_markdown_report(
        df, income=50000.0, savings_goal_pct=20.0, source_label="sample_data.csv"
    )
    assert "# AI-Powered Expense Analyzer — Financial Summary Report" in md
    assert "Executive Cash-Flow Summary" in md
    assert "Monthly budget deficit" in md
    assert "Informational Budgeting Assistance Only" in md
