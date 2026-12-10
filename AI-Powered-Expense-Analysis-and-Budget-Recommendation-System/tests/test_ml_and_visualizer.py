"""Tests for offline NLP preprocessing, ML training/confidence/serialization, and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import MODEL_METADATA_PATH, MODEL_PATH, SAMPLE_DATA_PATH
from src.data_processor import DataProcessor
from src.ml_classifier import ExpenseClassifier
from src.nlp_engine import NLPEngine, normalize_transaction_text
from src.predictor import FinancialAnalytics
from src.visualizer import Visualizer


def test_offline_nlp_normalization_strips_upi_noise_and_preserves_merchants() -> None:
    raw = "UPI/412398712345/SWIGGY INSTAMART GROCERIES@okicici"
    norm = normalize_transaction_text(raw)
    assert "swiggy" in norm
    assert "instamart" in norm
    assert "groceries" in norm
    assert "412398712345" not in norm
    assert "okicici" not in norm

    engine = NLPEngine()
    series_out = engine.preprocess_series(pd.Series([raw, "POS XXXX4421 UBER TRIP 12/04"]))
    assert len(series_out) == 2
    assert "uber" in series_out.iloc[1]


def test_persisted_model_loads_predicts_and_flags_low_confidence() -> None:
    assert MODEL_PATH.exists()
    assert MODEL_METADATA_PATH.exists()

    clf = ExpenseClassifier().load(MODEL_PATH, MODEL_METADATA_PATH)
    assert clf.metadata.get("selected_model")
    assert clf.metadata["test_metrics"]["macro_f1"] > 0.0

    inputs = [
        "UPI/99887766/APOLLO PHARMACY MEDICINES@oksbi",
        "xzqwkj unknown transfer",
    ]
    res = clf.predict_with_confidence(inputs, threshold=0.55)
    assert len(res) == 2
    assert res.iloc[0]["predicted_category"] == "Health"
    assert 0.0 <= float(res.iloc[0]["confidence"]) <= 1.0
    assert bool(res.iloc[1]["needs_review"]) is True


def test_model_training_and_roundtrip_serialization(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "description": [
                "Swiggy food order",
                "Zomato pizza delivery",
                "Uber cab ride",
                "Ola airport taxi",
                "Electricity power bill",
                "Airtel broadband bill",
                "Apollo pharmacy medicines",
                "Doctor clinic consultation",
            ]
            * 3,
            "category": [
                "Food",
                "Food",
                "Travel",
                "Travel",
                "Utilities",
                "Utilities",
                "Health",
                "Health",
            ]
            * 3,
        }
    )
    clf = ExpenseClassifier(random_state=42)
    clf.train(df["description"], df["category"])

    model_file = tmp_path / "test_clf.pkl"
    clf.save(model_file, metadata_path=None)
    reloaded = ExpenseClassifier().load(model_file, metadata_path=None)
    preds = reloaded.predict(["Swiggy lunch order", "Electricity utility bill"])
    assert list(preds) == ["Food", "Utilities"]


def test_visualizer_renders_and_closes_matplotlib_figures() -> None:
    df = DataProcessor().load(SAMPLE_DATA_PATH)
    analytics = FinancialAnalytics()
    vis = Visualizer(dark_mode=False)

    monthly = analytics.monthly_trend(df)
    cat_df = analytics.category_split(df)
    variance = analytics.budget_variance(df)
    daywise = analytics.daywise_trend(df)
    eda = analytics.eda_summary(df)
    fc = analytics.forecast_next_month(df)

    figs = [
        vis.monthly_trend_chart(monthly),
        vis.income_vs_expense_chart(monthly, 50000.0),
        vis.category_bar_chart(cat_df),
        vis.actual_vs_planned_chart(variance),
        vis.amount_histogram_chart(analytics.filter_expenses(df)),
        vis.category_boxplot_chart(analytics.filter_expenses(df)),
        vis.monthly_category_heatmap(eda["monthly_category_pivot"]),
        vis.daywise_bar_chart(daywise),
        vis.forecast_chart(monthly, fc),
    ]
    for fig in figs:
        assert fig is not None
        plt.close(fig)
