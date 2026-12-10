"""Tests for CSV ingestion, schema validation, normalization, and data quality reporting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import SAMPLE_DATA_PATH
from src.data_processor import DataProcessor, DataValidationError


def test_sample_dataset_loads_cleanly() -> None:
    dp = DataProcessor()
    df, report = dp.load_with_report(SAMPLE_DATA_PATH)
    assert len(df) == 500
    assert report.accepted_rows == 500
    assert report.rejected_rows == 0
    assert report.expense_rows == 500
    assert {"year_month", "year_week", "record_type", "is_potential_duplicate"}.issubset(
        df.columns
    )


def test_empty_dataset_raises_validation_error() -> None:
    dp = DataProcessor()
    with pytest.raises(DataValidationError):
        dp.clean_with_report(pd.DataFrame())


def test_missing_required_columns_raises_validation_error() -> None:
    dp = DataProcessor()
    bad_df = pd.DataFrame({"date": ["2024-01-01"], "narration": ["Coffee"]})
    with pytest.raises(DataValidationError, match="Missing required column"):
        dp.clean_with_report(bad_df)


def test_column_aliases_and_invalid_rows_reported() -> None:
    dp = DataProcessor()
    raw = pd.DataFrame(
        {
            "Transaction_Date": ["2024-02-01", "not-a-date", "2024-02-03"],
            "Narration": ["Swiggy order", "Uber ride", ""],
            "Debit": ["₹450.50", "200", "300"],
        }
    )
    cleaned, report = dp.clean_with_report(raw)
    assert report.total_rows == 3
    assert report.accepted_rows == 1
    assert report.rejected_rows == 2
    assert report.invalid_date_rows == 1
    assert report.missing_description_rows == 1
    assert float(cleaned.iloc[0]["amount"]) == pytest.approx(450.50)


def test_duplicate_transactions_flagged_not_deleted() -> None:
    dp = DataProcessor()
    raw = pd.DataFrame(
        {
            "date": ["2024-03-01", "2024-03-01", "2024-03-02"],
            "description": ["Metro card recharge", "Metro card recharge", "Zomato pizza"],
            "amount": [500.0, 500.0, 350.0],
        }
    )
    cleaned, report = dp.clean_with_report(raw)
    assert len(cleaned) == 3
    assert report.duplicate_rows_flagged == 2
    assert int(cleaned["is_potential_duplicate"].sum()) == 2


def test_refund_and_income_separation() -> None:
    dp = DataProcessor()
    raw = pd.DataFrame(
        {
            "date": ["2024-04-01", "2024-04-02", "2024-04-03"],
            "description": ["Salary credit", "Amazon order", "Amazon refund"],
            "amount": [60000.0, 1200.0, -300.0],
            "type": ["income", "expense", "refund"],
        }
    )
    cleaned, report = dp.clean_with_report(raw)
    assert report.income_rows == 1
    assert report.expense_rows == 1
    assert report.refund_rows == 1
    assert set(cleaned["record_type"]) == {"income", "expense", "refund"}


def test_missing_or_messy_categories_normalized() -> None:
    dp = DataProcessor()
    raw = pd.DataFrame(
        {
            "date": ["2024-04-01", "2024-04-02"],
            "description": ["Grocery store", "Unknown vendor"],
            "amount": [500.0, 200.0],
            "category": ["groceries", None],
        }
    )
    cleaned, _ = dp.clean_with_report(raw)
    assert cleaned.iloc[0]["category"] == "Food"
    assert cleaned.iloc[1]["category"] == "Uncategorized"
