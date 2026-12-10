"""Application-wide configuration, category taxonomy, and financial constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
MODELS_DIR = APP_DIR / "models"

SAMPLE_DATA_PATH = DATA_DIR / "sample_data.csv"
SYNTHETIC_BENCHMARK_PATH = DATA_DIR / "synthetic_transactions_benchmark.csv"
MODEL_PATH = MODELS_DIR / "classifier.pkl"
LEGACY_MODEL_PATH = MODELS_DIR / "legacy_classifier.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

STANDARD_CATEGORIES: List[str] = [
    "Food",
    "Travel",
    "Shopping",
    "Entertainment",
    "Utilities",
    "Health",
]

ESSENTIAL_CATEGORIES: List[str] = ["Food", "Utilities", "Health", "Travel"]
DISCRETIONARY_CATEGORIES: List[str] = ["Shopping", "Entertainment"]

DEFAULT_CATEGORY_BUDGETS: Dict[str, float] = {
    "Food": 10000.0,
    "Utilities": 6000.0,
    "Health": 4000.0,
    "Travel": 6000.0,
    "Shopping": 6000.0,
    "Entertainment": 3000.0,
}

RANDOM_SEED: int = 42


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings loaded from defaults and environment variables."""

    currency_symbol: str = field(
        default_factory=lambda: os.getenv("EXPENSE_CURRENCY_SYMBOL", "₹")
    )
    default_monthly_income: float = field(
        default_factory=lambda: float(os.getenv("EXPENSE_DEFAULT_INCOME", "50000"))
    )
    default_savings_goal_pct: float = field(
        default_factory=lambda: float(os.getenv("EXPENSE_SAVINGS_GOAL_PCT", "20"))
    )
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("EXPENSE_CONFIDENCE_THRESHOLD", "0.55"))
    )
    min_forecast_months: int = 6
    max_upload_mb: int = 25


def format_inr(amount: float, symbol: str = "₹", decimals: int = 2) -> str:
    """Format a numeric amount using Indian numbering (lakhs/crores) grouping."""
    if amount is None:
        return f"{symbol}0.00"
    negative = amount < 0
    value = abs(float(amount))
    formatted = f"{value:,.{decimals}f}"
    whole, *frac = formatted.split(".")
    digits = whole.replace(",", "")
    if len(digits) > 3:
        last3 = digits[-3:]
        rest = digits[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        indian_whole = ",".join(reversed(groups)) + "," + last3
    else:
        indian_whole = digits
    result = indian_whole if not frac else f"{indian_whole}.{frac[0]}"
    prefix = f"-{symbol}" if negative else symbol
    return f"{prefix}{result}"
