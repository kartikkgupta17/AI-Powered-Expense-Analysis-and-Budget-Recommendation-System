"""Pandas and NumPy financial analytics, anomaly detection, and time-aware forecasting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_CATEGORY_BUDGETS,
    DISCRETIONARY_CATEGORIES,
    ESSENTIAL_CATEGORIES,
    format_inr,
)


@dataclass
class ForecastModelScore:
    """Rolling-origin validation metrics for a single forecasting baseline."""

    model_name: str
    mae: float
    rmse: float
    next_month_estimate: float


@dataclass
class ForecastResult:
    """Container for conditional next-month expense forecast and validation results."""

    available: bool
    months_observed: int
    min_months_required: int
    selected_model: Optional[str] = None
    next_month_label: Optional[str] = None
    point_estimate: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    mae: Optional[float] = None
    rmse: Optional[float] = None
    model_comparisons: List[ForecastModelScore] = field(default_factory=list)
    reason: str = ""
    limitations: List[str] = field(default_factory=list)


class FinancialAnalytics:
    """Computes financial KPIs, EDA tables, anomalies, recurring expenses, and forecasts."""

    DAY_ORDER = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    def __init__(
        self,
        essential_categories: Optional[List[str]] = None,
        discretionary_categories: Optional[List[str]] = None,
    ) -> None:
        self.essential_categories = set(essential_categories or ESSENTIAL_CATEGORIES)
        self.discretionary_categories = set(
            discretionary_categories or DISCRETIONARY_CATEGORIES
        )

    @staticmethod
    def filter_expenses(df: pd.DataFrame) -> pd.DataFrame:
        """Return only expense records when record_type is present."""
        if df.empty:
            return df.copy()
        if "record_type" in df.columns:
            return df.loc[df["record_type"] == "expense"].copy()
        return df.copy()

    @staticmethod
    def filter_refunds(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "record_type" not in df.columns:
            return df.iloc[0:0].copy()
        return df.loc[df["record_type"] == "refund"].copy()

    @staticmethod
    def filter_income(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "record_type" not in df.columns:
            return df.iloc[0:0].copy()
        return df.loc[df["record_type"] == "income"].copy()

    def _month_column(self, df: pd.DataFrame) -> str:
        return "year_month" if "year_month" in df.columns else "month"

    def _week_column(self, df: pd.DataFrame) -> str:
        return "year_week" if "year_week" in df.columns else "week"

    def classify_spending_type(self, category: str) -> str:
        if category in self.essential_categories:
            return "Essential"
        if category in self.discretionary_categories:
            return "Discretionary"
        return "Other"

    def monthly_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return chronological monthly expense totals, counts, MoM deltas, and 3M MA."""
        exp = self.filter_expenses(df)
        m_col = self._month_column(exp)
        if exp.empty:
            return pd.DataFrame(
                columns=[
                    "month",
                    "amount",
                    "tx_count",
                    "mom_change",
                    "mom_change_pct",
                    "rolling_3m_avg",
                ]
            )
        grouped = (
            exp.groupby(m_col, as_index=False)
            .agg(amount=("amount", "sum"), tx_count=("amount", "count"))
            .sort_values(m_col)
            .rename(columns={m_col: "month"})
            .reset_index(drop=True)
        )
        grouped["amount"] = grouped["amount"].astype(float).round(2)
        grouped["mom_change"] = grouped["amount"].diff().astype(float).round(2)
        prev = grouped["amount"].shift(1).to_numpy(dtype=float)
        mom_arr = grouped["mom_change"].to_numpy(dtype=float)
        valid_prev = (~np.isnan(prev)) & (prev > 0)
        grouped["mom_change_pct"] = np.where(
            valid_prev, np.round(mom_arr / np.where(valid_prev, prev, 1.0) * 100.0, 2), np.nan
        )
        grouped["rolling_3m_avg"] = (
            grouped["amount"].rolling(window=3, min_periods=1).mean().round(2)
        )
        return grouped

    def weekly_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return chronological year-aware weekly expense totals."""
        exp = self.filter_expenses(df)
        w_col = self._week_column(exp)
        if exp.empty:
            return pd.DataFrame(columns=["week", "amount", "tx_count"])
        grouped = (
            exp.groupby(w_col, as_index=False)
            .agg(amount=("amount", "sum"), tx_count=("amount", "count"))
            .sort_values(w_col)
            .rename(columns={w_col: "week"})
            .reset_index(drop=True)
        )
        grouped["amount"] = grouped["amount"].round(2)
        return grouped

    def daywise_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return spending aggregated Monday through Sunday with zero-filled gaps."""
        exp = self.filter_expenses(df)
        if exp.empty:
            return pd.DataFrame(
                {
                    "day_of_week": self.DAY_ORDER,
                    "amount": [0.0] * 7,
                    "tx_count": [0] * 7,
                    "avg_tx": [0.0] * 7,
                }
            )
        grouped = (
            exp.groupby("day_of_week")
            .agg(amount=("amount", "sum"), tx_count=("amount", "count"))
            .reindex(self.DAY_ORDER, fill_value=0.0)
            .reset_index()
        )
        grouped["tx_count"] = grouped["tx_count"].astype(int)
        grouped["amount"] = grouped["amount"].round(2)
        grouped["avg_tx"] = np.where(
            grouped["tx_count"] > 0,
            (grouped["amount"] / grouped["tx_count"]).round(2),
            0.0,
        )
        return grouped

    def category_split(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return category-level spend totals, shares, counts, and descriptive stats."""
        exp = self.filter_expenses(df)
        if exp.empty or "category" not in exp.columns:
            return pd.DataFrame(
                columns=[
                    "category",
                    "amount",
                    "pct_of_spend",
                    "tx_count",
                    "avg_amount",
                    "median_amount",
                    "std_amount",
                    "spending_type",
                ]
            )
        grouped = (
            exp.groupby("category", as_index=False)
            .agg(
                amount=("amount", "sum"),
                tx_count=("amount", "count"),
                avg_amount=("amount", "mean"),
                median_amount=("amount", "median"),
                std_amount=("amount", "std"),
            )
            .sort_values("amount", ascending=False)
            .reset_index(drop=True)
        )
        total = float(grouped["amount"].sum())
        grouped["amount"] = grouped["amount"].round(2)
        grouped["pct_of_spend"] = (
            (grouped["amount"] / total * 100.0).round(2) if total > 0 else 0.0
        )
        grouped["avg_amount"] = grouped["avg_amount"].round(2)
        grouped["median_amount"] = grouped["median_amount"].round(2)
        grouped["std_amount"] = grouped["std_amount"].fillna(0.0).round(2)
        grouped["spending_type"] = grouped["category"].apply(self.classify_spending_type)
        return grouped

    def savings_analysis(
        self,
        df: pd.DataFrame,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        """Compute equivalent-period income, net expenses, surplus/deficit, and utilization."""
        exp = self.filter_expenses(df)
        refunds = self.filter_refunds(df)
        inc_rows = self.filter_income(df)

        monthly_income = float(income) if income is not None else 0.0
        gross_spent = float(exp["amount"].sum()) if not exp.empty else 0.0
        refunds_total = float(refunds["amount"].sum()) if not refunds.empty else 0.0
        net_spent = max(0.0, gross_spent - refunds_total)
        detected_income_total = (
            float(inc_rows["amount"].sum()) if not inc_rows.empty else 0.0
        )

        m_col = self._month_column(exp if not exp.empty else df)
        months = int(exp[m_col].nunique()) if not exp.empty else 0
        avg_monthly = net_spent / months if months > 0 else 0.0

        total_income_period = monthly_income * months
        period_surplus = total_income_period - net_spent
        monthly_surplus = monthly_income - avg_monthly

        if monthly_income > 0:
            savings_rate_pct: Optional[float] = round(
                (monthly_surplus / monthly_income) * 100.0, 2
            )
            income_utilization_pct: Optional[float] = round(
                (avg_monthly / monthly_income) * 100.0, 2
            )
        else:
            savings_rate_pct = None
            income_utilization_pct = None

        budgets = category_budgets or DEFAULT_CATEGORY_BUDGETS
        planned_monthly_budget = (
            float(sum(budgets.values())) if budgets else monthly_income
        )
        remaining_monthly_budget = (
            (monthly_income - avg_monthly)
            if monthly_income > 0
            else (planned_monthly_budget - avg_monthly)
        )

        cat_df = self.category_split(df)
        if not cat_df.empty:
            top_row = cat_df.iloc[0]
            top_category = str(top_row["category"])
            top_category_amount = float(top_row["amount"])
            top_category_pct = float(top_row["pct_of_spend"])
        else:
            top_category = "N/A"
            top_category_amount = 0.0
            top_category_pct = 0.0

        monthly_df = self.monthly_trend(df)
        if len(monthly_df) >= 2:
            mom_change = float(monthly_df["mom_change"].iloc[-1])
            mom_pct_raw = monthly_df["mom_change_pct"].iloc[-1]
            mom_change_pct: Optional[float] = (
                None if pd.isna(mom_pct_raw) else float(mom_pct_raw)
            )
        else:
            mom_change = 0.0
            mom_change_pct = None

        savings_goal_amount = monthly_income * (float(savings_goal_pct) / 100.0)
        savings_goal_gap = savings_goal_amount - monthly_surplus

        ess_mask = (
            cat_df["spending_type"] == "Essential"
            if not cat_df.empty
            else pd.Series(dtype=bool)
        )
        disc_mask = (
            cat_df["spending_type"] == "Discretionary"
            if not cat_df.empty
            else pd.Series(dtype=bool)
        )
        essential_total = (
            float(cat_df.loc[ess_mask, "amount"].sum()) if not cat_df.empty else 0.0
        )
        discretionary_total = (
            float(cat_df.loc[disc_mask, "amount"].sum()) if not cat_df.empty else 0.0
        )

        return {
            "monthly_income": round(monthly_income, 2),
            "total_income_period": round(total_income_period, 2),
            "detected_income_total": round(detected_income_total, 2),
            "gross_spent": round(gross_spent, 2),
            "refunds_total": round(refunds_total, 2),
            "total_spent": round(net_spent, 2),
            "avg_monthly": round(avg_monthly, 2),
            "monthly_surplus": round(monthly_surplus, 2),
            "period_surplus": round(period_surplus, 2),
            "is_deficit": monthly_surplus < 0,
            "savings_rate_%": savings_rate_pct,
            "income_utilization_%": income_utilization_pct,
            "remaining_monthly_budget": round(remaining_monthly_budget, 2),
            "planned_monthly_budget": round(planned_monthly_budget, 2),
            "top_category": top_category,
            "top_category_amount": round(top_category_amount, 2),
            "top_category_pct": round(top_category_pct, 2),
            "total_months": months,
            "total_transactions": int(len(exp)),
            "mom_change_amount": round(mom_change, 2),
            "mom_change_pct": mom_change_pct,
            "savings_goal_pct": round(float(savings_goal_pct), 1),
            "savings_goal_amount": round(savings_goal_amount, 2),
            "savings_goal_gap": round(savings_goal_gap, 2),
            "essential_total": round(essential_total, 2),
            "discretionary_total": round(discretionary_total, 2),
        }

    def budget_variance(
        self, df: pd.DataFrame, category_budgets: Optional[Dict[str, float]] = None
    ) -> pd.DataFrame:
        """Compare average monthly actual spending per category against planned budgets."""
        budgets = category_budgets or DEFAULT_CATEGORY_BUDGETS
        exp = self.filter_expenses(df)
        m_col = self._month_column(exp if not exp.empty else df)
        months = max(1, int(exp[m_col].nunique())) if not exp.empty else 1

        actual_by_cat = (
            exp.groupby("category")["amount"].sum().to_dict()
            if not exp.empty and "category" in exp.columns
            else {}
        )
        all_cats = list(
            dict.fromkeys(list(budgets.keys()) + list(actual_by_cat.keys()))
        )

        rows = []
        for cat in all_cats:
            planned = float(budgets.get(cat, 0.0))
            actual_total = float(actual_by_cat.get(cat, 0.0))
            actual_monthly = actual_total / months
            variance = planned - actual_monthly
            util_pct = (actual_monthly / planned * 100.0) if planned > 0 else np.nan
            if planned == 0 and actual_monthly > 0:
                status = "No Budget Set"
            elif actual_monthly > planned:
                status = "Over Budget"
            elif planned > 0 and actual_monthly >= 0.85 * planned:
                status = "Near Limit"
            else:
                status = "Within Budget"

            rows.append(
                {
                    "category": cat,
                    "spending_type": self.classify_spending_type(cat),
                    "planned_monthly": round(planned, 2),
                    "actual_monthly": round(actual_monthly, 2),
                    "actual_total": round(actual_total, 2),
                    "remaining_monthly": round(variance, 2),
                    "utilization_pct": round(util_pct, 1)
                    if not np.isnan(util_pct)
                    else np.nan,
                    "status": status,
                }
            )
        return pd.DataFrame(rows)

    def detect_anomalies_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag high-value statistical outliers using category-level (or global) IQR fences."""
        exp = self.filter_expenses(df)
        if exp.empty or len(exp) < 4:
            return exp.iloc[0:0].copy()

        amounts = exp["amount"].to_numpy(dtype=float)
        global_q1, global_q3 = np.percentile(amounts, [25, 75])
        global_iqr = global_q3 - global_q1
        global_fence = global_q3 + 1.5 * global_iqr
        global_mean = float(np.mean(amounts))
        global_std = float(np.std(amounts))

        fences = pd.Series(global_fence, index=exp.index, dtype=float)
        if "category" in exp.columns:
            for cat, grp in exp.groupby("category"):
                if len(grp) >= 4:
                    q1, q3 = np.percentile(grp["amount"].to_numpy(dtype=float), [25, 75])
                    fence = q3 + 1.5 * (q3 - q1)
                    fences.loc[grp.index] = fence

        result = exp.copy()
        result["iqr_upper_fence"] = fences.round(2)
        result["z_score"] = (
            ((result["amount"] - global_mean) / global_std).round(2)
            if global_std > 0
            else 0.0
        )
        outliers = result.loc[result["amount"] > result["iqr_upper_fence"]].copy()
        return outliers.sort_values("amount", ascending=False).reset_index(drop=True)

    def detect_recurring_expenses(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify potential recurring commitments across multiple months."""
        exp = self.filter_expenses(df)
        if exp.empty:
            return pd.DataFrame(
                columns=[
                    "description",
                    "category",
                    "occurrences",
                    "months_active",
                    "avg_amount",
                    "cv",
                ]
            )
        m_col = self._month_column(exp)
        grouped = (
            exp.groupby("description", as_index=False)
            .agg(
                category=("category", lambda s: s.mode().iloc[0] if not s.empty else "Uncategorized"),
                occurrences=("amount", "count"),
                months_active=(m_col, "nunique"),
                avg_amount=("amount", "mean"),
                std_amount=("amount", "std"),
            )
        )
        grouped["std_amount"] = grouped["std_amount"].fillna(0.0)
        grouped["cv"] = np.where(
            grouped["avg_amount"] > 0,
            grouped["std_amount"] / grouped["avg_amount"],
            np.inf,
        )
        recurring = grouped.loc[
            (grouped["months_active"] >= 2)
            & (grouped["occurrences"] >= 2)
            & (grouped["cv"] <= 0.25)
        ].copy()
        recurring["avg_amount"] = recurring["avg_amount"].round(2)
        recurring["cv"] = recurring["cv"].round(3)
        return recurring.sort_values(
            ["months_active", "avg_amount"], ascending=[False, False]
        ).reset_index(drop=True)

    def eda_summary(self, df: pd.DataFrame) -> Dict[str, object]:
        """Produce structured EDA statistics, missing/duplicate audit, and pivot tables."""
        exp = self.filter_expenses(df)
        m_col = self._month_column(exp if not exp.empty else df)

        missing_counts = df.isna().sum().to_dict()
        dup_count = (
            int(df["is_potential_duplicate"].sum())
            if "is_potential_duplicate" in df.columns
            else int(df.duplicated().sum())
        )

        if not exp.empty:
            arr = exp["amount"].to_numpy(dtype=float)
            stats = {
                "count": int(len(arr)),
                "mean": round(float(np.mean(arr)), 2),
                "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
                "min": round(float(np.min(arr)), 2),
                "p25": round(float(np.percentile(arr, 25)), 2),
                "median": round(float(np.median(arr)), 2),
                "p75": round(float(np.percentile(arr, 75)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "max": round(float(np.max(arr)), 2),
                "iqr": round(
                    float(np.percentile(arr, 75) - np.percentile(arr, 25)), 2
                ),
                "skewness": round(float(exp["amount"].skew()) if len(arr) > 2 else 0.0, 3),
            }
            pivot = (
                exp.groupby([m_col, "category"])["amount"]
                .sum()
                .unstack(fill_value=0.0)
                .round(2)
                .sort_index()
            )
            num_cols = pd.DataFrame(
                {
                    "amount": exp["amount"].astype(float),
                    "day_of_week_num": exp["date"].dt.day_of_week.astype(float),
                    "day_of_month": exp["date"].dt.day.astype(float),
                    "month_num": exp["date"].dt.month.astype(float),
                }
            )
            corr = (
                num_cols.corr(numeric_only=True).round(3)
                if len(num_cols) >= 10 and num_cols["month_num"].nunique() > 1
                else pd.DataFrame()
            )
        else:
            stats = {}
            pivot = pd.DataFrame()
            corr = pd.DataFrame()

        return {
            "total_records": int(len(df)),
            "expense_records": int(len(exp)),
            "date_min": df["date"].min() if not df.empty else None,
            "date_max": df["date"].max() if not df.empty else None,
            "missing_counts": missing_counts,
            "duplicate_count": dup_count,
            "descriptive_stats": stats,
            "monthly_category_pivot": pivot,
            "correlation_matrix": corr,
        }

    def forecast_next_month(
        self, df: pd.DataFrame, min_months: int = 6
    ) -> ForecastResult:
        """Compare baseline time-series estimators using rolling-origin CV when data suffices."""
        monthly = self.monthly_trend(df)
        n = len(monthly)
        if n < min_months:
            return ForecastResult(
                available=False,
                months_observed=n,
                min_months_required=min_months,
                reason=(
                    f"Insufficient monthly history for forecasting: observed {n} month(s), "
                    f"while at least {min_months} chronological months are required for rolling-origin validation."
                ),
                limitations=[
                    "At least 6 monthly observations are enforced to prevent overfitting short-window noise."
                ],
            )

        y = monthly["amount"].to_numpy(dtype=float)
        start_origin = max(3, n // 2)
        if start_origin >= n:
            start_origin = n - 1

        models = {
            "Historical Mean": lambda hist: float(np.mean(hist)),
            "3-Month Moving Average": lambda hist: float(np.mean(hist[-3:])),
            "Linear Trend Regression": self._linear_trend_predict,
        }

        comparisons: List[ForecastModelScore] = []
        residuals_by_model: Dict[str, np.ndarray] = {}

        for name, fn in models.items():
            preds = []
            actuals = []
            for t in range(start_origin, n):
                preds.append(fn(y[:t]))
                actuals.append(y[t])
            preds_arr = np.asarray(preds, dtype=float)
            actuals_arr = np.asarray(actuals, dtype=float)
            errors = actuals_arr - preds_arr
            mae = float(np.mean(np.abs(errors)))
            rmse = float(np.sqrt(np.mean(errors**2)))
            next_est = max(0.0, fn(y))
            comparisons.append(
                ForecastModelScore(
                    model_name=name,
                    mae=round(mae, 2),
                    rmse=round(rmse, 2),
                    next_month_estimate=round(next_est, 2),
                )
            )
            residuals_by_model[name] = errors

        comparisons.sort(key=lambda m: (m.rmse, m.mae))
        best = comparisons[0]
        best_res = residuals_by_model[best.model_name]
        spread = float(np.std(best_res, ddof=1)) if len(best_res) > 1 else best.rmse

        last_period = pd.Period(monthly["month"].iloc[-1], freq="M")
        next_label = str(last_period + 1)

        return ForecastResult(
            available=True,
            months_observed=n,
            min_months_required=min_months,
            selected_model=best.model_name,
            next_month_label=next_label,
            point_estimate=best.next_month_estimate,
            lower_bound=round(max(0.0, best.next_month_estimate - 1.96 * spread), 2),
            upper_bound=round(best.next_month_estimate + 1.96 * spread, 2),
            mae=best.mae,
            rmse=best.rmse,
            model_comparisons=comparisons,
            limitations=[
                "Forecasts are statistical estimates derived solely from aggregate monthly spend.",
                f"Validation used {n - start_origin} rolling-origin holdout step(s); sudden lifestyle or annual bills are not modeled.",
            ],
        )

    @staticmethod
    def _linear_trend_predict(hist: np.ndarray) -> float:
        x = np.arange(len(hist), dtype=float)
        if len(hist) < 2 or np.allclose(hist, hist[0]):
            return float(hist[-1])
        slope, intercept = np.polyfit(x, hist, 1)
        return float(slope * len(hist) + intercept)


class Predictor(FinancialAnalytics):
    """Backward-compatible facade preserving original Predictor method signatures."""

    def budget_recommendations(
        self,
        df: pd.DataFrame,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
    ) -> List[str]:
        from src.recommender import BudgetRecommender

        recommender = BudgetRecommender(analytics=self)
        recs = recommender.generate(
            df=df,
            income=income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=category_budgets,
        )
        return [
            f"[{r.severity}] {r.title}: {r.explanation} Action: {r.suggested_action} ({format_inr(r.supporting_amount)})"
            if r.supporting_amount is not None
            else f"[{r.severity}] {r.title}: {r.explanation} Action: {r.suggested_action}"
            for r in recs
        ]
