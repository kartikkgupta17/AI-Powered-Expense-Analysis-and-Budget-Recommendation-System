"""Tabular, text, and downloadable Markdown financial report generation utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from src.config import DEFAULT_CATEGORY_BUDGETS, format_inr
from src.predictor import FinancialAnalytics


class ReportGenerator:
    """Generates summary tables, text digests, CSV bytes, and Markdown financial reports."""

    def __init__(self, analytics: FinancialAnalytics | None = None) -> None:
        self.analytics = analytics or FinancialAnalytics()

    def monthly_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        exp = self.analytics.filter_expenses(df)
        if exp.empty or "category" not in exp.columns:
            return pd.DataFrame()
        m_col = "year_month" if "year_month" in exp.columns else "month"
        return (
            exp.groupby([m_col, "category"])["amount"]
            .sum()
            .unstack(fill_value=0.0)
            .round(2)
            .sort_index()
        )

    def top_transactions(self, df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        exp = self.analytics.filter_expenses(df)
        if exp.empty:
            return pd.DataFrame(columns=["date", "description", "amount", "category"])
        cols = [
            c
            for c in ["date", "description", "amount", "category", "confidence"]
            if c in exp.columns
        ]
        return exp.nlargest(n, "amount")[cols].reset_index(drop=True)

    def generate_text_summary(self, savings_info: Dict[str, object]) -> str:
        income = float(savings_info.get("monthly_income", 0.0))
        rate = savings_info.get("savings_rate_%")
        util = savings_info.get("income_utilization_%")
        surplus = float(savings_info.get("monthly_surplus", 0.0))
        surplus_label = "Monthly Surplus" if surplus >= 0 else "Monthly Deficit"

        lines = [
            f"Monthly Income      : {format_inr(income)}",
            f"Total Net Spent     : {format_inr(float(savings_info.get('total_spent', 0.0)))}",
            f"Avg Monthly Spend   : {format_inr(float(savings_info.get('avg_monthly', 0.0)))}",
            f"{surplus_label:<20}: {format_inr(abs(surplus))}",
            f"Savings Rate        : {f'{rate:.1f}%' if rate is not None else 'N/A (Zero Income)'}",
            f"Income Utilization  : {f'{util:.1f}%' if util is not None else 'N/A'}",
            f"Top Category        : {savings_info.get('top_category', 'N/A')}",
            f"Months Analyzed     : {savings_info.get('total_months', 0)}",
        ]
        return "\n".join(lines)

    def generate_markdown_report(
        self,
        df: pd.DataFrame,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
        source_label: str = "Active Dataset",
    ) -> str:
        """Build a comprehensive, structured Markdown financial summary report."""
        from src.recommender import BudgetRecommender, RECOMMENDATION_DISCLAIMER

        budgets = category_budgets or DEFAULT_CATEGORY_BUDGETS
        recommender = BudgetRecommender(analytics=self.analytics)

        summary = self.analytics.savings_analysis(
            df,
            income=income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
        )
        cat_df = self.analytics.category_split(df)
        variance_df = self.analytics.budget_variance(df, budgets)
        advisory = recommender.generate_file_advisory(
            df,
            income=income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
            source_name=source_label,
        )
        recs = recommender.generate(
            df,
            income=income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
        )
        forecast = self.analytics.forecast_next_month(df)
        top_tx = self.top_transactions(df, n=5)

        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        rate = summary.get("savings_rate_%")
        util = summary.get("income_utilization_%")
        surplus = float(summary.get("monthly_surplus", 0.0))

        lines: List[str] = [
            "# AI-Powered Expense Analyzer — Financial Summary Report",
            "",
            f"- **Dataset Source:** {source_label}",
            f"- **Generated At:** {generated_at}",
            f"- **Months Analyzed:** {summary.get('total_months', 0)}",
            f"- **Expense Transactions:** {summary.get('total_transactions', 0):,}",
            "",
            "---",
            "",
            "## 1. Executive Cash-Flow Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Monthly Income | {format_inr(float(summary['monthly_income']))} |",
            f"| Period Income ({summary['total_months']} mo) | {format_inr(float(summary['total_income_period']))} |",
            f"| Total Net Expenses | {format_inr(float(summary['total_spent']))} |",
            f"| Average Monthly Expenses | {format_inr(float(summary['avg_monthly']))} |",
            f"| Monthly {'Surplus' if surplus >= 0 else 'Deficit'} | {format_inr(surplus)} |",
            f"| Savings Rate | {f'{rate:.1f}%' if rate is not None else 'N/A'} |",
            f"| Income Utilization | {f'{util:.1f}%' if util is not None else 'N/A'} |",
            f"| Target Savings ({savings_goal_pct:.1f}%) | {format_inr(float(summary['savings_goal_amount']))} / mo |",
            f"| Highest Spending Category | {summary['top_category']} ({summary['top_category_pct']:.1f}%) |",
            "",
            "## 2. Category-Wise Spending Breakdown",
            "",
        ]

        if cat_df.empty:
            lines.append("_No categorized expense rows available._")
        else:
            lines.extend(
                [
                    "| Category | Type | Total Spend | Share | Transactions | Avg / Txn |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for _, row in cat_df.iterrows():
                lines.append(
                    f"| {row['category']} | {row['spending_type']} | "
                    f"{format_inr(float(row['amount']))} | {float(row['pct_of_spend']):.1f}% | "
                    f"{int(row['tx_count'])} | {format_inr(float(row['avg_amount']))} |"
                )

        lines.extend(["", "## 3. Monthly Budget Variance (Actual vs. Planned)", ""])
        if variance_df.empty:
            lines.append("_No budget variance data available._")
        else:
            lines.extend(
                [
                    "| Category | Planned / Mo | Actual / Mo | Remaining / Mo | Utilization | Status |",
                    "| :--- | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for _, row in variance_df.iterrows():
                util_str = (
                    f"{float(row['utilization_pct']):.1f}%"
                    if pd.notna(row["utilization_pct"])
                    else "N/A"
                )
                lines.append(
                    f"| {row['category']} | {format_inr(float(row['planned_monthly']))} | "
                    f"{format_inr(float(row['actual_monthly']))} | {format_inr(float(row['remaining_monthly']))} | "
                    f"{util_str} | {row['status']} |"
                )

        lines.extend(
            [
                "",
                "## 4. File-Aware Spending Control Plan",
                "",
                f"**{advisory.headline}**",
                "",
                advisory.diagnosis,
                "",
            ]
        )
        if advisory.control_targets:
            lines.extend(
                [
                    "| Category | Actual / Mo | Suggested Cut | Target Cap / Mo | Monthly Savings | Top Drivers |",
                    "| :--- | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for ct in advisory.control_targets:
                lines.append(
                    f"| {ct.category} | {format_inr(ct.actual_monthly)} | "
                    f"{ct.suggested_cut_pct:.1f}% | {format_inr(ct.suggested_monthly_cap)} | "
                    f"{format_inr(ct.monthly_savings)} | {ct.top_merchants} |"
                )

        lines.extend(["", "## 5. Prioritized Rule-Based Recommendations", ""])
        for rec in recs:
            lines.append(f"- **[{rec.severity}] {rec.title}** ({rec.scope}): {rec.explanation} *Action:* {rec.suggested_action}")

        lines.extend(["", "## 6. Statistical Expense Forecast", ""])
        if forecast.available and forecast.point_estimate is not None:
            lines.append(
                f"- **Estimated Next Month ({forecast.next_month_label}):** "
                f"{format_inr(forecast.point_estimate)} using **{forecast.selected_model}** "
                f"(Rolling CV MAE: {format_inr(float(forecast.mae))}, RMSE: {format_inr(float(forecast.rmse))})"
            )
        else:
            lines.append(f"- {forecast.reason}")

        if not top_tx.empty:
            lines.extend(["", "## 7. Top 5 Highest Expense Transactions", ""])
            lines.extend(["| Date | Description | Category | Amount |", "| :--- | :--- | :--- | ---: |"])
            for _, row in top_tx.iterrows():
                dt_str = (
                    row["date"].strftime("%Y-%m-%d")
                    if hasattr(row["date"], "strftime")
                    else str(row["date"])[:10]
                )
                lines.append(
                    f"| {dt_str} | {row['description']} | {row['category']} | {format_inr(float(row['amount']))} |"
                )

        lines.extend(["", "---", "", f"> {RECOMMENDATION_DISCLAIMER}", ""])
        return "\n".join(lines)

    @staticmethod
    def to_csv_bytes(df: pd.DataFrame) -> bytes:
        """Serialize a DataFrame to UTF-8 CSV bytes for download."""
        export_cols = [
            c
            for c in [
                "date",
                "raw_description",
                "description",
                "amount",
                "record_type",
                "category",
                "category_source",
                "confidence",
                "needs_review",
                "is_potential_duplicate",
            ]
            if c in df.columns
        ]
        target = df[export_cols] if export_cols else df
        return target.to_csv(index=False).encode("utf-8")
