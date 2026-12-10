"""Structured, explainable, rule-based budget recommendation engine.

Clearly separated from ML text classification and time-series forecasting:
all guidance here is deterministic rule-based budgeting assistance derived
from observed transaction totals, income, savings goals, and category limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from src.config import DEFAULT_CATEGORY_BUDGETS, format_inr
from src.predictor import FinancialAnalytics


RECOMMENDATION_DISCLAIMER = (
    "Informational Budgeting Assistance Only: These rule-based recommendations are "
    "computed from your recorded transactions, stated income, and budget limits. "
    "They are distinct from ML category classification and do not constitute "
    "certified financial, tax, or investment advice."
)

SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Info": 3}


@dataclass
class Recommendation:
    """A single explainable, prioritized budget recommendation."""

    title: str
    severity: str
    scope: str
    supporting_figures: Dict[str, str]
    explanation: str
    suggested_action: str
    estimated_impact: Optional[str] = None
    supporting_amount: Optional[float] = None


@dataclass
class ControlTarget:
    """Concrete, file-grounded monthly spending adjustment target for one category."""

    category: str
    spending_type: str
    actual_monthly: float
    share_pct: float
    top_merchants: str
    suggested_cut_pct: float
    suggested_monthly_cap: float
    monthly_savings: float
    rationale: str


@dataclass
class FileAdvisory:
    """Data-grounded narrative advisory synthesized directly from the active transaction file."""

    headline: str
    diagnosis: str
    control_targets: List[ControlTarget]
    projected_monthly_spend: float
    projected_monthly_surplus: float
    top_merchants_summary: List[Dict[str, object]]


class BudgetRecommender:
    """Generates prioritized, explainable budget recommendations from transaction analytics."""

    def __init__(self, analytics: Optional[FinancialAnalytics] = None) -> None:
        self.analytics = analytics or FinancialAnalytics()

    def generate(
        self,
        df: pd.DataFrame,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
    ) -> List[Recommendation]:
        """Evaluate 12 financial dimensions and return prioritized recommendations."""
        budgets = category_budgets or DEFAULT_CATEGORY_BUDGETS
        exp = self.analytics.filter_expenses(df)
        if exp.empty:
            return [
                Recommendation(
                    title="Insufficient expense records",
                    severity="Info",
                    scope="Data Quality",
                    supporting_figures={"Expense Rows": "0"},
                    explanation="No valid expense transactions were found to evaluate spending or budget utilization.",
                    suggested_action="Upload a CSV with valid expense rows or adjust active date and category filters.",
                )
            ]

        summary = self.analytics.savings_analysis(
            df,
            income=income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
        )
        variance_df = self.analytics.budget_variance(df, budgets)
        cat_df = self.analytics.category_split(df)
        monthly_df = self.analytics.monthly_trend(df)
        recurring_df = self.analytics.detect_recurring_expenses(df)
        anomalies_df = self.analytics.detect_anomalies_iqr(df)

        recommendations: List[Recommendation] = []
        monthly_income = float(summary["monthly_income"])
        avg_monthly = float(summary["avg_monthly"])
        months = int(summary["total_months"])
        surplus = float(summary["monthly_surplus"])
        savings_rate = summary["savings_rate_%"]
        util_pct = summary["income_utilization_%"]

        # 1-3. Income vs expenditure, surplus/deficit, and negative/low savings rate
        if monthly_income <= 0:
            recommendations.append(
                Recommendation(
                    title="Monthly income not configured",
                    severity="High",
                    scope="Income & Cash Flow",
                    supporting_figures={
                        "Monthly Income": format_inr(monthly_income),
                        "Avg Monthly Spend": format_inr(avg_monthly),
                    },
                    explanation=(
                        f"Your monthly income is set to {format_inr(monthly_income)}, so savings rate "
                        "and income utilization cannot be computed meaningfully."
                    ),
                    suggested_action="Enter your actual net monthly income in Budget & Settings to unlock surplus, deficit, and savings-goal guidance.",
                )
            )
        elif surplus < 0:
            deficit = abs(surplus)
            recommendations.append(
                Recommendation(
                    title="Monthly budget deficit",
                    severity="Critical",
                    scope="Income & Cash Flow",
                    supporting_figures={
                        "Monthly Income": format_inr(monthly_income),
                        "Avg Monthly Spend": format_inr(avg_monthly),
                        "Monthly Deficit": format_inr(deficit),
                        "Income Utilization": f"{util_pct:.1f}%",
                        "Actual Savings Rate": f"{savings_rate:.1f}%",
                    },
                    explanation=(
                        f"Your average monthly expenses are {format_inr(avg_monthly)} against a monthly "
                        f"income of {format_inr(monthly_income)}, resulting in a monthly deficit of "
                        f"{format_inr(deficit)}. Expenditure is {util_pct:.1f}% of income."
                    ),
                    suggested_action=(
                        "Review recurring commitments and discretionary spending categories before "
                        "setting additional savings targets. Focus first on closing the monthly gap."
                    ),
                    estimated_impact=(
                        f"Reducing monthly expenses by {format_inr(deficit)} is required to reach cash-flow break-even."
                    ),
                    supporting_amount=deficit,
                )
            )
        else:
            # Positive surplus — evaluate savings goal gap (Rule 4)
            goal_amt = float(summary["savings_goal_amount"])
            goal_gap = float(summary["savings_goal_gap"])
            if goal_gap > 0 and savings_goal_pct > 0:
                recommendations.append(
                    Recommendation(
                        title="Savings goal shortfall",
                        severity="Medium",
                        scope="Savings Goal",
                        supporting_figures={
                            "Monthly Surplus": format_inr(surplus),
                            "Target Savings": f"{format_inr(goal_amt)} ({savings_goal_pct:.0f}%)",
                            "Monthly Shortfall": format_inr(goal_gap),
                            "Actual Savings Rate": f"{savings_rate:.1f}%",
                        },
                        explanation=(
                            f"You generate a monthly surplus of {format_inr(surplus)} ({savings_rate:.1f}% of income), "
                            f"which is {format_inr(goal_gap)} below your {savings_goal_pct:.0f}% savings target ({format_inr(goal_amt)})."
                        ),
                        suggested_action=(
                            "Trim discretionary category budgets gradually or automate transferring the existing "
                            f"{format_inr(surplus)} surplus at the start of each month."
                        ),
                        estimated_impact=f"Reallocating {format_inr(goal_gap)}/month closes the savings goal gap.",
                        supporting_amount=goal_gap,
                    )
                )
            elif savings_rate is not None and savings_rate >= savings_goal_pct:
                recommendations.append(
                    Recommendation(
                        title="Savings target met",
                        severity="Info",
                        scope="Savings Goal",
                        supporting_figures={
                            "Monthly Surplus": format_inr(surplus),
                            "Actual Savings Rate": f"{savings_rate:.1f}%",
                            "Savings Target": f"{savings_goal_pct:.0f}%",
                        },
                        explanation=(
                            f"Your average monthly surplus of {format_inr(surplus)} ({savings_rate:.1f}% of income) "
                            f"meets or exceeds your {savings_goal_pct:.0f}% target."
                        ),
                        suggested_action="Maintain current category limits and periodically review emergency-fund reserves.",
                        supporting_amount=surplus,
                    )
                )

        # 5. Category budget overruns (actual monthly vs planned monthly)
        overruns = variance_df.loc[variance_df["status"] == "Over Budget"].copy()
        if not overruns.empty:
            overruns["over_amount"] = (
                overruns["actual_monthly"] - overruns["planned_monthly"]
            )
            overruns = overruns.sort_values("over_amount", ascending=False)
            top_over = overruns.iloc[0]
            total_over = float(overruns["over_amount"].sum())
            over_names = ", ".join(overruns["category"].tolist())
            recommendations.append(
                Recommendation(
                    title=f"Category budget overrun ({top_over['category']})",
                    severity="High" if len(overruns) >= 2 or top_over["utilization_pct"] >= 130 else "Medium",
                    scope="Category Budgets",
                    supporting_figures={
                        "Over-Budget Categories": over_names,
                        f"{top_over['category']} Actual/Mo": format_inr(float(top_over["actual_monthly"])),
                        f"{top_over['category']} Limit/Mo": format_inr(float(top_over["planned_monthly"])),
                        "Combined Monthly Overrun": format_inr(total_over),
                    },
                    explanation=(
                        f"{len(overruns)} categor{'y' if len(overruns) == 1 else 'ies'} exceeded planned monthly limits. "
                        f"{top_over['category']} averaged {format_inr(float(top_over['actual_monthly']))}/month against "
                        f"a {format_inr(float(top_over['planned_monthly']))} limit ({top_over['utilization_pct']:.1f}% utilization)."
                    ),
                    suggested_action=(
                        "Audit high-frequency purchases in over-budget categories or adjust unrealistic limits to reflect essential needs."
                    ),
                    estimated_impact=f"Returning over-budget categories to their planned limits saves {format_inr(total_over)}/month.",
                    supporting_amount=total_over,
                )
            )

        # 6. Essential vs discretionary spending mix
        ess_total = float(summary["essential_total"])
        disc_total = float(summary["discretionary_total"])
        total_spent = float(summary["total_spent"])
        if total_spent > 0 and (ess_total + disc_total) > 0:
            disc_pct = (disc_total / total_spent) * 100.0
            ess_pct = (ess_total / total_spent) * 100.0
            if disc_pct > 35.0:
                disc_monthly = disc_total / max(1, months)
                suggested_trim = round(disc_monthly * 0.15, 2)
                recommendations.append(
                    Recommendation(
                        title="Elevated discretionary spending share",
                        severity="High" if surplus < 0 else "Medium",
                        scope="Essential vs Discretionary",
                        supporting_figures={
                            "Discretionary Share": f"{disc_pct:.1f}% ({format_inr(disc_monthly)}/mo)",
                            "Essential Share": f"{ess_pct:.1f}%",
                        },
                        explanation=(
                            f"Discretionary categories account for {disc_pct:.1f}% of total spending "
                            f"({format_inr(disc_monthly)}/month), which leaves less headroom for essentials and savings."
                        ),
                        suggested_action=(
                            "Prioritize reducing discretionary purchases before attempting cuts to essential utilities, healthcare, or groceries."
                        ),
                        estimated_impact=f"A 15% discretionary reduction would free {format_inr(suggested_trim)}/month.",
                        supporting_amount=suggested_trim,
                    )
                )

        # 7. Month-over-month spending increases
        if len(monthly_df) >= 2:
            last_row = monthly_df.iloc[-1]
            prev_row = monthly_df.iloc[-2]
            mom_pct = last_row["mom_change_pct"]
            mom_amt = float(last_row["mom_change"])
            if pd.notna(mom_pct) and float(mom_pct) >= 15.0:
                recommendations.append(
                    Recommendation(
                        title="Month-over-month spending spike",
                        severity="Medium",
                        scope="Spending Trend",
                        supporting_figures={
                            f"{prev_row['month']}": format_inr(float(prev_row["amount"])),
                            f"{last_row['month']}": format_inr(float(last_row["amount"])),
                            "MoM Increase": f"+{format_inr(mom_amt)} (+{float(mom_pct):.1f}%)",
                        },
                        explanation=(
                            f"Spending rose from {format_inr(float(prev_row['amount']))} in {prev_row['month']} to "
                            f"{format_inr(float(last_row['amount']))} in {last_row['month']} (+{float(mom_pct):.1f}%)."
                        ),
                        suggested_action="Inspect transactions from the latest month to verify whether the increase reflects one-time purchases or recurring lifestyle creep.",
                        supporting_amount=mom_amt,
                    )
                )

        # 8. Recurring transactions & potential subscriptions
        if not recurring_df.empty:
            est_recurring_mo = float(recurring_df["avg_amount"].sum())
            top_items = ", ".join(recurring_df["description"].head(3).tolist())
            recommendations.append(
                Recommendation(
                    title="Recurring expenses detected",
                    severity="Info" if surplus >= 0 else "Medium",
                    scope="Recurring Commitments",
                    supporting_figures={
                        "Recurring Patterns": str(len(recurring_df)),
                        "Combined Avg Cycle": format_inr(est_recurring_mo),
                        "Top Examples": top_items,
                    },
                    explanation=(
                        f"Detected {len(recurring_df)} merchant/description pattern(s) repeating across multiple months "
                        f"with low amount variance (e.g., {top_items})."
                    ),
                    suggested_action="Audit active subscriptions and recurring memberships to cancel any underused services.",
                    supporting_amount=est_recurring_mo,
                )
            )

        # 9. High-value statistical outliers (IQR)
        if not anomalies_df.empty:
            top_out = anomalies_df.iloc[0]
            recommendations.append(
                Recommendation(
                    title="High-value outlier transactions",
                    severity="Medium",
                    scope="Anomaly Detection",
                    supporting_figures={
                        "Outlier Count": str(len(anomalies_df)),
                        "Largest Outlier": f"{top_out['description']} ({format_inr(float(top_out['amount']))})",
                        "Category IQR Fence": format_inr(float(top_out["iqr_upper_fence"])),
                    },
                    explanation=(
                        f"Identified {len(anomalies_df)} transaction(s) exceeding category IQR upper fences "
                        f"(largest: {format_inr(float(top_out['amount']))} vs fence {format_inr(float(top_out['iqr_upper_fence']))})."
                    ),
                    suggested_action="Separate one-off purchases from regular monthly budgets when evaluating recurring affordability.",
                    supporting_amount=float(top_out["amount"]),
                )
            )

        # 10. Spending concentration across categories
        if not cat_df.empty and float(cat_df.iloc[0]["pct_of_spend"]) > 35.0:
            top_cat = cat_df.iloc[0]
            recommendations.append(
                Recommendation(
                    title=f"High spending concentration in {top_cat['category']}",
                    severity="Medium",
                    scope="Category Concentration",
                    supporting_figures={
                        "Top Category": str(top_cat["category"]),
                        "Share of Spend": f"{float(top_cat['pct_of_spend']):.1f}%",
                        "Total Category Spend": format_inr(float(top_cat["amount"])),
                    },
                    explanation=(
                        f"{top_cat['category']} accounts for {float(top_cat['pct_of_spend']):.1f}% of all recorded spending, "
                        "creating single-category concentration risk."
                    ),
                    suggested_action=f"Set a firm monthly cap for {top_cat['category']} and track mid-month utilization.",
                    supporting_amount=float(top_cat["amount"]),
                )
            )

        # 11. Realistic budget adjustment suggestion when total category budgets mismatch income
        total_planned = float(sum(budgets.values()))
        if monthly_income > 0 and total_planned > monthly_income:
            excess_plan = total_planned - monthly_income
            recommendations.append(
                Recommendation(
                    title="Planned category budgets exceed monthly income",
                    severity="High",
                    scope="Budget Alignment",
                    supporting_figures={
                        "Sum of Category Limits": format_inr(total_planned),
                        "Monthly Income": format_inr(monthly_income),
                        "Over-Allocation": format_inr(excess_plan),
                    },
                    explanation=(
                        f"Your configured category limits sum to {format_inr(total_planned)}, which is "
                        f"{format_inr(excess_plan)} higher than your monthly income of {format_inr(monthly_income)}."
                    ),
                    suggested_action=(
                        f"Lower discretionary category limits so total planned spending stays at or below "
                        f"{format_inr(monthly_income * (1 - savings_goal_pct / 100.0))}."
                    ),
                    estimated_impact=f"Aligning limits frees {format_inr(excess_plan)}/month of planned capacity.",
                    supporting_amount=excess_plan,
                )
            )

        # 12. Data sufficiency and reliability notice
        if months < 3 or len(exp) < 20:
            recommendations.append(
                Recommendation(
                    title="Limited historical sample size",
                    severity="Info",
                    scope="Data Reliability",
                    supporting_figures={
                        "Months Observed": str(months),
                        "Expense Transactions": str(len(exp)),
                    },
                    explanation=(
                        f"Current analysis covers {months} month(s) and {len(exp)} expense transaction(s). "
                        "Short histories are sensitive to one-time purchases."
                    ),
                    suggested_action="Upload at least 3–6 months of transaction history for more stable monthly averages and forecasting.",
                )
            )

        recommendations.sort(key=lambda r: SEVERITY_ORDER.get(r.severity, 99))
        return recommendations

    def generate_file_advisory(
        self,
        df: pd.DataFrame,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
        source_name: str = "uploaded file",
    ) -> FileAdvisory:
        """Build a file-grounded spending control plan citing exact categories & merchants."""
        budgets = category_budgets or DEFAULT_CATEGORY_BUDGETS
        exp = self.analytics.filter_expenses(df)
        if exp.empty:
            return FileAdvisory(
                headline="No expense transactions available to analyze.",
                diagnosis="Upload a valid CSV or adjust filters to generate file-specific spending controls.",
                control_targets=[],
                projected_monthly_spend=0.0,
                projected_monthly_surplus=float(income),
                top_merchants_summary=[],
            )

        summary = self.analytics.savings_analysis(
            df, income=income, savings_goal_pct=savings_goal_pct, category_budgets=budgets
        )
        cat_df = self.analytics.category_split(df)
        variance_df = self.analytics.budget_variance(df, budgets)
        months = max(1, int(summary["total_months"]))
        monthly_income = float(summary["monthly_income"])
        avg_monthly = float(summary["avg_monthly"])
        surplus = float(summary["monthly_surplus"])
        goal_amt = float(summary["savings_goal_amount"])

        # Top merchants overall in the file
        merch_df = (
            exp.groupby("description", as_index=False)
            .agg(
                category=("category", lambda s: s.mode().iloc[0]),
                total_spend=("amount", "sum"),
                tx_count=("amount", "count"),
            )
            .sort_values("total_spend", ascending=False)
            .head(5)
        )
        merch_df["monthly_avg"] = (merch_df["total_spend"] / months).round(2)
        top_merchants_summary = merch_df.to_dict(orient="records")

        # Required monthly reduction to hit savings target (or break even if no income set)
        target_spend = max(0.0, monthly_income - goal_amt) if monthly_income > 0 else avg_monthly * 0.85
        needed_cut = max(0.0, avg_monthly - target_spend)

        # Headline & Diagnosis grounded strictly in actual file metrics
        top_cat = cat_df.iloc[0]
        if monthly_income <= 0:
            headline = f"Monthly income is ₹0 — average file spend is {format_inr(avg_monthly)}/month."
            diagnosis = (
                f"Across {months} month(s) in {source_name}, total spending is {format_inr(float(summary['total_spent']))} "
                f"({int(summary['total_transactions'])} transactions). Largest expense driver is {top_cat['category']} "
                f"at {format_inr(float(top_cat['amount']) / months)}/month ({float(top_cat['pct_of_spend']):.1f}%)."
            )
        elif surplus < 0:
            deficit = abs(surplus)
            headline = (
                f"Action Required: Your file shows a {format_inr(deficit)}/month deficit "
                f"({float(summary['income_utilization_%']):.1f}% of income spent)."
            )
            diagnosis = (
                f"In {source_name}, average monthly spend is {format_inr(avg_monthly)} against {format_inr(monthly_income)} income. "
                f"Your top category is {top_cat['category']} ({format_inr(float(top_cat['amount']) / months)}/mo, "
                f"{float(top_cat['pct_of_spend']):.1f}% of spend). Closing the deficit and reaching your "
                f"{savings_goal_pct:.0f}% savings goal requires trimming {format_inr(needed_cut)}/month."
            )
        elif float(summary["savings_goal_gap"]) > 0:
            gap = float(summary["savings_goal_gap"])
            headline = (
                f"On Track for Surplus ({format_inr(surplus)}/mo), {format_inr(gap)}/mo short of savings goal."
            )
            diagnosis = (
                f"Your file shows {format_inr(avg_monthly)}/month average spend ({float(summary['savings_rate_%']):.1f}% savings rate). "
                f"Controlling {top_cat['category']} and discretionary leaks by {format_inr(gap)}/month achieves your "
                f"{savings_goal_pct:.0f}% target ({format_inr(goal_amt)}/month)."
            )
        else:
            headline = f"Healthy Cash Flow: Saving {format_inr(surplus)}/month ({float(summary['savings_rate_%']):.1f}%)."
            diagnosis = (
                f"Your file spend averages {format_inr(avg_monthly)}/month against {format_inr(monthly_income)} income, "
                f"exceeding your {savings_goal_pct:.0f}% target. Below are the highest-spend categories in your file to monitor."
            )

        # Build prioritized per-category control targets (Discretionary & Over-Budget first)
        merged = cat_df.merge(
            variance_df[["category", "planned_monthly", "status"]],
            on="category",
            how="left",
        )
        merged["actual_monthly"] = merged["amount"] / months
        merged["priority_rank"] = (
            (merged["spending_type"] != "Discretionary").astype(int) * 2
            + (merged["status"] != "Over Budget").astype(int)
        )
        merged = merged.sort_values(
            ["priority_rank", "actual_monthly"], ascending=[True, False]
        )

        control_targets: List[ControlTarget] = []
        remaining_cut = needed_cut
        total_planned_savings = 0.0

        for _, row in merged.iterrows():
            cat = str(row["category"])
            act_mo = float(row["actual_monthly"])
            if act_mo <= 0:
                continue
            sp_type = str(row["spending_type"])
            share_pct = float(row["pct_of_spend"])
            planned = float(row.get("planned_monthly", 0.0) or 0.0)
            status = str(row.get("status", "Within Budget"))

            cat_merch = (
                exp.loc[exp["category"] == cat]
                .groupby("description")["amount"]
                .sum()
                .sort_values(ascending=False)
                .head(3)
                .index.tolist()
            )
            top_m_str = ", ".join(cat_merch) if cat_merch else "N/A"

            if needed_cut > 0:
                max_cut_pct = 0.30 if sp_type == "Discretionary" else 0.15
                if status == "Over Budget" and planned > 0:
                    overrun = act_mo - planned
                    suggested_save = min(act_mo * max_cut_pct, max(overrun, remaining_cut * 0.35))
                else:
                    suggested_save = min(act_mo * max_cut_pct, remaining_cut * 0.40)
                suggested_save = round(max(0.0, suggested_save), 2)
                cut_pct = round((suggested_save / act_mo) * 100.0, 1) if act_mo > 0 else 0.0
            else:
                # Even when surplus exists, surface mild optimization on over-budget / discretionary top categories
                if status == "Over Budget" and planned > 0:
                    suggested_save = round(act_mo - planned, 2)
                    cut_pct = round((suggested_save / act_mo) * 100.0, 1)
                else:
                    suggested_save = 0.0
                    cut_pct = 0.0

            if suggested_save > 0 or len(control_targets) < 3:
                cap = round(max(0.0, act_mo - suggested_save), 2)
                if status == "Over Budget" and planned > 0:
                    rationale = (
                        f"Exceeds your {format_inr(planned)}/mo limit by {format_inr(act_mo - planned)}/mo; "
                        f"main drivers in file: {top_m_str}."
                    )
                elif sp_type == "Discretionary":
                    rationale = (
                        f"Discretionary category ({share_pct:.1f}% of spend); trimming {cut_pct:.0f}% on "
                        f"{top_m_str} frees cash without impacting essentials."
                    )
                else:
                    rationale = (
                        f"Essential category ({share_pct:.1f}% of spend) driven by {top_m_str}; "
                        f"target modest optimization ({cut_pct:.0f}%) rather than deep cuts."
                    )

                control_targets.append(
                    ControlTarget(
                        category=cat,
                        spending_type=sp_type,
                        actual_monthly=round(act_mo, 2),
                        share_pct=round(share_pct, 1),
                        top_merchants=top_m_str,
                        suggested_cut_pct=cut_pct,
                        suggested_monthly_cap=cap,
                        monthly_savings=suggested_save,
                        rationale=rationale,
                    )
                )
                remaining_cut = max(0.0, remaining_cut - suggested_save)
                total_planned_savings += suggested_save

            if len(control_targets) >= 5:
                break

        projected_spend = round(max(0.0, avg_monthly - total_planned_savings), 2)
        projected_surplus = round(monthly_income - projected_spend, 2)

        return FileAdvisory(
            headline=headline,
            diagnosis=diagnosis,
            control_targets=control_targets,
            projected_monthly_spend=projected_spend,
            projected_monthly_surplus=projected_surplus,
            top_merchants_summary=top_merchants_summary,
        )

    def answer_file_question(
        self,
        df: pd.DataFrame,
        question_key: str,
        income: float = 50000.0,
        savings_goal_pct: float = 20.0,
        category_budgets: Optional[Dict[str, float]] = None,
    ) -> str:
        """Answer common user questions deterministically using exact figures from the file."""
        exp = self.analytics.filter_expenses(df)
        if exp.empty:
            return "No expense rows are available in the current selection."

        summary = self.analytics.savings_analysis(
            df, income=income, savings_goal_pct=savings_goal_pct, category_budgets=category_budgets
        )
        months = max(1, int(summary["total_months"]))
        cat_df = self.analytics.category_split(df)

        if question_key == "Where is most of my money going?":
            top3 = cat_df.head(3)
            parts = [
                f"{r['category']} ({format_inr(float(r['amount']) / months)}/mo, {float(r['pct_of_spend']):.1f}%)"
                for _, r in top3.iterrows()
            ]
            return (
                f"Across {months} month(s), your top 3 spending categories are: "
                + "; ".join(parts)
                + f". Essential categories represent {format_inr(float(summary['essential_total']))} total, "
                f"while discretionary categories represent {format_inr(float(summary['discretionary_total']))}."
            )

        if question_key == "Which merchants cost me the most?":
            top_m = (
                exp.groupby("description", as_index=False)
                .agg(total=("amount", "sum"), count=("amount", "count"), cat=("category", lambda s: s.mode().iloc[0]))
                .sort_values("total", ascending=False)
                .head(5)
            )
            lines = [
                f"{r['description']} ({r['cat']}): {format_inr(float(r['total']))} across {int(r['count'])} txns"
                for _, r in top_m.iterrows()
            ]
            return "Top 5 merchants/descriptions by total spend in your file: " + " | ".join(lines) + "."

        if question_key == "How much do I need to cut to hit my savings goal?":
            surplus = float(summary["monthly_surplus"])
            goal_amt = float(summary["savings_goal_amount"])
            gap = float(summary["savings_goal_gap"])
            if income <= 0:
                return "Set a positive monthly income in the sidebar to compute your exact savings target."
            if gap <= 0:
                return (
                    f"You already meet your {savings_goal_pct:.0f}% target ({format_inr(goal_amt)}/mo) "
                    f"with a monthly surplus of {format_inr(surplus)}."
                )
            return (
                f"Your current monthly surplus is {format_inr(surplus)} against a {savings_goal_pct:.0f}% target "
                f"of {format_inr(goal_amt)}/mo. Reducing total spending by {format_inr(gap)}/month "
                f"(about {gap / float(summary['avg_monthly']) * 100:.1f}% of current spend) closes this gap."
            )

        if question_key == "Which recurring or unusual expenses should I inspect?":
            rec_df = self.analytics.detect_recurring_expenses(df)
            out_df = self.analytics.detect_anomalies_iqr(df)
            rec_txt = (
                f"{len(rec_df)} recurring pattern(s) detected (top: {rec_df.iloc[0]['description']} avg {format_inr(float(rec_df.iloc[0]['avg_amount']))})"
                if not rec_df.empty
                else "no consistent multi-month recurring patterns detected"
            )
            out_txt = (
                f"{len(out_df)} statistical outlier(s) above category IQR fences (largest: {out_df.iloc[0]['description']} at {format_inr(float(out_df.iloc[0]['amount']))})"
                if not out_df.empty
                else "no statistical outliers detected"
            )
            return f"In your file: {rec_txt}; and {out_txt}."

        return "Select one of the guided analysis questions to inspect exact figures from your file."
