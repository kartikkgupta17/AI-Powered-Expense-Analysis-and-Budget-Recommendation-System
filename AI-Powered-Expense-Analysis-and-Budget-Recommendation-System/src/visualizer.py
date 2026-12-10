"""Matplotlib and Seaborn financial and ML evaluation visualizations."""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.predictor import ForecastResult


def _compact_inr_formatter(value: float, _pos: int) -> str:
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 10_000_000:
        return f"{sign}₹{abs_val / 10_000_000:.1f}Cr"
    if abs_val >= 100_000:
        return f"{sign}₹{abs_val / 100_000:.1f}L"
    if abs_val >= 1_000:
        return f"{sign}₹{abs_val / 1_000:.0f}K"
    return f"{sign}₹{abs_val:.0f}"


class Visualizer:
    """Renders balanced, publication-grade Matplotlib/Seaborn charts for FinTech analytics."""

    LIGHT_THEME: Dict[str, str] = {
        "bg": "#FFFFFF",
        "axes_bg": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "primary": "#1D4ED8",      # Crisp cobalt blue
        "secondary": "#0D9488",    # Muted FinTech teal
        "positive": "#15803D",     # Financial green
        "negative": "#DC2626",     # Restrained alert red
        "amber": "#D97706",        # Warm amber
        "slate": "#64748B",
        "accent_soft": "#DBEAFE",
    }

    DARK_THEME: Dict[str, str] = {
        "bg": "#111827",
        "axes_bg": "#172033",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "grid": "#263248",
        "spine": "#334155",
        "primary": "#60A5FA",      # Soft sky-cobalt
        "secondary": "#2DD4BF",    # Soft mint-teal
        "positive": "#34D399",     # Muted emerald
        "negative": "#F87171",     # Muted coral-red
        "amber": "#FBBF24",        # Soft gold
        "slate": "#64748B",
        "accent_soft": "#1E3A5F",
    }

    # Harmonious categorical palette for multi-category plots
    CATEGORY_PALETTE_LIGHT: List[str] = [
        "#1D4ED8", "#0D9488", "#0284C7", "#4F46E5", "#D97706", "#64748B"
    ]
    CATEGORY_PALETTE_DARK: List[str] = [
        "#60A5FA", "#2DD4BF", "#38BDF8", "#818CF8", "#FBBF24", "#94A3B8"
    ]

    def __init__(self, dark_mode: bool = False) -> None:
        self.dark_mode = dark_mode
        self.palette = self.DARK_THEME if dark_mode else self.LIGHT_THEME
        self.cat_palette = (
            self.CATEGORY_PALETTE_DARK if dark_mode else self.CATEGORY_PALETTE_LIGHT
        )

    def _style_axes(self, fig: plt.Figure, ax: plt.Axes, title: str) -> None:
        p = self.palette
        fig.patch.set_facecolor(p["bg"])
        ax.set_facecolor(p["axes_bg"])
        ax.set_title(
            title,
            fontsize=12.5,
            fontweight="bold",
            color=p["text"],
            loc="left",
            pad=12,
        )
        ax.tick_params(colors=p["muted"], labelsize=9.5)
        ax.xaxis.label.set_color(p["muted"])
        ax.yaxis.label.set_color(p["muted"])
        ax.grid(True, linestyle="--", linewidth=0.6, color=p["grid"], alpha=0.75)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(p["spine"])
            ax.spines[side].set_linewidth(0.85)

    def monthly_trend_chart(
        self,
        monthly_df: pd.DataFrame,
        show_moving_avg: bool = True,
        monthly_income: float | None = None,
    ) -> plt.Figure:
        """Matplotlib line chart of monthly expenditure with optional 3-month MA & income line."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=120)
        self._style_axes(fig, ax, "Monthly Expenditure Trend")

        if monthly_df.empty:
            ax.text(0.5, 0.5, "No monthly data available", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        x = np.arange(len(monthly_df))
        ax.plot(
            x,
            monthly_df["amount"],
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color=p["primary"],
            label="Monthly Spend",
        )
        if show_moving_avg and "rolling_3m_avg" in monthly_df.columns and len(monthly_df) >= 2:
            ax.plot(
                x,
                monthly_df["rolling_3m_avg"],
                linestyle="--",
                linewidth=1.5,
                color=p["secondary"],
                label="3-Month Moving Avg",
            )
        if monthly_income is not None and monthly_income > 0:
            ax.axhline(
                monthly_income,
                linestyle=":",
                linewidth=1.3,
                color=p["positive"],
                label=f"Income ({_compact_inr_formatter(monthly_income, 0)})",
            )
        ax.fill_between(x, monthly_df["amount"], color=p["primary"], alpha=0.09)
        ax.set_xticks(x)
        ax.set_xticklabels(monthly_df["month"], rotation=30, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_ylabel("Spend (INR)", fontsize=10)
        ax.legend(frameon=False, fontsize=9, labelcolor=p["text"], loc="upper left")
        fig.tight_layout()
        return fig

    def income_vs_expense_chart(
        self, monthly_df: pd.DataFrame, monthly_income: float
    ) -> plt.Figure:
        """Grouped bar chart comparing monthly income against actual monthly expenses."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=120)
        self._style_axes(fig, ax, "Monthly Income vs. Expenses")

        if monthly_df.empty:
            ax.text(0.5, 0.5, "No monthly data available", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        x = np.arange(len(monthly_df))
        width = 0.36
        incomes = np.full(len(monthly_df), float(monthly_income))
        expenses = monthly_df["amount"].to_numpy(dtype=float)

        ax.bar(
            x - width / 2,
            incomes,
            width=width,
            color=p["secondary"],
            alpha=0.82,
            label="Monthly Income",
        )
        # Cohesive slate-cobalt for within income, amber/muted-red when exceeding income
        bar_colors = [
            p["negative"] if (monthly_income > 0 and e > monthly_income) else p["primary"]
            for e in expenses
        ]
        ax.bar(
            x + width / 2,
            expenses,
            width=width,
            color=bar_colors,
            alpha=0.88,
            label="Expenses (Red = Over Income)",
        )

        if monthly_income > 0:
            ax.axhline(monthly_income, linestyle=":", linewidth=1.1, color=p["positive"], alpha=0.75)

        ax.set_xticks(x)
        ax.set_xticklabels(monthly_df["month"], rotation=30, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_ylabel("Amount (INR)", fontsize=10)
        ax.legend(frameon=False, fontsize=9, labelcolor=p["text"], loc="upper left")
        fig.tight_layout()
        return fig

    def category_bar_chart(self, cat_df: pd.DataFrame) -> plt.Figure:
        """Seaborn horizontal bar chart of category expenditure with share labels."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=120)
        self._style_axes(fig, ax, "Category-Wise Expenditure")

        if cat_df.empty:
            ax.text(0.5, 0.5, "No category data available", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        ordered = cat_df.sort_values("amount", ascending=True).reset_index(drop=True)
        palette_slice = [
            self.cat_palette[i % len(self.cat_palette)]
            for i in range(len(ordered))
        ]
        sns.barplot(
            data=ordered,
            x="amount",
            y="category",
            hue="category",
            palette=palette_slice,
            legend=False,
            ax=ax,
            orient="h",
        )
        max_amt = float(ordered["amount"].max()) if not ordered.empty else 1.0
        for idx, row in ordered.iterrows():
            pct = row.get("pct_of_spend", 0.0)
            ax.text(
                float(row["amount"]) + max_amt * 0.015,
                idx,
                f"{_compact_inr_formatter(float(row['amount']), 0)} ({pct:.1f}%)",
                va="center",
                fontsize=9.2,
                color=p["text"],
            )
        ax.set_xlim(0, max_amt * 1.35)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_xlabel("Total Spend (INR)", fontsize=10)
        ax.set_ylabel("")
        ax.grid(True, axis="x", linestyle="--", linewidth=0.55, color=p["grid"])
        ax.grid(False, axis="y")
        fig.tight_layout()
        return fig

    def actual_vs_planned_chart(self, variance_df: pd.DataFrame) -> plt.Figure:
        """Grouped bar chart comparing planned monthly budget vs actual monthly spend."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=120)
        self._style_axes(fig, ax, "Actual vs. Planned Monthly Budget")

        if variance_df.empty:
            ax.text(0.5, 0.5, "No budget comparison data", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        x = np.arange(len(variance_df))
        width = 0.36
        ax.bar(
            x - width / 2,
            variance_df["planned_monthly"],
            width=width,
            color=p["slate"],
            alpha=0.68,
            label="Planned Limit / Mo",
        )
        actual_colors = [
            p["negative"] if s == "Over Budget" else (p["amber"] if s == "Near Limit" else p["secondary"])
            for s in variance_df["status"]
        ]
        ax.bar(
            x + width / 2,
            variance_df["actual_monthly"],
            width=width,
            color=actual_colors,
            alpha=0.9,
            label="Actual Spend / Mo",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(variance_df["category"], rotation=20, ha="right", fontsize=9.2)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_ylabel("Monthly Amount (INR)", fontsize=10)
        ax.legend(frameon=False, fontsize=9, labelcolor=p["text"], loc="upper right")
        fig.tight_layout()
        return fig

    def amount_histogram_chart(self, exp_df: pd.DataFrame) -> plt.Figure:
        """Seaborn histogram of transaction amounts with mean and median markers."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=120)
        self._style_axes(fig, ax, "Transaction Amount Distribution")

        if exp_df.empty:
            ax.text(0.5, 0.5, "No expense records", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        sns.histplot(
            exp_df["amount"],
            bins=min(25, max(8, len(exp_df) // 15)),
            kde=len(exp_df) >= 15,
            color=p["primary"],
            edgecolor=p["bg"],
            alpha=0.72,
            ax=ax,
        )
        mean_val = float(exp_df["amount"].mean())
        med_val = float(exp_df["amount"].median())
        ax.axvline(mean_val, color=p["amber"], linestyle="--", linewidth=1.4, label=f"Mean: ₹{mean_val:,.0f}")
        ax.axvline(med_val, color=p["secondary"], linestyle="-", linewidth=1.4, label=f"Median: ₹{med_val:,.0f}")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_xlabel("Transaction Amount (INR)", fontsize=8.5)
        ax.set_ylabel("Frequency", fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.8, labelcolor=p["text"])
        fig.tight_layout()
        return fig

    def category_boxplot_chart(self, exp_df: pd.DataFrame) -> plt.Figure:
        """Seaborn box plot showing category spread and statistical outliers."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=120)
        self._style_axes(fig, ax, "Spending Spread & Outliers by Category")

        if exp_df.empty or "category" not in exp_df.columns:
            ax.text(0.5, 0.5, "No category data", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        order = (
            exp_df.groupby("category")["amount"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        palette_map = {
            cat: self.cat_palette[i % len(self.cat_palette)]
            for i, cat in enumerate(order)
        }
        sns.boxplot(
            data=exp_df,
            x="category",
            y="amount",
            order=order,
            hue="category",
            palette=palette_map,
            legend=False,
            fliersize=3.5,
            linewidth=1.0,
            ax=ax,
        )
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_xlabel("")
        ax.set_ylabel("Amount (INR)", fontsize=8.5)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        fig.tight_layout()
        return fig

    def monthly_category_heatmap(self, pivot_df: pd.DataFrame) -> plt.Figure:
        """Seaborn heatmap of monthly spending across categories."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, max(3.1, 0.36 * len(pivot_df) + 1.2)), dpi=115)
        fig.patch.set_facecolor(p["bg"])
        ax.set_facecolor(p["axes_bg"])

        if pivot_df.empty:
            ax.text(0.5, 0.5, "No monthly pivot data", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        cmap = "YlGnBu" if not self.dark_mode else "crest"
        sns.heatmap(
            pivot_df,
            annot=True,
            fmt=".0f",
            cmap=cmap,
            linewidths=0.5,
            linecolor=p["bg"],
            cbar_kws={"label": "Spend (INR)"},
            annot_kws={"size": 7.5},
            ax=ax,
        )
        ax.set_title("Monthly Category Spending Heatmap (INR)", fontsize=10.5, fontweight="bold", color=p["text"], loc="left", pad=8)
        ax.tick_params(colors=p["muted"], labelsize=7.8)
        ax.set_xlabel("Category", color=p["muted"], fontsize=8.5)
        ax.set_ylabel("Month", color=p["muted"], fontsize=8.5)
        cbar = ax.collections[0].colorbar
        if cbar is not None:
            cbar.ax.tick_params(colors=p["muted"], labelsize=7.5)
            cbar.set_label("Spend (INR)", color=p["muted"], fontsize=8)
        fig.tight_layout()
        return fig

    def daywise_bar_chart(self, daywise_df: pd.DataFrame) -> plt.Figure:
        """Seaborn bar chart showing spending by day of week."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=120)
        self._style_axes(fig, ax, "Spending by Day of Week")

        if daywise_df.empty:
            ax.text(0.5, 0.5, "No day-of-week data", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        short_days = [str(d)[:3] for d in daywise_df["day_of_week"]]
        plot_df = daywise_df.copy()
        plot_df["day_short"] = short_days
        colors = [
            p["secondary"] if d in {"Saturday", "Sunday"} else p["primary"]
            for d in daywise_df["day_of_week"]
        ]
        sns.barplot(data=plot_df, x="day_short", y="amount", palette=colors, hue="day_short", legend=False, ax=ax)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_xlabel("Day of Week (Teal = Weekend)", fontsize=8.5)
        ax.set_ylabel("Total Spend (INR)", fontsize=8.5)
        fig.tight_layout()
        return fig

    def forecast_chart(
        self, monthly_df: pd.DataFrame, forecast: ForecastResult
    ) -> plt.Figure:
        """Line chart of historical monthly expenses and next-month estimate interval."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=120)
        self._style_axes(fig, ax, "Historical Spend & Next-Month Estimate")

        if monthly_df.empty or not forecast.available or forecast.point_estimate is None:
            ax.text(0.5, 0.5, "Forecast unavailable", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        n = len(monthly_df)
        x_hist = np.arange(n)
        ax.plot(
            x_hist,
            monthly_df["amount"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            color=p["primary"],
            label="Actual Monthly Spend",
        )
        x_next = n
        ax.plot(
            [n - 1, x_next],
            [float(monthly_df["amount"].iloc[-1]), forecast.point_estimate],
            linestyle="--",
            marker="D",
            markersize=6,
            linewidth=1.8,
            color=p["secondary"],
            label=f"Estimate ({forecast.selected_model})",
        )
        if forecast.lower_bound is not None and forecast.upper_bound is not None:
            ax.fill_between(
                [x_next - 0.18, x_next + 0.18],
                [forecast.lower_bound, forecast.lower_bound],
                [forecast.upper_bound, forecast.upper_bound],
                color=p["secondary"],
                alpha=0.22,
                label="Empirical 95% Interval",
            )
        labels = list(monthly_df["month"]) + [str(forecast.next_month_label)]
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_compact_inr_formatter))
        ax.set_ylabel("Spend (INR)", fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.8, labelcolor=p["text"])
        fig.tight_layout()
        return fig

    def confusion_matrix_heatmap(
        self, matrix: List[List[int]], labels: List[str]
    ) -> plt.Figure:
        """Seaborn confusion matrix heatmap on the untouched evaluation test set."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=115)
        fig.patch.set_facecolor(p["bg"])
        ax.set_facecolor(p["axes_bg"])

        cm_arr = np.asarray(matrix, dtype=int)
        cmap = "Blues" if not self.dark_mode else "YlGnBu"
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.5,
            linecolor=p["bg"],
            cbar=False,
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title("Confusion Matrix (Untouched Test Set)", fontsize=10.5, fontweight="bold", color=p["text"], loc="left", pad=8)
        ax.set_xlabel("Predicted Category", color=p["muted"], fontsize=8.5)
        ax.set_ylabel("True Category", color=p["muted"], fontsize=8.5)
        ax.tick_params(colors=p["muted"], labelsize=7.8)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout()
        return fig

    def model_comparison_chart(self, comparison_df: pd.DataFrame) -> plt.Figure:
        """Grouped horizontal bar chart comparing CV Macro-F1 and Test Macro-F1 across models."""
        p = self.palette
        fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=115)
        self._style_axes(fig, ax, "Model Comparison: Inner CV vs. Untouched Test Macro-F1")

        if comparison_df.empty:
            ax.text(0.5, 0.5, "No comparison data", ha="center", va="center", color=p["muted"], fontsize=9)
            return fig

        ordered = comparison_df.sort_values("cv_macro_f1_mean", ascending=True).reset_index(drop=True)
        y = np.arange(len(ordered))
        h = 0.35
        ax.barh(y - h / 2, ordered["cv_macro_f1_mean"], height=h, color=p["slate"], label="Inner CV Macro-F1")
        ax.barh(y + h / 2, ordered["test_macro_f1"], height=h, color=p["primary"], label="Untouched Test Macro-F1")
        ax.set_yticks(y)
        ax.set_yticklabels(ordered["model"], fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Macro F1-Score", fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.8, labelcolor=p["text"])
        ax.grid(True, axis="x", linestyle="--", linewidth=0.55, color=p["grid"])
        ax.grid(False, axis="y")
        fig.tight_layout()
        return fig
