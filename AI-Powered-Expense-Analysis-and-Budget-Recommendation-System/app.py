"""FinSight: Expense Analysis, ML Categorization, and Explainable Budget Analytics."""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.config import (
    DEFAULT_CATEGORY_BUDGETS,
    DISCRETIONARY_CATEGORIES,
    ESSENTIAL_CATEGORIES,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    SAMPLE_DATA_PATH,
    STANDARD_CATEGORIES,
    SYNTHETIC_BENCHMARK_PATH,
    AppConfig,
    format_inr,
)
from src.data_processor import DataProcessor, DataQualityReport, DataValidationError
from src.ml_classifier import ExpenseClassifier
from src.nlp_engine import normalize_transaction_text
from src.predictor import FinancialAnalytics
from src.recommender import BudgetRecommender, RECOMMENDATION_DISCLAIMER
from src.report_generator import ReportGenerator
from src.visualizer import Visualizer


st.set_page_config(
    page_title="AI-Powered Expense Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_theme_css(dark_mode: bool) -> None:
    """Apply a spacious, high-contrast, accessible FinTech SaaS stylesheet for Light & Dark modes."""
    if dark_mode:
        bg = "#0F172A"
        sidebar_bg = "#111827"
        surface = "#1E293B"
        panel = "#172033"
        input_bg = "#1E293B"
        border = "#334155"
        text = "#F8FAFC"
        muted = "#CBD5E1"
        accent = "#2DD4BF"
        primary = "#60A5FA"
    else:
        bg = "#F8FAFC"
        sidebar_bg = "#FFFFFF"
        surface = "#FFFFFF"
        panel = "#F1F5F9"
        input_bg = "#FFFFFF"
        border = "#CBD5E1"
        text = "#0F172A"
        muted = "#475569"
        accent = "#0D9488"
        primary = "#1D4ED8"

    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {bg} !important;
            color: {text} !important;
            font-size: 1.0rem !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {bg} !important;
            border-bottom: 1px solid {border};
        }}
        [data-testid="stHeader"] * {{
            color: {text} !important;
        }}
        .block-container {{
            padding-top: 3.6rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg} !important;
            border-right: 1px solid {border};
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stCaptionContainer"] p,
        [data-testid="stToggle"] p,
        [data-testid="stRadio"] p,
        [data-testid="stCheckbox"] p {{
            color: {text} !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {muted} !important;
            font-size: 0.88rem !important;
        }}
        /* Input widgets contrast in both Light and Dark modes */
        .stTextInput input,
        .stNumberInput input,
        .stDateInput input,
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: {input_bg} !important;
            color: {text} !important;
            border-color: {border} !important;
            font-size: 0.95rem !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg {{
            color: {text} !important;
            fill: {text} !important;
        }}
        ul[role="listbox"],
        ul[role="listbox"] li,
        div[data-baseweb="popover"] > div {{
            background-color: {surface} !important;
            color: {text} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 8px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: {text} !important;
            font-size: 0.98rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stDownloadButton"] button,
        [data-testid="stButton"] button {{
            background-color: {surface} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
            font-size: 0.94rem !important;
            font-weight: 500 !important;
            padding: 0.45rem 0.9rem !important;
        }}
        [data-testid="stDownloadButton"] button:hover,
        [data-testid="stButton"] button:hover {{
            border-color: {accent} !important;
            color: {accent} !important;
        }}
        h1, h2, h3, h4 {{
            color: {text} !important;
            font-weight: 600;
            letter-spacing: -0.01em;
        }}
        h2 {{ font-size: 1.32rem !important; margin-top: 0.8rem !important; }}
        h3 {{ font-size: 1.12rem !important; }}
        div[data-testid="stMetric"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            border-radius: 8px !important;
            padding: 16px 20px !important;
            min-height: 108px;
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
            color: {muted} !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {text} !important;
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
            line-height: 1.35 !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {{
            font-size: 0.88rem !important;
        }}
        .fs-header {{
            padding: 0 0 12px 0;
            margin-bottom: 14px;
            border-bottom: 1px solid {border};
        }}
        .fs-title {{
            font-size: 1.72rem;
            font-weight: 700;
            color: {text};
            margin: 0;
            line-height: 1.25;
        }}
        .fs-subtitle {{
            font-size: 0.96rem;
            color: {muted};
            margin-top: 4px;
        }}
        .fs-advisory-box {{
            background-color: {surface};
            border: 1px solid {border};
            border-left: 4px solid {accent};
            border-radius: 8px;
            padding: 16px 20px;
            margin-top: 8px;
            margin-bottom: 16px;
        }}
        .fs-rec-card {{
            background-color: {surface};
            border: 1px solid {border};
            border-left-width: 4px;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }}
        .fs-sev-Critical {{ border-left-color: #DC2626; }}
        .fs-sev-High {{ border-left-color: #D97706; }}
        .fs-sev-Medium {{ border-left-color: {primary}; }}
        .fs-sev-Info {{ border-left-color: {accent}; }}
        .fs-rec-title {{
            font-size: 1.04rem;
            font-weight: 600;
            color: {text};
            margin-bottom: 5px;
        }}
        .fs-rec-meta {{
            font-size: 0.86rem;
            color: {muted};
            margin-bottom: 6px;
        }}
        .fs-rec-body {{
            font-size: 0.95rem;
            color: {text};
            line-height: 1.5;
        }}
        .fs-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 6px;
            border: 1px solid {border};
            color: {text};
        }}
        button[data-baseweb="tab"] {{
            color: {muted} !important;
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            padding: 0.55rem 0.9rem !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {text} !important;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {accent} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {accent} !important;
        }}
        [data-baseweb="tag"] {{
            background-color: {panel} !important;
            border: 1px solid {border} !important;
            color: {text} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_classifier() -> ExpenseClassifier:
    """Load the persisted Scikit-learn classification pipeline and evaluation metadata."""
    clf = ExpenseClassifier()
    if MODEL_PATH.exists():
        clf.load(MODEL_PATH, MODEL_METADATA_PATH)
    else:
        source = (
            SYNTHETIC_BENCHMARK_PATH
            if SYNTHETIC_BENCHMARK_PATH.exists()
            else SAMPLE_DATA_PATH
        )
        df_train = pd.read_csv(source)
        group_col = "merchant_group" if "merchant_group" in df_train.columns else None
        clf.train_and_evaluate(
            df_train,
            text_col="description",
            target_col="category",
            group_col=group_col,
            dataset_name=source.name,
        )
        clf.save(MODEL_PATH, MODEL_METADATA_PATH)
    return clf


def render_chart(fig: plt.Figure) -> None:
    """Render a Matplotlib figure in Streamlit and close it immediately."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


@st.cache_data(show_spinner=False)
def ingest_csv_bytes(
    file_bytes: bytes, file_label: str
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Validate and clean raw CSV bytes deterministically."""
    processor = DataProcessor()
    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
    except Exception as exc:
        raise DataValidationError(f"Failed to parse '{file_label}': {exc}") from exc

    cleaned, report = processor.clean_with_report(raw_df)
    cleaned["_row_id"] = range(len(cleaned))
    return cleaned, report


def init_session_state(config: AppConfig) -> None:
    if "category_overrides" not in st.session_state:
        st.session_state["category_overrides"] = {}
    if "category_budgets" not in st.session_state:
        st.session_state["category_budgets"] = dict(DEFAULT_CATEGORY_BUDGETS)
    if "essential_categories" not in st.session_state:
        st.session_state["essential_categories"] = list(ESSENTIAL_CATEGORIES)
    if "discretionary_categories" not in st.session_state:
        st.session_state["discretionary_categories"] = list(DISCRETIONARY_CATEGORIES)
    if "monthly_income" not in st.session_state:
        st.session_state["monthly_income"] = float(config.default_monthly_income)
    if "savings_goal_pct" not in st.session_state:
        st.session_state["savings_goal_pct"] = float(config.default_savings_goal_pct)


def apply_classification_and_overrides(
    df: pd.DataFrame,
    dataset_key: str,
    use_ai: bool,
    confidence_threshold: float,
) -> pd.DataFrame:
    """Apply ML categorization (when enabled) and preserve manual session overrides."""
    result = df.copy()
    has_uploaded_cat = (
        "category_source" in result.columns
        and (result["category_source"] == "uploaded").all()
    )

    if use_ai:
        clf = load_classifier()
        pred_df = clf.predict_with_confidence(
            result["description"], threshold=confidence_threshold
        )
        result["category"] = pred_df["predicted_category"].to_numpy()
        result["confidence"] = pred_df["confidence"].to_numpy()
        result["needs_review"] = pred_df["needs_review"].to_numpy()
        result["category_source"] = "ml_classifier"
    elif not has_uploaded_cat:
        result["category"] = "Uncategorized"
        result["confidence"] = 0.0
        result["needs_review"] = True
        result["category_source"] = "unassigned"

    overrides: Dict[int, str] = st.session_state["category_overrides"].get(
        dataset_key, {}
    )
    if overrides:
        for row_id, manual_cat in overrides.items():
            mask = result["_row_id"] == row_id
            if mask.any():
                result.loc[mask, "category"] = manual_cat
                result.loc[mask, "category_source"] = "manual_override"
                result.loc[mask, "confidence"] = 1.0
                result.loc[mask, "needs_review"] = False

    return result


def main() -> None:
    config = AppConfig()
    init_session_state(config)

    # Sidebar Controls
    with st.sidebar:
        st.markdown("**Workspace Controls**")
        theme_choice = st.radio(
            "Interface Theme",
            options=["Dark Slate", "Light Slate"],
            horizontal=True,
        )
        dark_mode = theme_choice == "Dark Slate"

        data_source = st.selectbox(
            "Transaction Dataset",
            options=[
                "Sample Dataset (500 txns)",
                "Synthetic Benchmark (1,800 txns)",
                "Upload CSV",
            ],
        )

        uploaded_file = None
        if data_source == "Upload CSV":
            uploaded_file = st.file_uploader(
                "Upload Transaction CSV",
                type=["csv"],
                help="Required: date, description, amount (optional: category, type, credit).",
            )

        sample_template = (
            "date,description,amount\n"
            "2024-05-01,Swiggy food order,420.00\n"
            "2024-05-02,Uber cab ride,240.00\n"
            "2024-05-03,Electricity bill payment,1850.00\n"
        )
        st.download_button(
            "Download CSV Template",
            data=sample_template.encode("utf-8"),
            file_name="expense_template.csv",
            mime="text/csv",
            width="stretch",
        )

        st.divider()
        st.markdown("**Financial Parameters**")
        monthly_income = st.number_input(
            "Monthly Income (INR)",
            min_value=0.0,
            value=float(st.session_state["monthly_income"]),
            step=1000.0,
        )
        st.session_state["monthly_income"] = float(monthly_income)

        savings_goal_pct = st.slider(
            "Target Savings Rate (%)",
            min_value=0.0,
            max_value=60.0,
            value=float(st.session_state["savings_goal_pct"]),
            step=2.5,
        )
        st.session_state["savings_goal_pct"] = float(savings_goal_pct)

        st.divider()
        st.markdown("**ML Categorization**")
        use_ai = st.checkbox("Auto-classify with ML pipeline", value=True)
        confidence_threshold = st.slider(
            "Confidence review threshold",
            min_value=0.30,
            max_value=0.90,
            value=float(config.confidence_threshold),
            step=0.05,
            disabled=not use_ai,
        )

    inject_theme_css(dark_mode)

    st.markdown(
        """
        <div class="fs-header">
            <div class="fs-title">AI-Powered Expense Analyzer</div>
            <div class="fs-subtitle">
                AI-Powered Expense Analysis and Budget Recommendation System — ML Categorization, EDA &amp; File-Aware Budgeting
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load chosen dataset
    raw_bytes: bytes | None = None
    source_label = data_source
    if data_source == "Sample Dataset (500 txns)":
        raw_bytes = SAMPLE_DATA_PATH.read_bytes()
    elif data_source == "Synthetic Benchmark (1,800 txns)":
        if SYNTHETIC_BENCHMARK_PATH.exists():
            raw_bytes = SYNTHETIC_BENCHMARK_PATH.read_bytes()
        else:
            st.error("Synthetic benchmark dataset not found. Run data/generate_synthetic_benchmark.py.")
            st.stop()
    else:
        if uploaded_file is None:
            st.info(
                "Upload a CSV file from the sidebar or switch to a built-in dataset to inspect the dashboard."
            )
            st.stop()
        if uploaded_file.size > config.max_upload_mb * 1024 * 1024:
            st.error(f"File exceeds {config.max_upload_mb} MB limit.")
            st.stop()
        raw_bytes = uploaded_file.getvalue()
        source_label = uploaded_file.name

    dataset_key = hashlib.md5(raw_bytes).hexdigest()

    try:
        base_df, quality_report = ingest_csv_bytes(raw_bytes, source_label)
    except DataValidationError as exc:
        st.error(f"Dataset Validation Error: {exc}")
        st.stop()

    df = apply_classification_and_overrides(
        base_df, dataset_key, use_ai=use_ai, confidence_threshold=confidence_threshold
    )

    analytics = FinancialAnalytics(
        essential_categories=st.session_state["essential_categories"],
        discretionary_categories=st.session_state["discretionary_categories"],
    )
    recommender = BudgetRecommender(analytics=analytics)
    reporter = ReportGenerator(analytics=analytics)
    vis = Visualizer(dark_mode=dark_mode)

    all_months = sorted(df["year_month"].unique().tolist())

    # Top Feature Toggle Bar inside native bordered container (no empty HTML div)
    with st.container(border=True):
        tg1, tg2, tg3, tg4, tg5 = st.columns(5)
        with tg1:
            show_moving_avg = st.toggle("3M Trend & Income", value=True)
        with tg2:
            show_file_advisor = st.toggle("File Control Advisor", value=True)
        with tg3:
            show_alerts_strip = st.toggle("Alerts & Outliers", value=True)
        with tg4:
            compact_kpis = st.toggle("Compact KPIs", value=False)
        with tg5:
            custom_period = st.toggle("Custom Month Range", value=False)

    if custom_period and len(all_months) > 1:
        pc1, pc2, pc3 = st.columns([1, 1, 2])
        with pc1:
            start_m = st.selectbox("From Month", options=all_months, index=0)
        with pc2:
            end_options = [m for m in all_months if m >= start_m]
            end_m = st.selectbox("To Month", options=end_options, index=len(end_options) - 1)
        selected_months = [m for m in all_months if start_m <= m <= end_m]
    else:
        selected_months = all_months

    ov_df = df.loc[df["year_month"].isin(selected_months)].copy()

    st.caption(
        f"Source: {source_label} | Period: {selected_months[0]} to {selected_months[-1]} ({len(selected_months)} mo) | "
        f"Accepted: {quality_report.accepted_rows} | Rejected: {quality_report.rejected_rows} | "
        f"Duplicates Flagged: {quality_report.duplicate_rows_flagged}"
    )

    tab_overview, tab_tx, tab_eda, tab_budget, tab_ml = st.tabs(
        [
            "Overview",
            "Transactions",
            "Exploratory Data Analysis",
            "Budget & Recommendations",
            "ML & Model Insights",
        ]
    )

    # ── TAB 1: OVERVIEW ──────────────────────────────────────────────────────────
    with tab_overview:
        budgets = st.session_state["category_budgets"]
        summary = analytics.savings_analysis(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
        )
        monthly_df = analytics.monthly_trend(ov_df)
        cat_df = analytics.category_split(ov_df)
        variance_df = analytics.budget_variance(ov_df, budgets)
        recs = recommender.generate(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
        )
        advisory = recommender.generate_file_advisory(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budgets,
            source_name=source_label,
        )

        # Spacious 4-row Overview KPI layout (3 + 3 + 2 + 2) for comfortable readability
        # Row 1: Cash Flow
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.metric("Monthly Income", format_inr(float(summary["monthly_income"])))
        r1c2.metric("Total Period Expenses", format_inr(float(summary["total_spent"])))
        r1c3.metric("Avg Monthly Expenses", format_inr(float(summary["avg_monthly"])))

        # Row 2: Balance & Efficiency
        r2c1, r2c2, r2c3 = st.columns(3)
        surplus_val = float(summary["monthly_surplus"])
        r2c1.metric(
            "Monthly Surplus / Deficit",
            format_inr(surplus_val),
            delta="Surplus" if surplus_val >= 0 else "Deficit",
            delta_color="normal" if surplus_val >= 0 else "inverse",
        )
        rate_val = summary["savings_rate_%"]
        r2c2.metric(
            "Savings Rate",
            f"{rate_val:.1f}%" if rate_val is not None else "N/A",
        )
        util_val = summary["income_utilization_%"]
        r2c3.metric(
            "Income Utilization",
            f"{util_val:.1f}%" if util_val is not None else "N/A",
        )

        if not compact_kpis:
            # Row 3: Budget & Category Driver
            r3c1, r3c2 = st.columns(2)
            r3c1.metric(
                "Remaining Monthly Budget",
                format_inr(float(summary["remaining_monthly_budget"])),
            )
            r3c2.metric(
                "Highest Spending Category",
                str(summary["top_category"]),
                delta=f"{summary['top_category_pct']:.1f}% of spend",
                delta_color="off",
            )

            # Row 4: Trend & Transaction Volume
            r4c1, r4c2 = st.columns(2)
            mom_pct = summary["mom_change_pct"]
            mom_amt = float(summary["mom_change_amount"])
            r4c1.metric(
                "MoM Spending Change",
                format_inr(mom_amt),
                delta=f"{mom_pct:+.1f}%" if mom_pct is not None else "Single month",
                delta_color="inverse" if mom_amt > 0 else "normal",
            )
            r4c2.metric("Total Transactions", f"{int(summary['total_transactions']):,}")

        if show_file_advisor:
            st.markdown(
                f"""
                <div class="fs-advisory-box">
                    <div class="fs-rec-title">File-Based Spending Advisor — {advisory.headline}</div>
                    <div class="fs-rec-body">{advisory.diagnosis}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        c_left, c_right = st.columns(2)
        with c_left:
            render_chart(
                vis.monthly_trend_chart(
                    monthly_df,
                    show_moving_avg=show_moving_avg,
                    monthly_income=monthly_income if show_moving_avg else None,
                )
            )
        with c_right:
            render_chart(vis.income_vs_expense_chart(monthly_df, monthly_income))

        c_left2, c_right2 = st.columns(2)
        with c_left2:
            render_chart(vis.category_bar_chart(cat_df))
        with c_right2:
            render_chart(vis.actual_vs_planned_chart(variance_df))

        if show_alerts_strip:
            st.subheader("Priority Alerts & Recent Activity")
            al_col, rec_col = st.columns([1, 1])
            with al_col:
                priority_alerts = [r for r in recs if r.severity in {"Critical", "High"}]
                if not priority_alerts:
                    priority_alerts = recs[:2]
                for alert in priority_alerts[:3]:
                    st.markdown(
                        f"""
                        <div class="fs-rec-card fs-sev-{alert.severity}">
                            <div class="fs-rec-title">
                                <span class="fs-badge">{alert.severity.upper()}</span> {alert.title}
                            </div>
                            <div class="fs-rec-body">{alert.explanation}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            with rec_col:
                recent = (
                    analytics.filter_expenses(ov_df)
                    .sort_values("date", ascending=False)
                    .head(7)[["date", "description", "amount", "category", "confidence"]]
                    .copy()
                )
                recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")
                st.dataframe(recent, width="stretch", hide_index=True)

    # ── TAB 2: TRANSACTIONS ──────────────────────────────────────────────────────
    with tab_tx:
        st.subheader("Transaction Explorer & Manual Review")
        f1, f2, f3, f4 = st.columns([2, 1.5, 1.5, 1.5])
        with f1:
            search_q = st.text_input(
                "Search Merchant or Description", placeholder="e.g. swiggy, electricity, uber"
            )
        with f2:
            all_cats = sorted(df["category"].unique().tolist())
            selected_cats = st.multiselect("Categories", options=all_cats, default=all_cats)
        with f3:
            min_date = df["date"].min().date()
            max_date = df["date"].max().date()
            date_range = st.date_input(
                "Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date
            )
        with f4:
            review_filter = st.selectbox(
                "Quality / Review Filter",
                options=[
                    "All Records",
                    "Low Confidence Only",
                    "Potential Duplicates",
                    "Manual Overrides",
                ],
            )

        a1, a2, a3 = st.columns([2, 1.5, 1.5])
        min_amt = float(df["amount"].min())
        max_amt = float(df["amount"].max())
        with a1:
            if max_amt > min_amt:
                amt_range = st.slider(
                    "Amount Range (INR)",
                    min_value=min_amt,
                    max_value=max_amt,
                    value=(min_amt, max_amt),
                )
            else:
                amt_range = (min_amt, max_amt)
        with a2:
            sort_by = st.selectbox("Sort By", options=["date", "amount", "confidence", "category"])
        with a3:
            sort_asc = st.checkbox("Ascending order", value=False)

        tx_mask = df["category"].isin(selected_cats) & df["amount"].between(
            amt_range[0], amt_range[1]
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            tx_mask &= (df["date"].dt.date >= date_range[0]) & (
                df["date"].dt.date <= date_range[1]
            )
        if search_q.strip():
            q_lower = search_q.strip().lower()
            tx_mask &= df["description"].str.contains(q_lower, case=False, na=False) | df[
                "raw_description"
            ].astype(str).str.contains(q_lower, case=False, na=False)
        if review_filter == "Low Confidence Only":
            tx_mask &= df["needs_review"] == True
        elif review_filter == "Potential Duplicates":
            tx_mask &= df["is_potential_duplicate"] == True
        elif review_filter == "Manual Overrides":
            tx_mask &= df["category_source"] == "manual_override"

        filtered = df.loc[tx_mask].sort_values(sort_by, ascending=sort_asc).copy()

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Matching Transactions", f"{len(filtered):,}")
        m_col2.metric("Filtered Total", format_inr(float(filtered["amount"].sum())))
        m_col3.metric("Low-Confidence Flagged", f"{int(filtered['needs_review'].sum()):,}")
        m_col4.metric(
            "Manual Overrides",
            f"{int((filtered['category_source'] == 'manual_override').sum()):,}",
        )

        st.caption(
            "Edit any row's Category below to apply a manual correction. Corrections persist across all tabs and CSV exports for this session."
        )

        editable_cols = [
            "_row_id",
            "date",
            "raw_description",
            "amount",
            "record_type",
            "category",
            "confidence",
            "needs_review",
            "category_source",
            "is_potential_duplicate",
        ]
        edit_view = filtered[editable_cols].copy()
        edit_view["date"] = edit_view["date"].dt.strftime("%Y-%m-%d")

        category_options = list(
            dict.fromkeys(STANDARD_CATEGORIES + all_cats + ["Uncategorized"])
        )

        edited = st.data_editor(
            edit_view,
            width="stretch",
            hide_index=True,
            disabled=[
                "_row_id",
                "date",
                "raw_description",
                "amount",
                "record_type",
                "confidence",
                "needs_review",
                "category_source",
                "is_potential_duplicate",
            ],
            column_config={
                "_row_id": st.column_config.NumberColumn("ID", width="small"),
                "date": st.column_config.TextColumn("Date"),
                "raw_description": st.column_config.TextColumn("Description"),
                "amount": st.column_config.NumberColumn("Amount (INR)", format="%.2f"),
                "record_type": st.column_config.TextColumn("Type"),
                "category": st.column_config.SelectboxColumn(
                    "Category (Editable)", options=category_options, required=True
                ),
                "confidence": st.column_config.ProgressColumn(
                    "ML Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "needs_review": st.column_config.CheckboxColumn("Needs Review"),
                "category_source": st.column_config.TextColumn("Source"),
                "is_potential_duplicate": st.column_config.CheckboxColumn("Duplicate Flag"),
            },
            key=f"tx_editor_{dataset_key}",
        )

        if edited is not None and not edited.empty:
            changed = False
            ds_overrides = st.session_state["category_overrides"].setdefault(
                dataset_key, {}
            )
            orig_map = edit_view.set_index("_row_id")["category"].to_dict()
            for _, row in edited.iterrows():
                rid = int(row["_row_id"])
                new_cat = str(row["category"])
                if orig_map.get(rid) != new_cat:
                    ds_overrides[rid] = new_cat
                    changed = True
            if changed:
                st.rerun()

        exp_col1, exp_col2 = st.columns([1, 3])
        with exp_col1:
            st.download_button(
                "Export Filtered CSV",
                data=reporter.to_csv_bytes(filtered),
                file_name="filtered_transactions.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp_col2:
            if st.session_state["category_overrides"].get(dataset_key):
                if st.button("Reset Manual Category Corrections"):
                    st.session_state["category_overrides"][dataset_key] = {}
                    st.rerun()

    # ── TAB 3: EXPLORATORY DATA ANALYSIS ─────────────────────────────────────────
    with tab_eda:
        st.subheader("Exploratory Data Analysis (Pandas, NumPy, Matplotlib & Seaborn)")
        eda = analytics.eda_summary(ov_df)
        exp_df = analytics.filter_expenses(ov_df)
        stats = eda["descriptive_stats"]

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Valid Records", f"{eda['total_records']:,}")
        e2.metric("Expense Records", f"{eda['expense_records']:,}")
        e3.metric("Rejected on Ingestion", f"{quality_report.rejected_rows:,}")
        e4.metric("Flagged Duplicates", f"{eda['duplicate_count']:,}")

        with st.expander("Data Quality, Missing Value & Duplicate Audit", expanded=False):
            dq1, dq2 = st.columns(2)
            with dq1:
                st.markdown("**Column Missingness Summary**")
                miss_df = pd.DataFrame(
                    [
                        {"Column": k, "Missing Count": v}
                        for k, v in eda["missing_counts"].items()
                    ]
                )
                st.dataframe(miss_df, width="stretch", hide_index=True)
            with dq2:
                st.markdown("**Ingestion Validation Summary**")
                st.json(
                    {
                        "column_mapping": quality_report.applied_column_mapping,
                        "invalid_date_rows": quality_report.invalid_date_rows,
                        "invalid_amount_rows": quality_report.invalid_amount_rows,
                        "missing_description_rows": quality_report.missing_description_rows,
                        "warnings": quality_report.warnings,
                    }
                )

        if stats:
            st.markdown("**Descriptive Statistics (Expense Amounts in INR)**")
            st.dataframe(pd.DataFrame([stats]), width="stretch", hide_index=True)
            skew_val = stats.get("skewness", 0.0)
            skew_note = (
                "right-skewed (high-value outliers pull the mean above the median)"
                if skew_val > 0.3
                else ("roughly symmetric" if abs(skew_val) <= 0.3 else "left-skewed")
            )
            st.caption(
                f"Interpretation: Mean spend ({format_inr(stats['mean'])}) vs. median ({format_inr(stats['median'])}) "
                f"with skewness {skew_val:.2f} indicates a {skew_note} distribution."
            )

        ch1, ch2 = st.columns(2)
        with ch1:
            render_chart(vis.amount_histogram_chart(exp_df))
        with ch2:
            render_chart(vis.category_boxplot_chart(exp_df))

        ch3, ch4 = st.columns(2)
        with ch3:
            render_chart(vis.daywise_bar_chart(analytics.daywise_trend(ov_df)))
        with ch4:
            pivot_df = eda["monthly_category_pivot"]
            render_chart(vis.monthly_category_heatmap(pivot_df))

        st.markdown("**Category Aggregation & Weekly Trend**")
        tb1, tb2 = st.columns(2)
        with tb1:
            st.dataframe(analytics.category_split(ov_df), width="stretch", hide_index=True)
        with tb2:
            st.dataframe(analytics.weekly_trend(ov_df), width="stretch", hide_index=True)

        if not pivot_df.empty:
            st.markdown("**Monthly Category Expenditure Pivot Table (INR)**")
            st.dataframe(pivot_df, width="stretch")

        out_col, corr_col = st.columns(2)
        with out_col:
            st.markdown("**IQR Statistical Outliers**")
            outliers_df = analytics.detect_anomalies_iqr(ov_df)
            if outliers_df.empty:
                st.info("No transactions exceeded category-level 1.5×IQR upper fences.")
            else:
                show_out = outliers_df[
                    ["date", "description", "category", "amount", "iqr_upper_fence", "z_score"]
                ].copy()
                show_out["date"] = show_out["date"].dt.strftime("%Y-%m-%d")
                st.dataframe(show_out, width="stretch", hide_index=True)

        with corr_col:
            st.markdown("**Temporal-Amount Correlation Check**")
            corr_df = eda["correlation_matrix"]
            if corr_df.empty:
                st.info("Insufficient multi-month variance for meaningful correlation analysis.")
            else:
                st.dataframe(corr_df, width="stretch")
                st.caption(
                    "Pearson correlation across numeric calendar features; near-zero coefficients confirm spend magnitude depends on merchant/category rather than calendar index."
                )

    # ── TAB 4: BUDGET & RECOMMENDATIONS ──────────────────────────────────────────
    with tab_budget:
        st.subheader("Budget Planning, File-Aware Control Advisor & Recommendations")

        b_left, b_right = st.columns([1.15, 1.85])
        with b_left:
            st.markdown("**Configure Category Budgets & Preferences**")
            active_cats = list(
                dict.fromkeys(
                    STANDARD_CATEGORIES
                    + [c for c in ov_df["category"].unique() if c != "Uncategorized"]
                )
            )
            ess_sel = st.multiselect(
                "Essential Categories",
                options=active_cats,
                default=[
                    c
                    for c in st.session_state["essential_categories"]
                    if c in active_cats
                ],
            )
            st.session_state["essential_categories"] = ess_sel
            st.session_state["discretionary_categories"] = [
                c for c in active_cats if c not in ess_sel
            ]

            budget_inputs: Dict[str, float] = {}
            for cat in active_cats:
                default_val = float(
                    st.session_state["category_budgets"].get(cat, 5000.0)
                )
                budget_inputs[cat] = float(
                    st.number_input(
                        f"{cat} Monthly Limit (INR)",
                        min_value=0.0,
                        value=default_val,
                        step=500.0,
                        key=f"budget_input_{cat}",
                    )
                )
            st.session_state["category_budgets"] = budget_inputs

        analytics_budget = FinancialAnalytics(
            essential_categories=st.session_state["essential_categories"],
            discretionary_categories=st.session_state["discretionary_categories"],
        )
        recommender_budget = BudgetRecommender(analytics=analytics_budget)
        summary_b = analytics_budget.savings_analysis(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budget_inputs,
        )
        variance_b = analytics_budget.budget_variance(ov_df, budget_inputs)
        recs_b = recommender_budget.generate(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budget_inputs,
        )
        advisory_b = recommender_budget.generate_file_advisory(
            ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budget_inputs,
            source_name=source_label,
        )

        with b_right:
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("Planned Budget / Mo", format_inr(sum(budget_inputs.values())))
            bm2.metric("Actual Spend / Mo", format_inr(float(summary_b["avg_monthly"])))
            bm3.metric("Surplus / Deficit", format_inr(float(summary_b["monthly_surplus"])))
            bm4.metric("Savings Target / Mo", format_inr(float(summary_b["savings_goal_amount"])))

            if monthly_income > 0 and float(summary_b["savings_goal_amount"]) > 0:
                actual_surplus = max(0.0, float(summary_b["monthly_surplus"]))
                progress = min(
                    1.0, actual_surplus / float(summary_b["savings_goal_amount"])
                )
                st.progress(
                    progress,
                    text=f"Savings Goal Progress: {progress * 100:.1f}% of {format_inr(float(summary_b['savings_goal_amount']))}/month target",
                )

            render_chart(vis.actual_vs_planned_chart(variance_b))
            st.dataframe(variance_b, width="stretch", hide_index=True)

        st.divider()
        st.subheader("File-Aware Spending Control Plan & Interactive Simulator")
        st.markdown(
            f"""
            <div class="fs-advisory-box">
                <div class="fs-rec-title">{advisory_b.headline}</div>
                <div class="fs-rec-body">{advisory_b.diagnosis}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if advisory_b.control_targets:
            target_rows = [
                {
                    "Category": ct.category,
                    "Type": ct.spending_type,
                    "Actual / Mo": format_inr(ct.actual_monthly),
                    "Share": f"{ct.share_pct:.1f}%",
                    "Suggested Cut": f"{ct.suggested_cut_pct:.1f}%",
                    "Target Cap / Mo": format_inr(ct.suggested_monthly_cap),
                    "Monthly Savings": format_inr(ct.monthly_savings),
                    "Top Merchants in File": ct.top_merchants,
                    "Why Control This": ct.rationale,
                }
                for ct in advisory_b.control_targets
            ]
            st.dataframe(pd.DataFrame(target_rows), width="stretch", hide_index=True)

            sim1, sim2 = st.columns([1.3, 1.7])
            with sim1:
                st.markdown("**What-If Spending Control Simulator**")
                disc_trim = st.slider(
                    "Reduce Discretionary Categories (%)",
                    min_value=0,
                    max_value=50,
                    value=20,
                    step=5,
                )
                ess_trim = st.slider(
                    "Optimize Essential Categories (%)",
                    min_value=0,
                    max_value=30,
                    value=10,
                    step=5,
                )
                months_cnt = max(1, int(summary_b["total_months"]))
                disc_mo = float(summary_b["discretionary_total"]) / months_cnt
                ess_mo = float(summary_b["essential_total"]) / months_cnt
                other_mo = max(0.0, float(summary_b["avg_monthly"]) - disc_mo - ess_mo)
                sim_spend = (
                    disc_mo * (1 - disc_trim / 100.0)
                    + ess_mo * (1 - ess_trim / 100.0)
                    + other_mo
                )
                sim_surplus = monthly_income - sim_spend
                sim_saved = float(summary_b["avg_monthly"]) - sim_spend

                sc_a, sc_b = st.columns(2)
                sc_a.metric("Simulated Monthly Spend", format_inr(sim_spend), delta=f"-{format_inr(sim_saved)}/mo", delta_color="normal")
                sc_b.metric("Simulated Surplus / Deficit", format_inr(sim_surplus))

            with sim2:
                st.markdown("**Ask Your Transaction File (Instant Local Insights)**")
                q_choice = st.selectbox(
                    "Choose an analytical question",
                    options=[
                        "Where is most of my money going?",
                        "Which merchants cost me the most?",
                        "How much do I need to cut to hit my savings goal?",
                        "Which recurring or unusual expenses should I inspect?",
                    ],
                )
                answer_txt = recommender_budget.answer_file_question(
                    ov_df,
                    question_key=q_choice,
                    income=monthly_income,
                    savings_goal_pct=savings_goal_pct,
                    category_budgets=budget_inputs,
                )
                st.info(answer_txt)

        st.divider()
        st.subheader("Prioritized Rule-Based Recommendations")
        st.caption(RECOMMENDATION_DISCLAIMER)
        report_md = reporter.generate_markdown_report(
            df=ov_df,
            income=monthly_income,
            savings_goal_pct=savings_goal_pct,
            category_budgets=budget_inputs,
            source_label=source_label,
        )
        st.download_button(
            "Download Financial Summary Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="financial_summary_report.md",
            mime="text/markdown",
        )

        for rec in recs_b:
            figures_str = " | ".join(
                f"{k}: {v}" for k, v in rec.supporting_figures.items()
            )
            impact_html = (
                f"<div class='fs-rec-meta'><strong>Estimated Impact:</strong> {rec.estimated_impact}</div>"
                if rec.estimated_impact
                else ""
            )
            st.markdown(
                f"""
                <div class="fs-rec-card fs-sev-{rec.severity}">
                    <div class="fs-rec-title">
                        <span class="fs-badge">{rec.severity.upper()}</span>
                        <span class="fs-badge">{rec.scope}</span>
                        {rec.title}
                    </div>
                    <div class="fs-rec-meta">{figures_str}</div>
                    <div class="fs-rec-body">
                        <p style="margin:3px 0;">{rec.explanation}</p>
                        <p style="margin:3px 0;"><strong>Recommended Action:</strong> {rec.suggested_action}</p>
                    </div>
                    {impact_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.subheader("Statistical Expense Forecasting (Time-Aware Rolling-Origin Estimate)")
        forecast = analytics_budget.forecast_next_month(ov_df, min_months=config.min_forecast_months)
        if not forecast.available:
            st.warning(forecast.reason)
        else:
            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric(f"Estimated Spend ({forecast.next_month_label})", format_inr(float(forecast.point_estimate)))
            fc2.metric("Selected Estimator", str(forecast.selected_model))
            fc3.metric("Rolling CV MAE", format_inr(float(forecast.mae)))
            fc4.metric("Rolling CV RMSE", format_inr(float(forecast.rmse)))

            f_col1, f_col2 = st.columns([1.4, 1])
            with f_col1:
                render_chart(vis.forecast_chart(analytics_budget.monthly_trend(ov_df), forecast))
            with f_col2:
                comp_fc = pd.DataFrame(
                    [
                        {
                            "Estimator": m.model_name,
                            "Rolling MAE": m.mae,
                            "Rolling RMSE": m.rmse,
                            "Next-Month Est.": m.next_month_estimate,
                        }
                        for m in forecast.model_comparisons
                    ]
                )
                st.dataframe(comp_fc, width="stretch", hide_index=True)
                for lim in forecast.limitations:
                    st.caption(f"Limitation: {lim}")

    # ── TAB 5: ML & MODEL INSIGHTS ───────────────────────────────────────────────
    with tab_ml:
        st.subheader("Machine Learning Model Transparency & Evaluation")
        clf = load_classifier()
        meta = clf.metadata

        if not meta:
            st.warning("No model evaluation metadata found. Run train_model.py to generate metrics.")
        else:
            tm = meta["test_metrics"]
            cv = meta["cv_metrics"]
            ds = meta["dataset"]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Selected Model", str(meta["selected_model"]))
            m2.metric("Test Accuracy", f"{tm['accuracy'] * 100:.2f}%")
            m3.metric("Test Macro-F1", f"{tm['macro_f1'] * 100:.2f}%")
            m4.metric(
                "Inner CV Macro-F1",
                f"{cv['macro_f1_mean'] * 100:.2f}% ± {cv['macro_f1_std'] * 100:.2f}%",
            )
            m5.metric("Train / Test Rows", f"{ds['train_rows']} / {ds['test_rows']}")

            st.caption(
                f"Evaluation Methodology: {meta['evaluation_methodology']} | "
                f"Categories: {ds['num_categories']} | Dataset: {ds['name']} | "
                f"Macro Precision: {tm['macro_precision']:.4f} | Macro Recall: {tm['macro_recall']:.4f} | "
                f"Weighted F1: {tm['weighted_f1']:.4f}"
            )

            ml_c1, ml_c2 = st.columns(2)
            with ml_c1:
                cm_info = meta["confusion_matrix"]
                render_chart(
                    vis.confusion_matrix_heatmap(cm_info["matrix"], cm_info["labels"])
                )
            with ml_c2:
                comp_df = pd.DataFrame(meta["model_comparison"])
                render_chart(vis.model_comparison_chart(comp_df))

            st.markdown("**Candidate Model Comparison (Selected Strictly by Inner CV Macro-F1)**")
            st.dataframe(comp_df, width="stretch", hide_index=True)

            legacy_comp = meta.get("legacy_model_comparison_on_same_test_set")
            if legacy_comp and "test_accuracy" in legacy_comp:
                st.caption(
                    f"Legacy Baseline ({legacy_comp['model_name']}) on the exact same untouched test set: "
                    f"Accuracy = {legacy_comp['test_accuracy'] * 100:.2f}%, Macro-F1 = {legacy_comp['test_macro_f1'] * 100:.2f}%."
                )

            st.markdown("**Per-Category Classification Report (Untouched Test Set)**")
            rep_dict = meta["classification_report"]
            cat_rep_rows = []
            for label in ds["categories"]:
                if label in rep_dict:
                    row_r = rep_dict[label]
                    cat_rep_rows.append(
                        {
                            "Category": label,
                            "Precision": round(row_r["precision"], 4),
                            "Recall": round(row_r["recall"], 4),
                            "F1-Score": round(row_r["f1-score"], 4),
                            "Support": int(row_r["support"]),
                        }
                    )
            st.dataframe(pd.DataFrame(cat_rep_rows), width="stretch", hide_index=True)

            st.markdown("**Dataset Limitations & Honest Scope**")
            for lim in meta.get("limitations", []):
                st.write(f"- {lim}")

        st.divider()
        st.markdown("**Interactive Classification & Confidence Sandbox**")
        sample_desc = st.text_input(
            "Test a raw transaction description",
            value="UPI/412398712345/SWIGGY INSTAMART GROCERIES@okicici",
        )
        if sample_desc.strip():
            norm_text = normalize_transaction_text(sample_desc)
            pred_res = clf.predict_with_confidence(
                [sample_desc], threshold=confidence_threshold
            ).iloc[0]
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Predicted Category", str(pred_res["predicted_category"]))
            sc2.metric("Prediction Confidence", f"{float(pred_res['confidence']) * 100:.1f}%")
            sc3.metric(
                "Review Status",
                "Flagged for Manual Review" if bool(pred_res["needs_review"]) else "Auto-Accepted",
            )
            st.caption(f"Normalized tokens passed to TF-IDF pipeline: `{norm_text}`")


if __name__ == "__main__":
    main()
