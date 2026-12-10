"""FastAPI REST backend exposing existing NLP, ML, Analytics, Recommender, and Visualizer modules."""

from __future__ import annotations

import base64
import io
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent.parent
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
)
from src.data_processor import DataProcessor, DataQualityReport, DataValidationError
from src.ml_classifier import ExpenseClassifier
from src.nlp_engine import normalize_transaction_text
from src.predictor import FinancialAnalytics
from src.recommender import BudgetRecommender, RECOMMENDATION_DISCLAIMER
from src.report_generator import ReportGenerator
from src.visualizer import Visualizer


# ── Pydantic Request Schemas ────────────────────────────────────────────────────

class DatasetSelectRequest(BaseModel):
    source: str = Field(..., pattern="^(sample|benchmark)$")


class SettingsUpdateRequest(BaseModel):
    monthly_income: Optional[float] = Field(default=None, ge=0.0)
    savings_goal_pct: Optional[float] = Field(default=None, ge=0.0, le=80.0)
    use_ai: Optional[bool] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.99)
    category_budgets: Optional[Dict[str, float]] = None
    essential_categories: Optional[List[str]] = None


class CategoryOverrideRequest(BaseModel):
    row_id: int
    category: str = Field(..., min_length=1, max_length=60)


class FileQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    start_month: Optional[str] = None
    end_month: Optional[str] = None


class PredictTextRequest(BaseModel):
    description: str = Field(..., min_length=1)


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def _clean_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    out = out.replace({np.nan: None})
    return out.to_dict(orient="records")


# ── Stateful Workspace Manager ──────────────────────────────────────────────────

class WorkspaceState:
    """In-memory single-user workspace backed by src/ modules."""

    def __init__(self) -> None:
        self.config = AppConfig()
        self.processor = DataProcessor()
        self.classifier = self._load_classifier()
        self.source_key: str = "sample"
        self.source_label: str = "Sample Dataset (500 txns)"
        self.monthly_income: float = float(self.config.default_monthly_income)
        self.savings_goal_pct: float = float(self.config.default_savings_goal_pct)
        self.use_ai: bool = True
        self.confidence_threshold: float = float(self.config.confidence_threshold)
        self.category_budgets: Dict[str, float] = dict(DEFAULT_CATEGORY_BUDGETS)
        self.essential_categories: List[str] = list(ESSENTIAL_CATEGORIES)
        self.overrides_by_source: Dict[str, Dict[int, str]] = {}
        self.base_df: pd.DataFrame = pd.DataFrame()
        self.quality_report: Optional[DataQualityReport] = None
        self.load_builtin("sample")

    @staticmethod
    def _load_classifier() -> ExpenseClassifier:
        clf = ExpenseClassifier()
        if MODEL_PATH.exists():
            clf.load(MODEL_PATH, MODEL_METADATA_PATH)
        return clf

    def load_builtin(self, source: str) -> None:
        path = SAMPLE_DATA_PATH if source == "sample" else SYNTHETIC_BENCHMARK_PATH
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        raw_bytes = path.read_bytes()
        label = (
            "Sample Dataset (500 txns)"
            if source == "sample"
            else "Synthetic Benchmark (1,800 txns)"
        )
        self._ingest_bytes(raw_bytes, source, label)

    def load_uploaded(self, raw_bytes: bytes, filename: str) -> None:
        if len(raw_bytes) > self.config.max_upload_mb * 1024 * 1024:
            raise DataValidationError(f"File exceeds {self.config.max_upload_mb} MB limit.")
        self._ingest_bytes(raw_bytes, f"upload:{filename}", filename)

    def _ingest_bytes(self, raw_bytes: bytes, source_key: str, label: str) -> None:
        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        except UnicodeDecodeError:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
        except Exception as exc:
            raise DataValidationError(f"Failed to parse '{label}': {exc}") from exc

        cleaned, report = self.processor.clean_with_report(raw_df)
        cleaned["_row_id"] = range(len(cleaned))
        self.base_df = cleaned
        self.quality_report = report
        self.source_key = source_key
        self.source_label = label

    def get_active_df(
        self, start_month: Optional[str] = None, end_month: Optional[str] = None
    ) -> pd.DataFrame:
        df = self.base_df.copy()
        has_uploaded = (
            "category_source" in df.columns
            and (df["category_source"] == "uploaded").all()
        )
        if self.use_ai:
            pred = self.classifier.predict_with_confidence(
                df["description"], threshold=self.confidence_threshold
            )
            df["category"] = pred["predicted_category"].to_numpy()
            df["confidence"] = pred["confidence"].to_numpy()
            df["needs_review"] = pred["needs_review"].to_numpy()
            df["category_source"] = "ml_classifier"
        elif not has_uploaded:
            df["category"] = "Uncategorized"
            df["confidence"] = 0.0
            df["needs_review"] = True
            df["category_source"] = "unassigned"

        overrides = self.overrides_by_source.get(self.source_key, {})
        for row_id, manual_cat in overrides.items():
            mask = df["_row_id"] == row_id
            if mask.any():
                df.loc[mask, "category"] = manual_cat
                df.loc[mask, "category_source"] = "manual_override"
                df.loc[mask, "confidence"] = 1.0
                df.loc[mask, "needs_review"] = False

        if start_month:
            df = df.loc[df["year_month"] >= start_month]
        if end_month:
            df = df.loc[df["year_month"] <= end_month]
        return df.copy()

    def get_analytics(self) -> FinancialAnalytics:
        discretionary = [
            c
            for c in STANDARD_CATEGORIES
            if c not in set(self.essential_categories)
        ] or list(DISCRETIONARY_CATEGORIES)
        return FinancialAnalytics(
            essential_categories=self.essential_categories,
            discretionary_categories=discretionary,
        )


# ── FastAPI Application ─────────────────────────────────────────────────────────

app = FastAPI(
    title="AI-Powered Expense Analyzer API",
    version="2.0.0",
    description="Backend API for transaction classification, financial analytics, EDA, and explainable budgeting.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

state = WorkspaceState()


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/workspace")
def get_workspace() -> Dict[str, Any]:
    df = state.get_active_df()
    months = sorted(df["year_month"].unique().tolist()) if not df.empty else []
    categories = sorted(
        list(dict.fromkeys(STANDARD_CATEGORIES + df["category"].unique().tolist()))
    )
    return {
        "source_key": state.source_key,
        "source_label": state.source_label,
        "monthly_income": state.monthly_income,
        "savings_goal_pct": state.savings_goal_pct,
        "use_ai": state.use_ai,
        "confidence_threshold": state.confidence_threshold,
        "category_budgets": state.category_budgets,
        "essential_categories": state.essential_categories,
        "all_months": months,
        "all_categories": categories,
        "quality_report": asdict(state.quality_report) if state.quality_report else None,
        "override_count": len(state.overrides_by_source.get(state.source_key, {})),
    }


@app.post("/api/dataset/select")
def select_dataset(req: DatasetSelectRequest) -> Dict[str, Any]:
    try:
        state.load_builtin(req.source)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_workspace()


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        state.load_uploaded(raw_bytes, file.filename or "uploaded.csv")
    except DataValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_workspace()


@app.get("/api/dataset/template")
def download_template() -> Response:
    csv_text = (
        "date,description,amount\n"
        "2024-05-01,Swiggy food order,420.00\n"
        "2024-05-02,Uber cab ride,240.00\n"
        "2024-05-03,Electricity bill payment,1850.00\n"
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=expense_template.csv"},
    )


@app.put("/api/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    if req.monthly_income is not None:
        state.monthly_income = float(req.monthly_income)
    if req.savings_goal_pct is not None:
        state.savings_goal_pct = float(req.savings_goal_pct)
    if req.use_ai is not None:
        state.use_ai = bool(req.use_ai)
    if req.confidence_threshold is not None:
        state.confidence_threshold = float(req.confidence_threshold)
    if req.category_budgets is not None:
        state.category_budgets.update(
            {str(k): max(0.0, float(v)) for k, v in req.category_budgets.items()}
        )
    if req.essential_categories is not None:
        state.essential_categories = list(req.essential_categories)
    return get_workspace()


@app.get("/api/overview")
def get_overview(
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    dark: bool = False,
    show_moving_avg: bool = True,
) -> Dict[str, Any]:
    df = state.get_active_df(start_month=start_month, end_month=end_month)
    analytics = state.get_analytics()
    recommender = BudgetRecommender(analytics=analytics)
    vis = Visualizer(dark_mode=dark)

    summary = analytics.savings_analysis(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
    )
    monthly_df = analytics.monthly_trend(df)
    cat_df = analytics.category_split(df)
    variance_df = analytics.budget_variance(df, state.category_budgets)
    recs = recommender.generate(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
    )
    advisory = recommender.generate_file_advisory(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
        source_name=state.source_label,
    )
    recent_df = (
        analytics.filter_expenses(df)
        .sort_values("date", ascending=False)
        .head(8)[["_row_id", "date", "raw_description", "amount", "category", "confidence", "needs_review"]]
    )

    charts = {
        "monthly_trend": _fig_to_base64(
            vis.monthly_trend_chart(
                monthly_df,
                show_moving_avg=show_moving_avg,
                monthly_income=state.monthly_income if show_moving_avg else None,
            )
        ),
        "income_vs_expense": _fig_to_base64(
            vis.income_vs_expense_chart(monthly_df, state.monthly_income)
        ),
        "category_bar": _fig_to_base64(vis.category_bar_chart(cat_df)),
        "actual_vs_planned": _fig_to_base64(vis.actual_vs_planned_chart(variance_df)),
    }

    return {
        "summary": summary,
        "recommendations": [asdict(r) for r in recs],
        "advisory": asdict(advisory),
        "recent_transactions": _clean_json_records(recent_df),
        "charts": charts,
    }


def _filter_transactions(
    df: pd.DataFrame,
    search: str,
    categories: Optional[List[str]],
    review_filter: str,
    sort_by: str,
    asc: bool,
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if categories:
        mask &= df["category"].isin(categories)
    if search.strip():
        q = search.strip().lower()
        mask &= df["description"].str.contains(q, case=False, na=False) | df[
            "raw_description"
        ].astype(str).str.contains(q, case=False, na=False)
    if review_filter == "low_confidence":
        mask &= df["needs_review"] == True
    elif review_filter == "duplicates":
        mask &= df["is_potential_duplicate"] == True
    elif review_filter == "overrides":
        mask &= df["category_source"] == "manual_override"

    sort_col = sort_by if sort_by in {"date", "amount", "confidence", "category"} else "date"
    return df.loc[mask].sort_values(sort_col, ascending=asc).copy()


@app.get("/api/transactions")
def get_transactions(
    search: str = "",
    categories: Optional[List[str]] = Query(default=None),
    review_filter: str = "all",
    sort_by: str = "date",
    asc: bool = False,
    limit: int = 200,
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> Dict[str, Any]:
    df = state.get_active_df(start_month=start_month, end_month=end_month)
    filtered = _filter_transactions(df, search, categories, review_filter, sort_by, asc)
    cols = [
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
    return {
        "total_matching": int(len(filtered)),
        "filtered_total_amount": round(float(filtered["amount"].sum()), 2),
        "low_confidence_count": int(filtered["needs_review"].sum()),
        "manual_override_count": int((filtered["category_source"] == "manual_override").sum()),
        "rows": _clean_json_records(filtered[cols].head(limit)),
    }


@app.post("/api/transactions/override")
def override_category(req: CategoryOverrideRequest) -> Dict[str, Any]:
    overrides = state.overrides_by_source.setdefault(state.source_key, {})
    overrides[int(req.row_id)] = req.category.strip()
    return {"status": "ok", "override_count": len(overrides)}


@app.post("/api/transactions/reset-overrides")
def reset_overrides() -> Dict[str, Any]:
    state.overrides_by_source[state.source_key] = {}
    return {"status": "ok", "override_count": 0}


@app.get("/api/transactions/export")
def export_transactions(
    search: str = "",
    categories: Optional[List[str]] = Query(default=None),
    review_filter: str = "all",
    sort_by: str = "date",
    asc: bool = False,
) -> Response:
    df = state.get_active_df()
    filtered = _filter_transactions(df, search, categories, review_filter, sort_by, asc)
    csv_bytes = ReportGenerator.to_csv_bytes(filtered)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=filtered_transactions.csv"},
    )


@app.get("/api/report/download")
def download_financial_report(
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
) -> Response:
    df = state.get_active_df(start_month=start_month, end_month=end_month)
    reporter = ReportGenerator(analytics=state.get_analytics())
    md_text = reporter.generate_markdown_report(
        df=df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
        source_label=state.source_label,
    )
    return Response(
        content=md_text.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=financial_summary_report.md"},
    )


@app.get("/api/eda")
def get_eda(
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    dark: bool = False,
) -> Dict[str, Any]:
    df = state.get_active_df(start_month=start_month, end_month=end_month)
    analytics = state.get_analytics()
    vis = Visualizer(dark_mode=dark)
    eda = analytics.eda_summary(df)
    exp_df = analytics.filter_expenses(df)
    pivot_df = eda["monthly_category_pivot"]
    corr_df = eda["correlation_matrix"]
    outliers_df = analytics.detect_anomalies_iqr(df)

    pivot_records = (
        _clean_json_records(pivot_df.reset_index()) if not pivot_df.empty else []
    )
    corr_records = (
        _clean_json_records(corr_df.reset_index().rename(columns={"index": "feature"}))
        if not corr_df.empty
        else []
    )

    return {
        "total_records": eda["total_records"],
        "expense_records": eda["expense_records"],
        "duplicate_count": eda["duplicate_count"],
        "missing_counts": eda["missing_counts"],
        "descriptive_stats": eda["descriptive_stats"],
        "quality_report": asdict(state.quality_report) if state.quality_report else None,
        "category_split": _clean_json_records(analytics.category_split(df)),
        "weekly_trend": _clean_json_records(analytics.weekly_trend(df)),
        "pivot_table": pivot_records,
        "correlation_matrix": corr_records,
        "outliers": _clean_json_records(
            outliers_df[["date", "description", "category", "amount", "iqr_upper_fence", "z_score"]].head(25)
        )
        if not outliers_df.empty
        else [],
        "charts": {
            "histogram": _fig_to_base64(vis.amount_histogram_chart(exp_df)),
            "boxplot": _fig_to_base64(vis.category_boxplot_chart(exp_df)),
            "daywise": _fig_to_base64(vis.daywise_bar_chart(analytics.daywise_trend(df))),
            "heatmap": _fig_to_base64(vis.monthly_category_heatmap(pivot_df)),
        },
    }


@app.get("/api/budget")
def get_budget(
    start_month: Optional[str] = None,
    end_month: Optional[str] = None,
    dark: bool = False,
) -> Dict[str, Any]:
    df = state.get_active_df(start_month=start_month, end_month=end_month)
    analytics = state.get_analytics()
    recommender = BudgetRecommender(analytics=analytics)
    vis = Visualizer(dark_mode=dark)

    summary = analytics.savings_analysis(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
    )
    variance_df = analytics.budget_variance(df, state.category_budgets)
    recs = recommender.generate(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
    )
    advisory = recommender.generate_file_advisory(
        df,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
        source_name=state.source_label,
    )
    forecast = analytics.forecast_next_month(
        df, min_months=state.config.min_forecast_months
    )
    forecast_dict = asdict(forecast)
    forecast_chart = (
        _fig_to_base64(vis.forecast_chart(analytics.monthly_trend(df), forecast))
        if forecast.available
        else None
    )

    return {
        "summary": summary,
        "budget_variance": _clean_json_records(variance_df),
        "advisory": asdict(advisory),
        "recommendations": [asdict(r) for r in recs],
        "disclaimer": RECOMMENDATION_DISCLAIMER,
        "forecast": forecast_dict,
        "charts": {
            "actual_vs_planned": _fig_to_base64(vis.actual_vs_planned_chart(variance_df)),
            "forecast": forecast_chart,
        },
    }


@app.post("/api/budget/question")
def ask_file_question(req: FileQuestionRequest) -> Dict[str, str]:
    df = state.get_active_df(start_month=req.start_month, end_month=req.end_month)
    recommender = BudgetRecommender(analytics=state.get_analytics())
    answer = recommender.answer_file_question(
        df,
        question_key=req.question,
        income=state.monthly_income,
        savings_goal_pct=state.savings_goal_pct,
        category_budgets=state.category_budgets,
    )
    return {"question": req.question, "answer": answer}


@app.get("/api/ml")
def get_ml_insights(dark: bool = False) -> Dict[str, Any]:
    meta = state.classifier.metadata or {}
    vis = Visualizer(dark_mode=dark)
    charts: Dict[str, Optional[str]] = {
        "confusion_matrix": None,
        "model_comparison": None,
    }
    if meta:
        cm_info = meta.get("confusion_matrix")
        if cm_info:
            charts["confusion_matrix"] = _fig_to_base64(
                vis.confusion_matrix_heatmap(cm_info["matrix"], cm_info["labels"])
            )
        comp = meta.get("model_comparison")
        if comp:
            charts["model_comparison"] = _fig_to_base64(
                vis.model_comparison_chart(pd.DataFrame(comp))
            )
    return {"metadata": meta, "charts": charts}


@app.post("/api/ml/predict")
def predict_single(req: PredictTextRequest) -> Dict[str, Any]:
    norm = normalize_transaction_text(req.description)
    row = state.classifier.predict_with_confidence(
        [req.description], threshold=state.confidence_threshold
    ).iloc[0]
    return {
        "description": req.description,
        "normalized_tokens": norm,
        "predicted_category": str(row["predicted_category"]),
        "confidence": float(row["confidence"]),
        "needs_review": bool(row["needs_review"]),
    }


# Serve built React SPA if present
FRONTEND_DIST = APP_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
