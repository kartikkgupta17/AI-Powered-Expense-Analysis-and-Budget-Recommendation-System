"""Robust CSV ingestion, schema validation, normalization, and data quality reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import STANDARD_CATEGORIES


class DataValidationError(ValueError):
    """Raised when an uploaded or loaded transaction dataset fails validation."""


@dataclass
class DataQualityReport:
    """Summary of validation, cleaning, and flagging metrics for an ingested dataset."""

    total_rows: int
    accepted_rows: int
    rejected_rows: int
    invalid_date_rows: int = 0
    invalid_amount_rows: int = 0
    missing_description_rows: int = 0
    duplicate_rows_flagged: int = 0
    expense_rows: int = 0
    income_rows: int = 0
    refund_rows: int = 0
    applied_column_mapping: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class DataProcessor:
    """Validates, normalizes, and enriches transaction datasets using Pandas and NumPy."""

    COLUMN_ALIASES: Dict[str, List[str]] = {
        "date": [
            "date",
            "transaction_date",
            "txn_date",
            "posted_date",
            "value_date",
            "timestamp",
        ],
        "description": [
            "description",
            "narration",
            "merchant",
            "particulars",
            "details",
            "memo",
            "title",
            "remarks",
        ],
        "amount": [
            "amount",
            "debit",
            "withdrawal",
            "spend",
            "value",
            "txn_amount",
            "cost",
        ],
        "credit": ["credit", "deposit", "income_amount"],
        "type": ["type", "transaction_type", "txn_type", "dr_cr"],
        "category": ["category", "cat", "label", "tag"],
    }

    CATEGORY_SYNONYMS: Dict[str, str] = {
        "food": "Food",
        "food & dining": "Food",
        "dining": "Food",
        "groceries": "Food",
        "travel": "Travel",
        "transport": "Travel",
        "transportation": "Travel",
        "commute": "Travel",
        "shopping": "Shopping",
        "retail": "Shopping",
        "entertainment": "Entertainment",
        "leisure": "Entertainment",
        "utilities": "Utilities",
        "bills": "Utilities",
        "bills & utilities": "Utilities",
        "health": "Health",
        "healthcare": "Health",
        "medical": "Health",
        "fitness": "Health",
    }

    INCOME_KEYWORDS = {"income", "credit", "cr", "salary", "deposit"}
    REFUND_KEYWORDS = {"refund", "reversal", "cashback", "reimbursement"}

    def load(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """Load a CSV file and return a cleaned DataFrame."""
        df, _ = self.load_with_report(filepath)
        return df

    def load_with_report(
        self, filepath: Union[str, Path]
    ) -> Tuple[pd.DataFrame, DataQualityReport]:
        """Load a CSV file and return both the cleaned DataFrame and DataQualityReport."""
        try:
            raw_df = pd.read_csv(filepath)
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError("The uploaded CSV file is empty.") from exc
        except UnicodeDecodeError:
            raw_df = pd.read_csv(filepath, encoding="latin-1")
        except Exception as exc:
            raise DataValidationError(f"Unable to read CSV file: {exc}") from exc
        return self.clean_with_report(raw_df)

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate an in-memory DataFrame."""
        cleaned, _ = self.clean_with_report(df)
        return cleaned

    def clean_with_report(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, DataQualityReport]:
        """Validate schema, coerce types, separate income/refunds, and build quality metrics."""
        if df is None or df.empty:
            raise DataValidationError("The transaction dataset contains no rows.")

        working = df.copy()
        total_rows = len(working)
        working.columns = [str(c).strip().lower() for c in working.columns]

        mapping = self._resolve_column_mapping(working.columns.tolist())
        missing_required = [
            col for col in ("date", "description") if col not in mapping
        ]
        if "amount" not in mapping and "credit" not in mapping:
            missing_required.append("amount")
        if missing_required:
            raise DataValidationError(
                "Missing required column(s): "
                + ", ".join(missing_required)
                + ". Expected columns such as date, description, and amount."
            )

        rename_map = {src: canon for canon, src in mapping.items() if src != canon}
        if rename_map:
            working = working.rename(columns=rename_map)

        # Preserve raw description and numeric inputs before normalization
        working["raw_description"] = working["description"].astype("string")
        desc_clean = working["raw_description"].fillna("").str.strip()
        missing_desc_mask = (desc_clean == "") | (
            desc_clean.str.lower().isin({"nan", "none", "null"})
        )

        # Parse dates robustly
        parsed_dates = pd.to_datetime(working["date"], errors="coerce")
        invalid_date_mask = parsed_dates.isna()

        # Parse amounts and optional credit column
        debit_vals = (
            self._parse_numeric(working["amount"])
            if "amount" in working.columns
            else pd.Series(np.nan, index=working.index, dtype="float64")
        )
        credit_vals = (
            self._parse_numeric(working["credit"])
            if "credit" in working.columns
            else pd.Series(np.nan, index=working.index, dtype="float64")
        )

        working["date"] = parsed_dates
        working["description"] = desc_clean.str.lower()
        working, invalid_amt_mask, warnings = self._classify_amounts_and_types(
            working, debit_vals, credit_vals
        )

        reject_mask = invalid_date_mask | invalid_amt_mask | missing_desc_mask
        rejected_rows = int(reject_mask.sum())

        valid = working.loc[~reject_mask].copy()
        if valid.empty:
            raise DataValidationError(
                "No valid transactions remained after validating dates, descriptions, and amounts."
            )

        # Flag potential duplicates without deleting legitimate repeat purchases
        dup_mask = valid.duplicated(
            subset=["date", "description", "raw_amount", "record_type"], keep=False
        )
        valid["is_potential_duplicate"] = dup_mask

        # Year-aware temporal fields
        valid["year_month"] = valid["date"].dt.to_period("M").astype(str)
        valid["month"] = valid["year_month"]
        iso_cal = valid["date"].dt.isocalendar()
        valid["year_week"] = (
            iso_cal["year"].astype(str)
            + "-W"
            + iso_cal["week"].astype(str).str.zfill(2)
        )
        valid["week"] = iso_cal["week"].astype(int)
        valid["day_of_week"] = valid["date"].dt.day_name()
        valid["day_of_week_num"] = valid["date"].dt.day_of_week
        valid["is_weekend"] = valid["day_of_week_num"] >= 5

        # Normalize categories if provided
        if "category" in valid.columns:
            valid["category"] = valid["category"].apply(self.normalize_category)
            valid["category_source"] = "uploaded"
        else:
            valid["category"] = "Uncategorized"
            valid["category_source"] = "unassigned"

        valid["confidence"] = np.where(
            valid["category_source"] == "uploaded", 1.0, np.nan
        )
        valid["needs_review"] = False

        valid = valid.sort_values("date", ascending=True).reset_index(drop=True)

        if rejected_rows > 0:
            warnings.append(
                f"Rejected {rejected_rows} row(s) with invalid dates, missing descriptions, or invalid amounts."
            )
        dup_count = int(valid["is_potential_duplicate"].sum())
        if dup_count > 0:
            warnings.append(
                f"Flagged {dup_count} potential duplicate transaction row(s) for review (preserved in dataset)."
            )

        report = DataQualityReport(
            total_rows=total_rows,
            accepted_rows=len(valid),
            rejected_rows=rejected_rows,
            invalid_date_rows=int(invalid_date_mask.sum()),
            invalid_amount_rows=int(invalid_amt_mask.sum()),
            missing_description_rows=int(missing_desc_mask.sum()),
            duplicate_rows_flagged=dup_count,
            expense_rows=int((valid["record_type"] == "expense").sum()),
            income_rows=int((valid["record_type"] == "income").sum()),
            refund_rows=int((valid["record_type"] == "refund").sum()),
            applied_column_mapping=mapping,
            warnings=warnings,
        )
        return valid, report

    def _resolve_column_mapping(self, columns: List[str]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        used = set()
        for canonical, aliases in self.COLUMN_ALIASES.items():
            for alias in aliases:
                if alias in columns and alias not in used:
                    mapping[canonical] = alias
                    used.add(alias)
                    break
        return mapping

    @staticmethod
    def _parse_numeric(series: pd.Series) -> pd.Series:
        cleaned = (
            series.astype("string")
            .str.replace(r"[₹$,\s]", "", regex=True)
            .str.replace(r"^\((.+)\)$", r"-\1", regex=True)
        )
        return pd.to_numeric(cleaned, errors="coerce")

    def _classify_amounts_and_types(
        self,
        df: pd.DataFrame,
        debit_vals: pd.Series,
        credit_vals: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        warnings: List[str] = []
        has_type = "type" in df.columns
        has_credit = "credit" in df.columns

        if has_credit and "amount" in df.columns:
            # Separate debit & credit columns
            debit_pos = debit_vals.fillna(0.0).abs()
            credit_pos = credit_vals.fillna(0.0).abs()
            both_missing = debit_vals.isna() & credit_vals.isna()
            is_income = (credit_pos > 0) & (debit_pos == 0)
            raw_amount = np.where(is_income, credit_pos, debit_pos)
            record_type = np.where(is_income, "income", "expense")
            invalid_amt_mask = both_missing | (pd.Series(raw_amount, index=df.index) == 0)
        elif has_credit:
            raw_amount = credit_vals.abs()
            record_type = np.full(len(df), "income", dtype=object)
            invalid_amt_mask = credit_vals.isna() | (raw_amount == 0)
        else:
            raw_amount = debit_vals.copy()
            invalid_amt_mask = raw_amount.isna() | (raw_amount == 0)

            if has_type:
                type_norm = df["type"].astype(str).str.strip().str.lower()
                record_type = np.where(
                    type_norm.isin(self.INCOME_KEYWORDS),
                    "income",
                    np.where(type_norm.isin(self.REFUND_KEYWORDS), "refund", "expense"),
                )
                raw_amount = raw_amount.abs()
            else:
                non_null = raw_amount.dropna()
                neg_ratio = float((non_null < 0).mean()) if len(non_null) > 0 else 0.0
                if neg_ratio > 0.8:
                    # Bank export where debits are negative and credits are positive
                    record_type = np.where(raw_amount < 0, "expense", "income")
                    raw_amount = raw_amount.abs()
                    warnings.append(
                        "Detected negative-debit bank export convention: negative amounts treated as expenses and positive amounts as income."
                    )
                else:
                    # Standard expense CSV: positive = expense, negative = refund/reversal
                    record_type = np.where(raw_amount < 0, "refund", "expense")
                    if int((raw_amount < 0).sum()) > 0:
                        warnings.append(
                            "Negative amounts detected and classified as refunds/reversals rather than expenses."
                        )
                    raw_amount = raw_amount.abs()

        df["raw_amount"] = debit_vals if "amount" in df.columns else credit_vals
        df["amount"] = pd.Series(raw_amount, index=df.index, dtype="float64").round(2)
        df["record_type"] = record_type
        return df, invalid_amt_mask, warnings

    @classmethod
    def normalize_category(cls, value: object) -> str:
        """Normalize category labels while preserving valid custom categories."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "Uncategorized"
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return "Uncategorized"
        lowered = text.lower()
        if lowered in cls.CATEGORY_SYNONYMS:
            return cls.CATEGORY_SYNONYMS[lowered]
        for std in STANDARD_CATEGORIES:
            if std.lower() == lowered:
                return std
        return text.title()
