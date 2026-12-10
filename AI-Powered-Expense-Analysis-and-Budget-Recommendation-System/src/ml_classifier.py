"""Reproducible Scikit-learn text classification pipeline, model comparison, and evaluation."""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.config import (
    LEGACY_MODEL_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RANDOM_SEED,
)
from src.nlp_engine import normalize_text_batch


def build_feature_pipeline() -> Pipeline:
    """Build the shared text-preprocessing and TF-IDF feature extraction steps."""
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_text_batch, validate=False)),
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word_tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                max_features=6000,
                                min_df=1,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char_tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                max_features=6000,
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )


def build_candidate_models(random_state: int = RANDOM_SEED) -> Dict[str, Tuple[Pipeline, Dict[str, Any]]]:
    """Return candidate classification pipelines and parameter grids for CV selection."""
    candidates: Dict[str, Tuple[Pipeline, Dict[str, Any]]] = {
        "Logistic Regression": (
            Pipeline(
                [
                    ("prep", build_feature_pipeline()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.5, 1.0, 2.0, 5.0]},
        ),
        "Calibrated LinearSVC": (
            Pipeline(
                [
                    ("prep", build_feature_pipeline()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(
                                class_weight="balanced", random_state=random_state
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            {"clf__estimator__C": [0.25, 0.5, 1.0, 2.0]},
        ),
        "Complement Naive Bayes": (
            Pipeline(
                [
                    ("prep", build_feature_pipeline()),
                    ("clf", ComplementNB()),
                ]
            ),
            {"clf__alpha": [0.1, 0.5, 1.0]},
        ),
        "Multinomial Naive Bayes": (
            Pipeline(
                [
                    ("prep", build_feature_pipeline()),
                    ("clf", MultinomialNB()),
                ]
            ),
            {"clf__alpha": [0.1, 0.5, 1.0]},
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("prep", build_feature_pipeline()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=150,
                            class_weight="balanced",
                            random_state=random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {"clf__max_depth": [None, 25]},
        ),
    }
    return candidates


class ExpenseClassifier:
    """Trains, benchmarks, persists, and serves the expense category classifier."""

    def __init__(self, random_state: int = RANDOM_SEED) -> None:
        self.random_state = random_state
        self.model: Pipeline = Pipeline(
            [
                ("prep", build_feature_pipeline()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        C=1.0,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.metadata: Dict[str, Any] = {}

    def train(
        self,
        X: Sequence[str] | pd.Series,
        y: Sequence[str] | pd.Series,
        groups: Optional[Sequence[str] | pd.Series] = None,
    ) -> "ExpenseClassifier":
        """Simple training method preserving backward compatibility and returning metrics."""
        X_arr = pd.Series(X).fillna("").astype(str)
        y_arr = pd.Series(y).astype(str)
        if groups is not None:
            splitter = StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=self.random_state
            )
            train_idx, test_idx = next(splitter.split(X_arr, y_arr, pd.Series(groups)))
            X_train, X_test = X_arr.iloc[train_idx], X_arr.iloc[test_idx]
            y_train, y_test = y_arr.iloc[train_idx], y_arr.iloc[test_idx]
        else:
            from sklearn.model_selection import train_test_split

            X_train, X_test, y_train, y_test = train_test_split(
                X_arr,
                y_arr,
                test_size=0.2,
                stratify=y_arr,
                random_state=self.random_state,
            )

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        print(f"Model Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%")
        return self

    def train_and_evaluate(
        self,
        df: pd.DataFrame,
        text_col: str = "description",
        target_col: str = "category",
        group_col: Optional[str] = "merchant_group",
        dataset_name: str = "synthetic_transactions_benchmark.csv",
        legacy_model_path: Optional[Union[str, Path]] = LEGACY_MODEL_PATH,
    ) -> Dict[str, Any]:
        """Run leakage-resistant group split, CV model comparison, tuning, and test evaluation."""
        X_all = df[text_col].fillna("").astype(str).reset_index(drop=True)
        y_all = df[target_col].astype(str).reset_index(drop=True)
        classes = sorted(y_all.unique().tolist())

        use_groups = (
            group_col is not None
            and group_col in df.columns
            and df[group_col].nunique() >= 6
        )

        if use_groups:
            groups_all = df[group_col].astype(str).reset_index(drop=True)
            outer_cv = StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=self.random_state
            )
            train_idx, test_idx = self._select_balanced_group_split(
                outer_cv, X_all, y_all, groups_all, expected_classes=len(classes)
            )
            groups_train = groups_all.iloc[train_idx].reset_index(drop=True)
            eval_method = (
                "StratifiedGroupKFold (5-fold outer holdout by merchant_group; "
                "3-fold StratifiedGroupKFold inner CV on training partition)"
            )
            inner_n_splits = min(
                3,
                int(
                    df.iloc[train_idx]
                    .groupby(target_col)[group_col]
                    .nunique()
                    .min()
                ),
            )
            inner_n_splits = max(2, inner_n_splits)
            inner_cv: Any = StratifiedGroupKFold(
                n_splits=inner_n_splits, shuffle=True, random_state=self.random_state
            )
        else:
            from sklearn.model_selection import train_test_split

            indices = np.arange(len(df))
            train_idx, test_idx = train_test_split(
                indices,
                test_size=0.2,
                stratify=y_all,
                random_state=self.random_state,
            )
            groups_train = None
            eval_method = "Stratified 80/20 holdout with 5-fold StratifiedKFold inner CV"
            inner_cv = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=self.random_state
            )

        X_train = X_all.iloc[train_idx].reset_index(drop=True)
        y_train = y_all.iloc[train_idx].reset_index(drop=True)
        X_test = X_all.iloc[test_idx].reset_index(drop=True)
        y_test = y_all.iloc[test_idx].reset_index(drop=True)

        candidates = build_candidate_models(random_state=self.random_state)
        comparison_rows: List[Dict[str, Any]] = []
        best_name = ""
        best_cv_f1 = -1.0
        best_estimator: Optional[Pipeline] = None

        for model_name, (pipe, param_grid) in candidates.items():
            grid = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring={
                    "f1_macro": "f1_macro",
                    "accuracy": "accuracy",
                },
                refit="f1_macro",
                cv=inner_cv,
                n_jobs=1,
            )
            fit_kwargs = {"groups": groups_train} if use_groups else {}
            grid.fit(X_train, y_train, **fit_kwargs)

            idx = grid.best_index_
            cv_f1_mean = float(grid.cv_results_["mean_test_f1_macro"][idx])
            cv_f1_std = float(grid.cv_results_["std_test_f1_macro"][idx])
            cv_acc_mean = float(grid.cv_results_["mean_test_accuracy"][idx])
            cv_acc_std = float(grid.cv_results_["std_test_accuracy"][idx])

            # Evaluate candidate on test set strictly for reporting comparison table
            # (Model selection itself depends ONLY on cv_f1_mean)
            cand_preds = grid.best_estimator_.predict(X_test)
            cand_test_acc = float(accuracy_score(y_test, cand_preds))
            cand_test_f1 = float(
                f1_score(y_test, cand_preds, average="macro", zero_division=0)
            )

            comparison_rows.append(
                {
                    "model": model_name,
                    "cv_macro_f1_mean": round(cv_f1_mean, 4),
                    "cv_macro_f1_std": round(cv_f1_std, 4),
                    "cv_accuracy_mean": round(cv_acc_mean, 4),
                    "cv_accuracy_std": round(cv_acc_std, 4),
                    "test_accuracy": round(cand_test_acc, 4),
                    "test_macro_f1": round(cand_test_f1, 4),
                    "best_params": {str(k): str(v) for k, v in grid.best_params_.items()},
                }
            )

            if cv_f1_mean > best_cv_f1:
                best_cv_f1 = cv_f1_mean
                best_name = model_name
                best_estimator = grid.best_estimator_

        assert best_estimator is not None
        self.model = best_estimator

        y_pred = self.model.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        test_macro_p = float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        test_macro_r = float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        )
        test_macro_f1 = float(
            f1_score(y_test, y_pred, average="macro", zero_division=0)
        )
        test_weighted_f1 = float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        )
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        report_dict = classification_report(
            y_test, y_pred, labels=classes, output_dict=True, zero_division=0
        )

        selected_row = next(r for r in comparison_rows if r["model"] == best_name)

        # Optional fair comparison against preserved legacy model on the SAME untouched test set
        legacy_eval: Optional[Dict[str, Any]] = None
        if legacy_model_path and Path(legacy_model_path).exists():
            try:
                legacy_pipe = joblib.load(legacy_model_path)
                legacy_inputs = pd.Series(normalize_text_batch(X_test))
                legacy_preds = legacy_pipe.predict(legacy_inputs)
                legacy_eval = {
                    "model_name": "Legacy LogisticRegression (trained on 29-template sample_data.csv)",
                    "test_accuracy": round(float(accuracy_score(y_test, legacy_preds)), 4),
                    "test_macro_f1": round(
                        float(f1_score(y_test, legacy_preds, average="macro", zero_division=0)),
                        4,
                    ),
                    "test_weighted_f1": round(
                        float(f1_score(y_test, legacy_preds, average="weighted", zero_division=0)),
                        4,
                    ),
                }
            except Exception as exc:
                legacy_eval = {"error": str(exc)}

        comparison_rows.sort(key=lambda r: r["cv_macro_f1_mean"], reverse=True)

        self.metadata = {
            "selected_model": best_name,
            "selection_criterion": "Highest inner CV Macro F1-score (zero test-set leakage)",
            "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": self.random_state,
            "package_versions": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
            },
            "dataset": {
                "name": dataset_name,
                "is_synthetic": True,
                "total_rows": int(len(df)),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "num_categories": len(classes),
                "categories": classes,
                "train_class_distribution": y_train.value_counts().to_dict(),
                "test_class_distribution": y_test.value_counts().to_dict(),
                "unique_merchant_groups": int(df[group_col].nunique())
                if use_groups
                else None,
                "train_merchant_groups": int(groups_train.nunique())
                if use_groups and groups_train is not None
                else None,
                "test_merchant_groups": int(df.iloc[test_idx][group_col].nunique())
                if use_groups
                else None,
            },
            "evaluation_methodology": eval_method,
            "cv_metrics": {
                "macro_f1_mean": selected_row["cv_macro_f1_mean"],
                "macro_f1_std": selected_row["cv_macro_f1_std"],
                "accuracy_mean": selected_row["cv_accuracy_mean"],
                "accuracy_std": selected_row["cv_accuracy_std"],
            },
            "test_metrics": {
                "accuracy": round(test_acc, 4),
                "macro_precision": round(test_macro_p, 4),
                "macro_recall": round(test_macro_r, 4),
                "macro_f1": round(test_macro_f1, 4),
                "weighted_f1": round(test_weighted_f1, 4),
            },
            "confusion_matrix": {
                "labels": classes,
                "matrix": cm.tolist(),
            },
            "classification_report": report_dict,
            "model_comparison": comparison_rows,
            "legacy_model_comparison_on_same_test_set": legacy_eval,
            "limitations": [
                "Trained and evaluated on a synthetic benchmark dataset with simulated UPI/POS/card formatting noise; does not represent real banking distributions.",
                "Grouping by merchant_group prevents brand leakage across splits, so accuracy reflects generalization to unseen merchant brands via shared contextual and character n-gram cues.",
                "Ambiguous descriptions lacking category context (e.g., generic person-to-person transfers) cannot be reliably inferred from text alone and are flagged for manual review.",
            ],
        }
        return self.metadata

    @staticmethod
    def _select_balanced_group_split(
        splitter: StratifiedGroupKFold,
        X: pd.Series,
        y: pd.Series,
        groups: pd.Series,
        expected_classes: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        for train_idx, test_idx in splitter.split(X, y, groups):
            if (
                y.iloc[train_idx].nunique() == expected_classes
                and y.iloc[test_idx].nunique() == expected_classes
            ):
                return train_idx, test_idx
        return next(splitter.split(X, y, groups))

    def predict(self, X: Sequence[str] | pd.Series) -> np.ndarray:
        """Predict expense categories for an iterable of descriptions."""
        series = pd.Series(X).fillna("").astype(str)
        return self.model.predict(series)

    def predict_with_confidence(
        self, X: Sequence[str] | pd.Series, threshold: float = 0.55
    ) -> pd.DataFrame:
        """Predict categories alongside probability confidence and review flags."""
        series = pd.Series(X).fillna("").astype(str)
        preds = self.model.predict(series)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(series)
            confidences = np.max(probs, axis=1)
        else:
            confidences = np.ones(len(series), dtype=float)

        normalized = pd.Series(normalize_text_batch(series))
        empty_text = normalized.str.strip() == ""
        oov_mask = np.zeros(len(series), dtype=bool)
        if hasattr(self.model, "named_steps") and "prep" in self.model.named_steps:
            prep = self.model.named_steps["prep"]
            if hasattr(prep, "named_steps") and "features" in prep.named_steps:
                union = prep.named_steps["features"]
                word_vec = dict(union.transformer_list).get("word_tfidf")
                if word_vec is not None:
                    word_mat = word_vec.transform(normalized)
                    oov_mask = np.asarray(word_mat.getnnz(axis=1) == 0, dtype=bool)

        confidences = np.where(empty_text, 0.0, confidences)
        confidences = np.where(oov_mask & ~empty_text, np.minimum(confidences, 0.45), confidences)
        needs_review = (confidences < threshold) | empty_text.to_numpy() | oov_mask

        return pd.DataFrame(
            {
                "predicted_category": preds,
                "confidence": np.round(confidences, 4),
                "needs_review": needs_review,
            }
        )

    def save(
        self,
        path: Union[str, Path] = MODEL_PATH,
        metadata_path: Optional[Union[str, Path]] = MODEL_METADATA_PATH,
    ) -> None:
        """Persist trained pipeline with Joblib and evaluation metadata as JSON."""
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path_obj)
        if metadata_path is not None and self.metadata:
            meta_obj = Path(metadata_path)
            meta_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(meta_obj, "w", encoding="utf-8") as fh:
                json.dump(self.metadata, fh, indent=2)

    def load(
        self,
        path: Union[str, Path] = MODEL_PATH,
        metadata_path: Optional[Union[str, Path]] = MODEL_METADATA_PATH,
    ) -> "ExpenseClassifier":
        """Load persisted pipeline and optional evaluation metadata."""
        self.model = joblib.load(path)
        if metadata_path is not None and Path(metadata_path).exists():
            with open(metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        return self
