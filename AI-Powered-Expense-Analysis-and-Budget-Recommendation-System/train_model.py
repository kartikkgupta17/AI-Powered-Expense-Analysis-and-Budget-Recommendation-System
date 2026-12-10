"""Reproducible CLI training and evaluation script for the expense classifier."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd

from data.generate_synthetic_benchmark import generate_benchmark_dataset
from src.config import (
    LEGACY_MODEL_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SYNTHETIC_BENCHMARK_PATH,
)
from src.ml_classifier import ExpenseClassifier


def main() -> None:
    if not SYNTHETIC_BENCHMARK_PATH.exists():
        print(f"Generating synthetic benchmark dataset at {SYNTHETIC_BENCHMARK_PATH}...")
        generate_benchmark_dataset(
            n_rows=1800, seed=RANDOM_SEED, output_path=SYNTHETIC_BENCHMARK_PATH
        )

    df = pd.read_csv(SYNTHETIC_BENCHMARK_PATH)
    print(f"Loaded {len(df)} rows from {SYNTHETIC_BENCHMARK_PATH.name}")

    clf = ExpenseClassifier(random_state=RANDOM_SEED)
    metadata = clf.train_and_evaluate(
        df=df,
        text_col="description",
        target_col="category",
        group_col="merchant_group",
        dataset_name=SYNTHETIC_BENCHMARK_PATH.name,
        legacy_model_path=LEGACY_MODEL_PATH if LEGACY_MODEL_PATH.exists() else None,
    )

    clf.save(path=MODEL_PATH, metadata_path=MODEL_METADATA_PATH)

    print("\n=== Model Comparison (Inner StratifiedGroupKFold CV) ===")
    for row in metadata["model_comparison"]:
        print(
            f"- {row['model']:<24} | CV Macro-F1: {row['cv_macro_f1_mean']:.4f} "
            f"(±{row['cv_macro_f1_std']:.4f}) | Untouched Test Acc: {row['test_accuracy']:.4f} "
            f"| Untouched Test Macro-F1: {row['test_macro_f1']:.4f}"
        )

    tm = metadata["test_metrics"]
    print(f"\nSelected Model: {metadata['selected_model']}")
    print(
        f"Untouched Test -> Accuracy: {tm['accuracy']:.4f}, "
        f"Macro Precision: {tm['macro_precision']:.4f}, "
        f"Macro Recall: {tm['macro_recall']:.4f}, "
        f"Macro F1: {tm['macro_f1']:.4f}, "
        f"Weighted F1: {tm['weighted_f1']:.4f}"
    )

    legacy = metadata.get("legacy_model_comparison_on_same_test_set")
    if legacy and "test_accuracy" in legacy:
        print(
            f"Legacy Model (on same untouched test) -> "
            f"Accuracy: {legacy['test_accuracy']:.4f}, Macro F1: {legacy['test_macro_f1']:.4f}"
        )

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metadata to {MODEL_METADATA_PATH}")


if __name__ == "__main__":
    main()
