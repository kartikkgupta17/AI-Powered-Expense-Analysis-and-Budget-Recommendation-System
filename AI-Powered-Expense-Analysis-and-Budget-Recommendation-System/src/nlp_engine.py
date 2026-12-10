"""Lightweight, offline-safe transaction text normalization without external runtime downloads."""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence

import pandas as pd

# Self-contained English + banking rail noise stopwords (zero external downloads)
DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        # Banking / payment rail boilerplate tokens
        "upi",
        "imps",
        "neft",
        "rtgs",
        "pos",
        "txn",
        "txnid",
        "utr",
        "ref",
        "vpa",
        "autopay",
        "ach",
        "ecs",
        "dr",
        "cr",
        "inr",
        "rs",
        "okicici",
        "okhdfcbank",
        "okaxis",
        "oksbi",
        "ybl",
        "ibl",
        "axl",
        "paytmqr",
        "card",
        "acct",
        "account",
        "debited",
        "paid",
        "payment",
    }
)

_RE_URL_EMAIL = re.compile(r"\S+@\S+|https?://\S+")
_RE_DATE = re.compile(r"\b\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?\b")
_RE_MASKED_CARD = re.compile(r"\b(?:x+|[*]+)\d{2,6}\b", re.IGNORECASE)
_RE_LONG_DIGITS = re.compile(r"\b\d{4,}\b")
_RE_SEPARATORS = re.compile(r"[/_\-*|.,:;()\[\]#]+")
_RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_RE_PURE_DIGITS = re.compile(r"\b\d+\b")
_RE_WHITESPACE = re.compile(r"\s+")


def normalize_transaction_text(text: object) -> str:
    """Normalize a single transaction narrative while preserving merchant/context tokens.

    Picklable top-level function so Scikit-learn Pipelines embed identical
    preprocessing across training and inference.
    """
    if text is None:
        return ""
    cleaned = str(text).strip().lower()
    if not cleaned or cleaned in {"nan", "none", "null"}:
        return ""

    # Strip email/UPI handle suffixes after @ while keeping prefix if informative
    cleaned = re.sub(r"@[\w.-]+", " ", cleaned)
    cleaned = _RE_DATE.sub(" ", cleaned)
    cleaned = _RE_MASKED_CARD.sub(" ", cleaned)
    cleaned = _RE_LONG_DIGITS.sub(" ", cleaned)
    cleaned = _RE_SEPARATORS.sub(" ", cleaned)
    cleaned = _RE_NON_ALNUM.sub(" ", cleaned)
    cleaned = _RE_PURE_DIGITS.sub(" ", cleaned)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()

    tokens = [
        tok
        for tok in cleaned.split()
        if len(tok) > 1 and tok not in DEFAULT_STOPWORDS
    ]
    return " ".join(tokens)


def normalize_text_batch(texts: Iterable[object]) -> List[str]:
    """Vectorized/list-level text normalization helper for Scikit-learn FunctionTransformer."""
    return [normalize_transaction_text(t) for t in texts]


class NLPEngine:
    """Object-oriented wrapper around transaction text normalization."""

    def __init__(self, extra_stopwords: Sequence[str] | None = None) -> None:
        self.stop_words = set(DEFAULT_STOPWORDS)
        if extra_stopwords:
            self.stop_words.update(w.strip().lower() for w in extra_stopwords)

    def preprocess(self, text: object) -> str:
        normalized = normalize_transaction_text(text)
        if not self.stop_words - DEFAULT_STOPWORDS:
            return normalized
        tokens = [t for t in normalized.split() if t not in self.stop_words]
        return " ".join(tokens)

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        return series.apply(self.preprocess)
