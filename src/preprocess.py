"""Text cleaning helpers for comment sentiment classification."""

from __future__ import annotations

import re

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s'!?.]")

REQUIRED_COLUMNS = ("comment",)


def clean_text(text: str | float | None) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text).lower().strip()
    value = URL_RE.sub(" ", value)
    value = NON_ALNUM_RE.sub(" ", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value


def load_comments_csv(path: str, *, require_label: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if require_label and "sentiment" not in df.columns:
        raise ValueError("Training data requires a 'sentiment' column")
    if "likes" not in df.columns:
        df["likes"] = 0
    return df


def preprocess_dataframe(df: pd.DataFrame, *, drop_empty: bool = True) -> pd.DataFrame:
    out = df.copy()
    out["comment"] = out["comment"].map(clean_text)
    out = out.drop_duplicates(subset=["comment"], keep="first")
    if drop_empty:
        out = out[out["comment"].str.len() > 0]
    if "sentiment" in out.columns:
        out["sentiment"] = out["sentiment"].astype(str).str.lower().str.strip()
    out = out.reset_index(drop=True)
    return out
