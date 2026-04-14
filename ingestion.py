"""
Stage 1 — Ingest & preprocess
"""

import re
import logging
import pandas as pd

log = logging.getLogger(__name__)


def load_complaints(path: str, text_column: str) -> pd.DataFrame:
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' not found. Available: {list(df.columns)}"
        )

    original_len = len(df)
    df = df.dropna(subset=[text_column])
    df = df.drop_duplicates(subset=[text_column])
    log.info(f"Dropped {original_len - len(df)} null/duplicate rows")

    df = df.reset_index(drop=True)
    df["complaint_id"] = df.index
    df["original_text"] = df[text_column].astype(str)
    df["clean_text"] = df["original_text"].apply(_clean)
    df = df[df["clean_text"].str.len() >= 10].reset_index(drop=True)
    df["complaint_id"] = df.index
    return df


def _clean(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return text.lower().strip()
