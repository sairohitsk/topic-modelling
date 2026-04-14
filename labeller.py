"""
Stage 4 — Load human labels from cluster_review.xlsx
Reads the filled-in review file and builds the taxonomy dict used
by the classifier and reporter.
"""

import logging
import pandas as pd

log = logging.getLogger(__name__)


def load_taxonomy_from_review(review_path: str, topic_info: pd.DataFrame) -> dict:
    """
    Read the analyst-filled cluster_review.xlsx and return a taxonomy dict:
    {
      topic_id (int): {
        "main_category": str,
        "sub_category": str,
        "keywords": [str],
        "complaint_count": int,
        "notes": str,
      },
      ...
    }
    Rows where main_category is blank are excluded (cluster skipped).
    """
    df = pd.read_excel(review_path, header=1)   # row 0 is the instruction note

    # Normalise column names (strip whitespace, lowercase)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    required = {"topic_id", "main_category", "sub_category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"cluster_review.xlsx is missing columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    taxonomy = {}
    skipped = 0
    for _, row in df.iterrows():
        tid = int(row["topic_id"])
        main = str(row.get("main_category", "")).strip()
        sub  = str(row.get("sub_category",  "")).strip()

        if not main or main.lower() in ("nan", "none", ""):
            skipped += 1
            continue

        # Sub-category falls back to main if left blank
        if not sub or sub.lower() in ("nan", "none", ""):
            sub = main

        kw_raw = str(row.get("top_keywords", ""))
        keywords = [k.strip() for k in kw_raw.split(",") if k.strip()]

        count_row = topic_info[topic_info["Topic"] == tid]
        count = int(count_row["Count"].iloc[0]) if not count_row.empty else 0

        taxonomy[tid] = {
            "main_category": main,
            "sub_category": sub,
            "keywords": keywords,
            "complaint_count": count,
            "notes": str(row.get("notes", "")).strip(),
        }

    log.info(
        f"Loaded {len(taxonomy)} labelled clusters from review file "
        f"({skipped} clusters skipped / blank)"
    )
    return taxonomy
