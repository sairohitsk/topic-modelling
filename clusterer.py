"""
Stage 3 — BERTopic clustering + cluster review export
Exports cluster_review.xlsx with columns:
  topic_id | complaint_count | top_keywords | representative_complaints
  | main_category (blank) | sub_category (blank) | notes (blank)
"""

import logging
import textwrap

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

log = logging.getLogger(__name__)


def run_bertopic(
    texts: list[str],
    embeddings: np.ndarray,
    min_cluster_size: int = 5,
    n_neighbors: int = 15,
    n_components: int = 5,
    top_n_words: int = 15,
) -> tuple:
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=3,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        top_n_words=top_n_words,
        calculate_probabilities=True,
        verbose=True,
    )

    topic_ids, _ = topic_model.fit_transform(texts, embeddings=embeddings)
    topic_ids = np.array(topic_ids)
    topic_info = topic_model.get_topic_info()

    n_topics = len(topic_info[topic_info["Topic"] != -1])
    n_outliers = int((topic_ids == -1).sum())
    log.info(f"Discovered {n_topics} topics | {n_outliers} outlier complaints")
    return topic_model, topic_ids, topic_info


def get_cluster_keywords(topic_model: BERTopic, topic_id: int, top_n: int = 12) -> list[str]:
    words_scores = topic_model.get_topic(topic_id)
    if not words_scores:
        return []
    return [w for w, _ in words_scores[:top_n]]


def export_cluster_review(
    topic_model: BERTopic,
    topic_info: pd.DataFrame,
    output_path,
    n_examples: int = 3,
):
    """
    Write cluster_review.xlsx.
    Columns: topic_id, complaint_count, top_keywords,
             example_complaints, main_category, sub_category, notes
    The last three columns are left blank for the analyst to fill in.
    """
    valid = topic_info[topic_info["Topic"] != -1].copy()
    valid = valid.sort_values("Count", ascending=False).reset_index(drop=True)

    rows = []
    for _, row in valid.iterrows():
        tid = int(row["Topic"])
        count = int(row["Count"])
        keywords = get_cluster_keywords(topic_model, tid, top_n=12)
        kw_str = ", ".join(keywords)

        # Get representative docs BERTopic selected
        try:
            rep_docs = topic_model.representative_docs_.get(tid, [])[:n_examples]
        except AttributeError:
            rep_docs = []
        examples = "\n---\n".join(
            textwrap.shorten(d, width=200, placeholder="...") for d in rep_docs
        )

        rows.append({
            "topic_id": tid,
            "complaint_count": count,
            "top_keywords": kw_str,
            "example_complaints": examples,
            "main_category": "",       # ← analyst fills this
            "sub_category": "",        # ← analyst fills this
            "notes": "",               # ← optional
        })

    wb = Workbook()
    ws = wb.active
    ws.title = "Cluster Review"
    ws.sheet_view.showGridLines = False

    HEADERS = [
        "topic_id", "complaint_count", "top_keywords",
        "example_complaints", "main_category", "sub_category", "notes"
    ]
    FILL_COLS = {"main_category", "sub_category"}   # highlight for analyst

    HDR_BG = "1F3864"
    FILL_BG = "FFF2CC"   # amber — these need filling
    ALT_BG  = "F2F2F2"
    s = Side(style="thin", color="CCCCCC")
    border = Border(left=s, right=s, top=s, bottom=s)

    # Header row
    for c, h in enumerate(HEADERS, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
        cell.fill = PatternFill("solid", fgColor=HDR_BG)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 22
    ws.freeze_panes = "A2"

    # Data rows
    for r, row_data in enumerate(rows, 2):
        bg = ALT_BG if r % 2 == 0 else None
        for c, h in enumerate(HEADERS, 1):
            val = row_data[h]
            cell = ws.cell(row=r, column=c, value=val)
            cell.font = Font(name="Arial", size=10)
            cell.alignment = Alignment(
                horizontal="left", vertical="top", wrap_text=True
            )
            cell.border = border
            if h in FILL_COLS:
                cell.fill = PatternFill("solid", fgColor=FILL_BG)
            elif bg:
                cell.fill = PatternFill("solid", fgColor=bg)

        ws.row_dimensions[r].height = max(
            40, min(120, len(row_data["example_complaints"]) // 3)
        )

    # Column widths
    widths = {1: 10, 2: 16, 3: 45, 4: 60, 5: 35, 6: 35, 7: 25}
    for c, w in widths.items():
        from openpyxl.utils import get_column_letter
        ws.column_dimensions[get_column_letter(c)].width = w

    # Instruction note at top
    ws.insert_rows(1)
    note = ws.cell(
        row=1, column=1,
        value="INSTRUCTIONS: Fill in 'main_category' and 'sub_category' (amber columns) "
              "for each cluster. Multiple clusters can share the same main_category. "
              "Leave blank to exclude a cluster. Save and re-run: python pipeline.py report ..."
    )
    note.font = Font(name="Arial", italic=True, size=10, color="7F7F7F")
    note.alignment = Alignment(wrap_text=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=7)
    ws.row_dimensions[1].height = 36

    wb.save(output_path)
    log.info(f"Cluster review exported: {output_path} ({len(rows)} clusters)")
