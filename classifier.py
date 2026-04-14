"""
Stage 5 — Multi-label complaint assignment
Assigns each complaint to one or more (main_category, sub_category) pairs
using cosine similarity to cluster centroids.

A complaint can belong to multiple categories if it crosses themes
(e.g. a complaint about a slow fraud case AND poor contact center experience).
"""

import logging
import numpy as np
import pandas as pd
from bertopic import BERTopic

log = logging.getLogger(__name__)


def assign_labels_multilabel(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    topic_model: BERTopic,
    taxonomy: dict,
    threshold: float = 0.35,
) -> pd.DataFrame:
    """
    For each complaint embedding, compute cosine similarity against every
    cluster centroid. Assign all clusters where similarity >= threshold.

    Adds columns:
      - assigned_topics: list of topic_ids
      - assigned_main_categories: list of main category strings
      - assigned_sub_categories: list of sub category strings
      - is_multilabel: bool
      - is_outlier: bool (no cluster above threshold)
    """
    centroids = _build_centroids(embeddings, topic_model, taxonomy)

    if not centroids:
        log.warning("No centroids found — all complaints will be outliers")
        df["assigned_topics"] = [[] for _ in range(len(df))]
        df["assigned_main_categories"] = [[] for _ in range(len(df))]
        df["assigned_sub_categories"] = [[] for _ in range(len(df))]
        df["is_multilabel"] = False
        df["is_outlier"] = True
        return df

    centroid_ids = list(centroids.keys())
    centroid_matrix = np.vstack([centroids[tid] for tid in centroid_ids])  # (K, D)

    # Cosine similarity: embeddings are already L2-normalised → dot product = cosine
    sims = embeddings @ centroid_matrix.T  # (N, K)

    assigned_topics = []
    assigned_mains = []
    assigned_subs = []

    for i in range(len(df)):
        row_sims = sims[i]
        hits = [
            centroid_ids[k]
            for k, s in enumerate(row_sims)
            if s >= threshold
        ]
        if not hits:
            # Fall back to best match above half of threshold
            best_k = int(np.argmax(row_sims))
            if row_sims[best_k] >= threshold * 0.5:
                hits = [centroid_ids[best_k]]

        assigned_topics.append(hits)
        assigned_mains.append([taxonomy[tid]["main_category"] for tid in hits if tid in taxonomy])
        assigned_subs.append([taxonomy[tid]["sub_category"] for tid in hits if tid in taxonomy])

    df = df.copy()
    df["assigned_topics"] = assigned_topics
    df["assigned_main_categories"] = assigned_mains
    df["assigned_sub_categories"] = assigned_subs
    df["is_multilabel"] = df["assigned_topics"].apply(lambda x: len(x) > 1)
    df["is_outlier"] = df["assigned_topics"].apply(lambda x: len(x) == 0)

    n_multi = df["is_multilabel"].sum()
    n_out = df["is_outlier"].sum()
    log.info(
        f"Assignment done | multi-label: {n_multi} "
        f"| outliers: {n_out} | threshold: {threshold}"
    )
    return df


def _build_centroids(
    embeddings: np.ndarray,
    topic_model: BERTopic,
    taxonomy: dict,
) -> dict:
    """Compute mean embedding centroid for each known topic cluster."""
    topic_ids_per_doc = np.array(topic_model.topics_)
    centroids = {}
    for tid in taxonomy:
        mask = topic_ids_per_doc == tid
        if mask.sum() == 0:
            continue
        centroid = embeddings[mask].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        centroids[tid] = centroid
    return centroids
