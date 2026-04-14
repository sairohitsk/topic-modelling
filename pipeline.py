"""
Fraud Complaint Topic Modelling Pipeline (no LLM)
--------------------------------------------------
Run in two steps:

  Step 1 — Cluster:
    python pipeline.py cluster complaints.xlsx "Complaint Text"
    → writes cluster_review.xlsx for you to label

  Step 2 — Report (after you fill in cluster_review.xlsx):
    python pipeline.py report complaints.xlsx "Complaint Text" --labels cluster_review.xlsx
    → writes the final Excel report
"""

import argparse
import logging
from pathlib import Path

from ingestion import load_complaints
from embedder import embed_complaints
from clusterer import run_bertopic, export_cluster_review
from labeller import load_taxonomy_from_review
from classifier import assign_labels_multilabel
from reporter import build_excel_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def step_cluster(args):
    log.info("=== Stage 1: Ingest & preprocess ===")
    df = load_complaints(args.input, args.text_col)
    log.info(f"Loaded {len(df)} complaints")

    log.info("=== Stage 2: Embed ===")
    embeddings = embed_complaints(df["clean_text"].tolist())

    log.info("=== Stage 3: BERTopic clustering ===")
    topic_model, topic_ids, topic_info = run_bertopic(
        df["clean_text"].tolist(),
        embeddings,
        min_cluster_size=args.min_cluster_size,
    )

    review_path = Path(args.output_dir) / "cluster_review.xlsx"
    export_cluster_review(topic_model, topic_info, review_path)

    log.info("")
    log.info("=" * 60)
    log.info(f"  Cluster review file written: {review_path}")
    log.info("  Open it, fill in 'main_category' and 'sub_category'")
    log.info("  for each row, then run:")
    log.info(f"    python pipeline.py report {args.input} \"{args.text_col}\"")
    log.info(f"      --labels {review_path}")
    log.info("=" * 60)


def step_report(args):
    log.info("=== Stage 1: Ingest & preprocess ===")
    df = load_complaints(args.input, args.text_col)

    log.info("=== Stage 2: Embed ===")
    embeddings = embed_complaints(df["clean_text"].tolist())

    log.info("=== Stage 3: BERTopic clustering ===")
    topic_model, topic_ids, topic_info = run_bertopic(
        df["clean_text"].tolist(),
        embeddings,
        min_cluster_size=args.min_cluster_size,
    )

    log.info("=== Stage 4: Load your labels ===")
    taxonomy = load_taxonomy_from_review(args.labels, topic_info)

    log.info("=== Stage 5: Multi-label assignment ===")
    df = assign_labels_multilabel(
        df, embeddings, topic_model, taxonomy,
        threshold=args.similarity_threshold,
    )

    log.info("=== Stage 6: Build report ===")
    out = Path(args.output_dir)
    out.mkdir(exist_ok=True)
    report_path = out / "fraud_complaints_report.xlsx"
    build_excel_report(df, taxonomy, report_path)
    log.info(f"Report saved: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Fraud complaint topic pipeline (no LLM)")
    parser.add_argument("command", choices=["cluster", "report"],
                        help="'cluster' to discover topics, 'report' to build report after labelling")
    parser.add_argument("input", help="Path to CSV or Excel complaints file")
    parser.add_argument("text_col", help="Column name containing complaint text")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--labels", help="Path to filled-in cluster_review.xlsx (report step only)")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--similarity-threshold", type=float, default=0.35)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(exist_ok=True)

    if args.command == "cluster":
        step_cluster(args)
    elif args.command == "report":
        if not args.labels:
            parser.error("--labels is required for the 'report' command")
        step_report(args)


if __name__ == "__main__":
    main()
