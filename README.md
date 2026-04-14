# Fraud Complaint Topic Modelling Pipeline (no LLM)

Human-in-the-loop topic modelling for fraud complaint data.
Clusters are discovered automatically; you label them.

---

## How it works

```
Step 1 (automated)
  CSV/Excel → Clean → Embed → BERTopic → cluster_review.xlsx

  ↓ You open cluster_review.xlsx and fill in two columns ↓

Step 2 (automated)
  Your labels → Multi-label cosine assignment → Excel report
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Step 1 — Discover clusters

```bash
python pipeline.py cluster complaints.xlsx "Complaint Text"
```

This writes `output/cluster_review.xlsx`. Open it — it has one row per discovered cluster with:
- the number of complaints in it
- the top 12 keywords BERTopic found
- 3 example complaints so you can read what's actually in there

**Fill in two amber-highlighted columns for each row:**
- `main_category` — broad theme (e.g. "Fraud case handling", "Contact center experience")
- `sub_category` — specific aspect (e.g. "Investigation timeline delays", "Agent knowledge gaps")

Multiple clusters can share the same `main_category`. Leave a row blank to exclude that cluster.

---

## Step 2 — Build the report

```bash
python pipeline.py report complaints.xlsx "Complaint Text" \
    --labels output/cluster_review.xlsx
```

This writes `output/fraud_complaints_report.xlsx` with 4 sheets:

| Sheet | Contents |
|---|---|
| Main Category Summary | One row per main category — count, % of total |
| Sub-Category Drill-down | One row per (main, sub) pair with keywords |
| Complaint Detail | Every complaint with all its assigned labels |
| Emerging Categories | Any clusters you flagged as novel in the notes column |

---

## Multi-label assignment

Each complaint is compared against every cluster centroid using cosine similarity.
Any cluster above the threshold (default: 0.35) gets assigned.
So one complaint can appear under both "Fraud case handling" and "Contact center experience"
without any double-counting problems in the totals.

Tune with `--similarity-threshold`:
- Lower (e.g. 0.25) → more multi-label assignments
- Higher (e.g. 0.50) → stricter, fewer cross-category assignments

---

## Flagging emerging categories

In the `notes` column of cluster_review.xlsx, write `EMERGING` for any cluster that
represents a new theme not seen before. These surface in the Emerging Categories sheet.

---

## Monthly workflow

1. Export fresh complaints to CSV/Excel
2. `python pipeline.py cluster complaints.xlsx "Complaint Text"`
3. Open `cluster_review.xlsx`, label the new clusters (copy-paste labels from last month for familiar themes)
4. `python pipeline.py report complaints.xlsx "Complaint Text" --labels output/cluster_review.xlsx`
5. Distribute `fraud_complaints_report.xlsx`

---

## Tuning cluster granularity

`--min-cluster-size` (default: 5) controls how granular clusters are:
- Lower (e.g. 3) → more clusters, more specific
- Higher (e.g. 15) → fewer clusters, broader themes

---

## File structure

```
pipeline_v2/
├── pipeline.py      # Entry point — run this
├── ingestion.py     # Load & clean CSV/Excel
├── embedder.py      # Sentence-transformer embeddings
├── clusterer.py     # BERTopic + cluster_review.xlsx export
├── labeller.py      # Read your filled-in labels
├── classifier.py    # Cosine similarity multi-label assignment
├── reporter.py      # Excel report builder
├── requirements.txt
└── README.md
```
