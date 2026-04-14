"""
Stage 6 & 7 — Aggregate & build Excel report
Produces a formatted multi-sheet Excel workbook:
  Sheet 1: Main Category Summary (title, complaint count, % of total, emerging flag)
  Sheet 2: Sub Category Drill-down (main cat, sub cat, count, keywords)
  Sheet 3: Complaint Detail (each complaint with all its assigned labels)
  Sheet 4: Emerging Categories (flagged novel themes)
"""

import logging
from pathlib import Path
from collections import defaultdict

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side
)
from openpyxl.utils import get_column_letter

log = logging.getLogger(__name__)

# Colour palette
COL_HEADER_BG   = "1F3864"   # dark navy
COL_HEADER_FG   = "FFFFFF"
COL_EMERGING_BG = "FFF2CC"   # amber
COL_SECTION_BG  = "D9E1F2"   # light blue
COL_ALT_ROW     = "F2F2F2"
COL_GREEN_BG    = "E2EFDA"


def build_excel_report(df: pd.DataFrame, taxonomy: dict, output_path: Path):
    wb = Workbook()

    _sheet_main_summary(wb, df, taxonomy)
    _sheet_sub_drilldown(wb, df, taxonomy)
    _sheet_complaint_detail(wb, df)
    _sheet_emerging(wb, taxonomy)

    # Remove default empty sheet
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    wb.save(output_path)
    log.info(f"Report written: {output_path}")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _header_style(cell, bg=COL_HEADER_BG, fg=COL_HEADER_FG, size=11):
    cell.font = Font(name="Arial", bold=True, color=fg, size=size)
    cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _data_style(cell, bold=False, bg=None, align="left", size=10):
    cell.font = Font(name="Arial", bold=bold, size=size)
    if bg:
        cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True)


def _thin_border():
    s = Side(style="thin", color="CCCCCC")
    return Border(left=s, right=s, top=s, bottom=s)


def _set_col_widths(ws, widths: dict):
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width


def _freeze(ws, cell="A2"):
    ws.freeze_panes = cell


# ── Sheet 1: Main Category Summary ───────────────────────────────────────────

def _sheet_main_summary(wb: Workbook, df: pd.DataFrame, taxonomy: dict):
    ws = wb.create_sheet("Main Category Summary")
    ws.sheet_view.showGridLines = False

    headers = ["Main Category", "Complaint Count", "% of Total", "Emerging?", "Sub-Categories"]
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        _header_style(cell)
    ws.row_dimensions[1].height = 22
    _freeze(ws)

    # Aggregate: count unique complaints per main category (multi-label aware)
    main_counts = defaultdict(set)
    for _, row in df.iterrows():
        cid = row["complaint_id"]
        for mc in row["assigned_main_categories"]:
            main_counts[mc].add(cid)

    # Also collect sub-categories per main
    main_subs = defaultdict(set)
    for tid, info in taxonomy.items():
        main_subs[info["main_category"]].add(info["sub_category"])

    main_emerging = {
        info["main_category"]: info["emerging"] for info in taxonomy.values()
    }

    total_complaints = len(df)
    rows = sorted(main_counts.items(), key=lambda x: -len(x[1]))

    for r, (mc, cids) in enumerate(rows, 2):
        count = len(cids)
        pct = count / total_complaints if total_complaints else 0
        is_em = main_emerging.get(mc, False)
        subs = ", ".join(sorted(main_subs.get(mc, [])))

        bg = COL_EMERGING_BG if is_em else (COL_ALT_ROW if r % 2 == 0 else None)

        vals = [mc, count, pct, "Yes" if is_em else "No", subs]
        for c, v in enumerate(vals, 1):
            cell = ws.cell(row=r, column=c, value=v)
            _data_style(cell, bg=bg, align="center" if c > 1 else "left")
            cell.border = _thin_border()
            if c == 3:
                cell.number_format = "0.0%"
            if c == 4 and is_em:
                cell.font = Font(name="Arial", bold=True, color="C55A11", size=10)

    # Total row
    total_row = len(rows) + 2
    ws.cell(row=total_row, column=1, value="TOTAL")
    ws.cell(row=total_row, column=2, value=f"=SUM(B2:B{total_row-1})")
    for c in range(1, 6):
        cell = ws.cell(row=total_row, column=c)
        _data_style(cell, bold=True, bg=COL_GREEN_BG, align="center" if c > 1 else "left")
        cell.border = _thin_border()

    _set_col_widths(ws, {"A": 40, "B": 16, "C": 12, "D": 12, "E": 55})


# ── Sheet 2: Sub-Category Drill-down ─────────────────────────────────────────

def _sheet_sub_drilldown(wb: Workbook, df: pd.DataFrame, taxonomy: dict):
    ws = wb.create_sheet("Sub-Category Drill-down")
    ws.sheet_view.showGridLines = False

    headers = ["Main Category", "Sub-Category", "Complaint Count", "% of Total",
               "Emerging?", "Top Keywords"]
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        _header_style(cell)
    ws.row_dimensions[1].height = 22
    _freeze(ws)

    # Count per (main, sub) pair
    pair_counts = defaultdict(set)
    for _, row in df.iterrows():
        cid = row["complaint_id"]
        for mc, sc in zip(row["assigned_main_categories"], row["assigned_sub_categories"]):
            pair_counts[(mc, sc)].add(cid)

    # Lookup keywords and emerging flag
    pair_kw = {}
    pair_em = {}
    for tid, info in taxonomy.items():
        key = (info["main_category"], info["sub_category"])
        pair_kw[key] = ", ".join(info.get("keywords", [])[:8])
        pair_em[key] = info.get("emerging", False)

    total_complaints = len(df)
    rows = sorted(pair_counts.items(), key=lambda x: (-len(x[1]), x[0]))

    prev_main = None
    for r, ((mc, sc), cids) in enumerate(rows, 2):
        count = len(cids)
        pct = count / total_complaints if total_complaints else 0
        is_em = pair_em.get((mc, sc), False)
        kw = pair_kw.get((mc, sc), "")

        is_new_main = mc != prev_main
        bg = COL_SECTION_BG if is_new_main else (COL_EMERGING_BG if is_em else (COL_ALT_ROW if r % 2 == 0 else None))
        prev_main = mc

        vals = [mc, sc, count, pct, "Yes" if is_em else "No", kw]
        for c, v in enumerate(vals, 1):
            cell = ws.cell(row=r, column=c, value=v)
            _data_style(cell, bold=(c == 1 and is_new_main), bg=bg,
                        align="center" if c in (3, 4, 5) else "left")
            cell.border = _thin_border()
            if c == 4:
                cell.number_format = "0.0%"

    _set_col_widths(ws, {"A": 38, "B": 40, "C": 16, "D": 12, "E": 12, "F": 55})


# ── Sheet 3: Complaint Detail ─────────────────────────────────────────────────

def _sheet_complaint_detail(wb: Workbook, df: pd.DataFrame):
    ws = wb.create_sheet("Complaint Detail")
    ws.sheet_view.showGridLines = False

    headers = ["Complaint ID", "Original Text", "Main Category/ies",
               "Sub-Category/ies", "Multi-label?", "Outlier?"]
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        _header_style(cell)
    ws.row_dimensions[1].height = 22
    _freeze(ws)

    for r, (_, row) in enumerate(df.iterrows(), 2):
        mains = " | ".join(row["assigned_main_categories"]) or "Unclassified"
        subs = " | ".join(row["assigned_sub_categories"]) or "Unclassified"
        bg = COL_ALT_ROW if r % 2 == 0 else None
        vals = [
            row["complaint_id"],
            row["original_text"],
            mains,
            subs,
            "Yes" if row["is_multilabel"] else "No",
            "Yes" if row["is_outlier"] else "No",
        ]
        for c, v in enumerate(vals, 1):
            cell = ws.cell(row=r, column=c, value=v)
            _data_style(cell, bg=bg, align="center" if c in (1, 5, 6) else "left")
            cell.border = _thin_border()

    _set_col_widths(ws, {"A": 14, "B": 70, "C": 40, "D": 45, "E": 12, "F": 10})
    ws.row_dimensions[1].height = 22


# ── Sheet 4: Emerging Categories ─────────────────────────────────────────────

def _sheet_emerging(wb: Workbook, taxonomy: dict):
    ws = wb.create_sheet("Emerging Categories")
    ws.sheet_view.showGridLines = False

    headers = ["Main Category", "Sub-Category", "Complaint Count", "Top Keywords",
               "Recommended Action"]
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        _header_style(cell, bg="C55A11")
    ws.row_dimensions[1].height = 22
    _freeze(ws)

    emerging = {tid: info for tid, info in taxonomy.items() if info.get("emerging")}

    if not emerging:
        ws.cell(row=2, column=1, value="No emerging categories detected this month.")
        _data_style(ws.cell(row=2, column=1), bold=True)
    else:
        rows = sorted(emerging.items(), key=lambda x: -x[1]["complaint_count"])
        for r, (tid, info) in enumerate(rows, 2):
            bg = COL_EMERGING_BG if r % 2 == 0 else None
            vals = [
                info["main_category"],
                info["sub_category"],
                info["complaint_count"],
                ", ".join(info.get("keywords", [])[:8]),
                "Review & consider adding to known taxonomy",
            ]
            for c, v in enumerate(vals, 1):
                cell = ws.cell(row=r, column=c, value=v)
                _data_style(cell, bg=bg, align="center" if c == 3 else "left")
                cell.border = _thin_border()

    _set_col_widths(ws, {"A": 38, "B": 40, "C": 16, "D": 55, "E": 40})
