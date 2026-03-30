#!/usr/bin/env python3
"""
O4: Evaluate multiple residual aggregation strategies for image-level anomaly scoring.

Creates heatmaps where:
- columns = aggregation strategy
- rows = class/defect pair
- cell = direction-aware ROC-AUC = max(AUC, 1 - AUC)

One heatmap is produced for each timestep strategy found in the log
(e.g. DEFAULT, EXPONENTIAL).

Usage
-----
python plot_residual_agg_heatmaps.py full_log.txt
python plot_residual_agg_heatmaps.py full_log.txt -o residual_agg_heatmaps.pdf
python plot_residual_agg_heatmaps.py full_log.txt --annotate
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


RUN_RE = re.compile(r"Running class='([^']+)', defect='([^']+)', runs=\d+")
ROC_RE = re.compile(r"ROC-AUC:\s*([0-9]*\.?[0-9]+)")
TIMESTEP_RE = re.compile(r"timestep_strategy:\s*TimestepStrategy\.([A-Z_]+)")
TOPK_RE = re.compile(r"(top[0-9.]+_mean)\s*\{")

AGG_ORDER = [
    "MSE",
    "top5_mean",
    "top2_mean",
    "top1_mean",
    "top0.5_mean",
    "top0.1_mean",
    "VAR",
    "STD",
]


def direction_aware_auc(auc: float) -> float:
    return max(auc, 1.0 - auc)


def pretty_agg_name(agg: str) -> str:
    mapping = {
        "MSE": "MSE",
        "VAR": "VAR",
        "STD": "STD",
        "top5_mean": "TOP5",
        "top2_mean": "TOP2",
        "top1_mean": "TOP1",
        "top0.5_mean": "TOP0.5",
        "top0.1_mean": "TOP0.1",
    }
    return mapping.get(agg, agg)


def parse_log(log_path):
    """
    Returns:
        results[timestep_strategy][row_label][aggregation] = direction_aware_auc

    where row_label = 'class/defect'
    """
    results = defaultdict(lambda: defaultdict(dict))

    current_class = None
    current_defect = None
    current_strategy = None

    in_anomaly_scores = False
    current_agg = None
    inside_topk_block = False

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()

            m_run = RUN_RE.search(line)
            if m_run:
                current_class = m_run.group(1)
                current_defect = m_run.group(2)
                in_anomaly_scores = False
                current_agg = None
                inside_topk_block = False
                continue

            m_ts = TIMESTEP_RE.search(line)
            if m_ts:
                current_strategy = m_ts.group(1)
                continue

            if current_class is None or current_defect is None or current_strategy is None:
                continue

            if "---Anomaly Scores---" in line:
                in_anomaly_scores = True
                current_agg = None
                inside_topk_block = False
                continue

            if not in_anomaly_scores:
                continue

            if "Experiment end" in line:
                in_anomaly_scores = False
                current_agg = None
                inside_topk_block = False
                continue

            if "---MSE---" in line:
                current_agg = "MSE"
                inside_topk_block = False
                continue
            if "---MAX---" in line:
                current_agg = None
                inside_topk_block = False
                continue
            if "---VAR---" in line:
                current_agg = "VAR"
                inside_topk_block = False
                continue
            if "---STD---" in line:
                current_agg = "STD"
                inside_topk_block = False
                continue
            if "---TOPK---" in line or "---TOP-K---" in line:
                current_agg = None
                inside_topk_block = False
                continue

            m_topk = TOPK_RE.search(line)
            if m_topk:
                current_agg = m_topk.group(1)
                inside_topk_block = True
                continue

            if line == "}" and inside_topk_block:
                current_agg = None
                inside_topk_block = False
                continue

            if current_agg is not None:
                m_roc = ROC_RE.search(line)
                if m_roc:
                    auc = float(m_roc.group(1))
                    row_label = f"{current_class}/{current_defect}"
                    results[current_strategy][row_label][current_agg] = direction_aware_auc(auc)

                    if not inside_topk_block:
                        current_agg = None

    return dict(results)


def build_matrix(strategy_rows):
    all_aggs_present = set()
    for row_vals in strategy_rows.values():
        all_aggs_present.update(row_vals.keys())

    col_aggs = [agg for agg in AGG_ORDER if agg in all_aggs_present]

    row_labels = sorted(strategy_rows.keys())
    matrix = np.full((len(row_labels), len(col_aggs)), np.nan, dtype=float)

    for i, row_label in enumerate(row_labels):
        for j, agg in enumerate(col_aggs):
            if agg in strategy_rows[row_label]:
                matrix[i, j] = strategy_rows[row_label][agg]

    return row_labels, col_aggs, matrix


def plot_heatmap(ax, matrix, row_labels, col_aggs, title, annotate=False):
    im = ax.imshow(matrix, aspect="auto", vmin=0.5, vmax=1.0)

    ax.set_title(title)
    ax.set_xticks(np.arange(len(col_aggs)))
    ax.set_xticklabels([pretty_agg_name(c) for c in col_aggs], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)

    ax.set_xlabel("Aggregation strategy")
    ax.set_ylabel("Class / defect pair")

    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)

    return im


def main():
    parser = argparse.ArgumentParser(
        description="Plot heatmaps of direction-aware ROC-AUC by aggregation strategy."
    )
    parser.add_argument("log_file", help="Path to experiment log file")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output PDF path (default: <logfile_stem>_residual_agg_heatmaps.pdf)",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Annotate each cell with numeric value",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.log_file):
        print(f"Error: file not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        stem = os.path.splitext(os.path.basename(args.log_file))[0]
        args.output = f"{stem}_residual_agg_heatmaps.pdf"

    parsed = parse_log(args.log_file)
    if not parsed:
        print("Error: no valid experiment results parsed from the log.", file=sys.stderr)
        sys.exit(2)

    with PdfPages(args.output) as pdf:
        for strategy in sorted(parsed.keys()):
            row_labels, col_aggs, matrix = build_matrix(parsed[strategy])
            if matrix.size == 0:
                continue

            fig_w = max(8, 0.95 * len(col_aggs) + 3)
            fig_h = max(5, 0.32 * len(row_labels) + 2)

            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            im = plot_heatmap(
                ax,
                matrix,
                row_labels,
                col_aggs,
                title=f"Timestep strategy: {strategy}",
                annotate=args.annotate,
            )

            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Direction-aware ROC-AUC")

            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved heatmap PDF to: {args.output}")


if __name__ == "__main__":
    main()