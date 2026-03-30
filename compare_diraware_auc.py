#!/usr/bin/env python3
"""
Compare baseline vs exponential logs using direction-aware ROC-AUC.

Direction-aware AUC:
    dir_auc = max(AUC, 1 - AUC)

Delta plotted:
    delta = dir_auc(exp) - dir_auc(base)

Features
--------
1) MSE-only mode:
   - X axis: class
   - Y axis: direction-aware AUC gain/loss
   - Each dot: one (class, defect) pair
   - Horizontal line at 0

2) All-aggregation mode:
   - Main figure saved as a multi-page PDF
   - Also optionally saves separate appendix figures, one per aggregation

Supported aggregations parsed from the logs:
   - MSE
   - VAR
   - STD
   - top5_mean
   - top2_mean
   - top1_mean
   - top0.5_mean
   - top0.1_mean

Usage
-----
MSE only:
    python compare_diraware_auc.py baseline.txt exp.txt --mode mse

All aggregations:
    python compare_diraware_auc.py baseline.txt exp.txt --mode all

Custom outputs:
    python compare_diraware_auc.py baseline.txt exp.txt --mode mse -o mse_delta.pdf
    python compare_diraware_auc.py baseline.txt exp.txt --mode all --appendix-dir appendix_figs
"""

import argparse
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


RUN_RE = re.compile(r"Running class='([^']+)', defect='([^']+)', runs=\d+")
ROC_RE = re.compile(r"ROC-AUC:\s*([0-9]*\.?[0-9]+)")

AGG_CANONICAL_ORDER = [
    "MSE",
    "VAR",
    "STD",
    "top5_mean",
    "top2_mean",
    "top1_mean",
    "top0.5_mean",
    "top0.1_mean",
]


def direction_aware_auc(auc: float) -> float:
    return max(auc, 1.0 - auc)


def clean_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def parse_log(log_path):
    """
    Parse one log file into:
        results[(class_name, defect_name)][aggregation] = roc_auc

    Parsing assumptions based on the provided logs:
    - A new experiment starts at:
        Running class='...', defect='...', runs=...
    - Per-experiment metrics appear after:
        ---Anomaly Scores---
    - Standard aggregations:
        ---MSE---
        ---VAR---
        ---STD---
    - TOPK aggregations:
        top5_mean {
            ROC-AUC: ...
        }
      etc.

    Important:
    - We parse only the per-class/per-defect experiment blocks.
    - We intentionally ignore the later class-summary blocks such as:
        ---mse---
        ROC-AUC: ...
      because those are dataset-level summaries, not class-defect points.
    """
    results = defaultdict(dict)

    current_class = None
    current_defect = None
    in_anomaly_scores = False
    current_agg = None
    topk_waiting_name = None

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()

            m_run = RUN_RE.search(line)
            if m_run:
                current_class = m_run.group(1)
                current_defect = m_run.group(2)
                in_anomaly_scores = False
                current_agg = None
                topk_waiting_name = None
                continue

            if current_class is None or current_defect is None:
                continue

            if "---Anomaly Scores---" in line:
                in_anomaly_scores = True
                current_agg = None
                topk_waiting_name = None
                continue

            if not in_anomaly_scores:
                continue

            # End of current experiment block
            if "Experiment end" in line:
                in_anomaly_scores = False
                current_agg = None
                topk_waiting_name = None
                continue

            # Standard aggregations
            if "---MSE---" in line:
                current_agg = "MSE"
                continue
            if "---MAX---" in line:
                current_agg = None   # explicitly ignore MAX
                continue
            if "---VAR---" in line:
                current_agg = "VAR"
                continue
            if "---STD---" in line:
                current_agg = "STD"
                continue

            # TOPK container line
            if "---TOPK---" in line or "---TOP-K---" in line:
                current_agg = None
                topk_waiting_name = None
                continue

            # TOPK named sections
            # TOPK named sections
            m_topk = re.search(r"(top[0-9.]+_mean)\s*\{", line)
            if m_topk:
                current_agg = m_topk.group(1)
                topk_waiting_name = current_agg
                continue

            # Closing brace resets only topk block state
            if line == "}":
                if topk_waiting_name is not None:
                    current_agg = None
                    topk_waiting_name = None
                continue

            # Capture first ROC-AUC under current aggregation
            if current_agg is not None:
                m_roc = ROC_RE.search(line)
                if m_roc:
                    auc = float(m_roc.group(1))
                    results[(current_class, current_defect)][current_agg] = auc
                    current_agg = None if topk_waiting_name is None else current_agg

    return dict(results)


def build_comparison(base_results, exp_results, mode="mse"):
    """
    Returns:
        agg_to_rows[agg] = list of dicts:
            {
              'class': ...,
              'defect': ...,
              'base_auc': ...,
              'exp_auc': ...,
              'base_dir': ...,
              'exp_dir': ...,
              'delta': ...
            }
    """
    common_keys = sorted(set(base_results.keys()) & set(exp_results.keys()))
    if not common_keys:
        raise ValueError("No overlapping (class, defect) pairs found between the two logs.")

    if mode == "mse":
        wanted_aggs = ["MSE"]
    else:
        wanted_aggs = AGG_CANONICAL_ORDER[:]

    agg_to_rows = defaultdict(list)

    for pair in common_keys:
        base_aggs = base_results.get(pair, {})
        exp_aggs = exp_results.get(pair, {})
        class_name, defect_name = pair

        for agg in wanted_aggs:
            if agg not in base_aggs or agg not in exp_aggs:
                continue

            base_auc = base_aggs[agg]
            exp_auc = exp_aggs[agg]
            base_dir = direction_aware_auc(base_auc)
            exp_dir = direction_aware_auc(exp_auc)
            delta = exp_dir - base_dir

            agg_to_rows[agg].append(
                {
                    "class": class_name,
                    "defect": defect_name,
                    "base_auc": base_auc,
                    "exp_auc": exp_auc,
                    "base_dir": base_dir,
                    "exp_dir": exp_dir,
                    "delta": delta,
                }
            )

    if not agg_to_rows:
        raise ValueError("No overlapping aggregation results found between the two logs.")

    return dict(agg_to_rows)


def plot_single_boxdot(ax, rows, agg_name, title=None):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["class"]].append(row["delta"])

    class_names = sorted(grouped.keys())
    data = [grouped[c] for c in class_names]
    positions = np.arange(1, len(class_names) + 1)

    ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=False,
        showfliers=False,
    )

    rng = np.random.default_rng(42)
    for i, class_name in enumerate(class_names, start=1):
        y = np.array(grouped[class_name], dtype=float)
        x = i + rng.uniform(-0.16, 0.16, size=len(y))
        ax.scatter(x, y, s=18, alpha=0.85)

    ax.axhline(0.0, linestyle="--", linewidth=1.0)

    ax.set_xticks(positions)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_xlabel("Class")
    ax.set_ylabel(r"$\Delta$ direction-aware ROC-AUC")

    if title is None:
        title = agg_name
    ax.set_title(title)

    ymin = min(min(vals) for vals in data)
    ymax = max(max(vals) for vals in data)
    span = max(0.02, ymax - ymin)
    pad = 0.12 * span
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)


def save_mse_figure(agg_to_rows, output_path):
    rows = agg_to_rows.get("MSE", [])
    if not rows:
        raise ValueError("No MSE rows found for plotting.")

    class_count = len(sorted({r["class"] for r in rows}))
    fig_width = max(8, 0.7 * class_count + 2.0)

    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    plot_single_boxdot(
        ax,
        rows,
        agg_name="MSE",
        title="MSE: exponential vs baseline\n(direction-aware ROC-AUC gain/loss)",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved MSE figure to: {output_path}")


def save_all_in_one_figure(agg_to_rows, output_path):
    aggs = [a for a in AGG_CANONICAL_ORDER if a in agg_to_rows and len(agg_to_rows[a]) > 0]
    if not aggs:
        raise ValueError("No aggregation rows found for all-aggregation plotting.")

    # 4 plots per page -> 2x2 layout
    plots_per_page = 4
    ncols = 2
    nrows = 2

    with PdfPages(output_path) as pdf:
        for start in range(0, len(aggs), plots_per_page):
            page_aggs = aggs[start:start + plots_per_page]

            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(14, 8.8),
                squeeze=False,
            )

            for ax, agg in zip(axes.flat, page_aggs):
                plot_single_boxdot(ax, agg_to_rows[agg], agg_name=agg, title=agg)

            for ax in axes.flat[len(page_aggs):]:
                ax.axis("off")

            fig.suptitle(
                "Exponential vs baseline: direction-aware ROC-AUC gain/loss",
                y=0.995
            )
            fig.tight_layout(rect=[0, 0, 1, 0.985])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved all-aggregation multi-page PDF to: {output_path}")


def save_appendix_figures(agg_to_rows, appendix_dir):
    os.makedirs(appendix_dir, exist_ok=True)

    for agg in AGG_CANONICAL_ORDER:
        rows = agg_to_rows.get(agg, [])
        if not rows:
            continue

        class_count = len(sorted({r["class"] for r in rows}))
        fig_width = max(8, 0.7 * class_count + 2.0)

        fig, ax = plt.subplots(figsize=(fig_width, 4.8))
        plot_single_boxdot(
            ax,
            rows,
            agg_name=agg,
            title=f"{agg}: exponential vs baseline\n(direction-aware ROC-AUC gain/loss)",
        )
        fig.tight_layout()

        out_path = os.path.join(appendix_dir, f"delta_diraware_{clean_filename(agg)}.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved appendix figure: {out_path}")


def print_summary(agg_to_rows):
    print("\nSummary:")
    print("Aggregation           N_pairs   mean_delta   median_delta")
    print("--------------------------------------------------------")
    for agg in AGG_CANONICAL_ORDER:
        rows = agg_to_rows.get(agg, [])
        if not rows:
            continue
        deltas = np.array([r["delta"] for r in rows], dtype=float)
        print(
            f"{agg:18s} {len(rows):7d} "
            f"{deltas.mean():11.6f} {np.median(deltas):13.6f}"
        )
    print("")


def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline vs exponential logs using direction-aware ROC-AUC."
    )
    parser.add_argument("baseline_log", help="Path to baseline log file")
    parser.add_argument("exp_log", help="Path to exponential/1b1 log file")
    parser.add_argument(
        "--mode",
        choices=["mse", "all"],
        default="mse",
        help="Plot MSE only or all aggregations",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Main output figure path",
    )
    parser.add_argument(
        "--appendix-dir",
        default=None,
        help="Directory to save separate appendix figures for each aggregation in --mode all",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.baseline_log):
        print(f"Error: baseline file not found: {args.baseline_log}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.exp_log):
        print(f"Error: exponential file not found: {args.exp_log}", file=sys.stderr)
        sys.exit(1)

    base_results = parse_log(args.baseline_log)
    exp_results = parse_log(args.exp_log)

    agg_to_rows = build_comparison(base_results, exp_results, mode=args.mode)

    if args.mode == "mse":
        if args.output is None:
            args.output = "delta_diraware_mse_boxplot.pdf"
        save_mse_figure(agg_to_rows, args.output)
    else:
        if args.output is None:
            args.output = "delta_diraware_all_aggregations.pdf"
        save_all_in_one_figure(agg_to_rows, args.output)

        if args.appendix_dir is not None:
            save_appendix_figures(agg_to_rows, args.appendix_dir)

    print_summary(agg_to_rows)


if __name__ == "__main__":
    main()