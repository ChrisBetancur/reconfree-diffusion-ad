#!/usr/bin/env python3
"""
Create a boxplot + dots figure of MSE ROC-AUC by class from an experiment log.

Requirements:
- Y axis = ROC-AUC
- X axis = class name
- Each dot = one (class, defect) pair, using MSE only
- Horizontal dashed line at 0.5

Usage:
    python plot_mse_rocauc_boxdots.py full_phase_1b1_exp_log.txt
    python plot_mse_rocauc_boxdots.py full_phase_1b1_exp_log.txt -o mse_rocauc_by_class.pdf

Output:
- Saves a figure (PDF/PNG depending on -o)
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


RUN_RE = re.compile(r"Running class='([^']+)', defect='([^']+)', runs=\d+")
ROC_RE = re.compile(r"ROC-AUC:\s*([0-9]*\.?[0-9]+)")


def parse_log(log_path):
    """
    Parse the log and return a list of dicts:
        [{'class': ..., 'defect': ..., 'roc_auc': ...}, ...]
    Only MSE ROC-AUC values are extracted.

    Logic:
    - Detect current (class, defect) from "Running class=..., defect=..."
    - Find the next "---MSE---" block
    - Take the first "ROC-AUC: ..." after that block
    - Reset state and continue
    """
    results = []

    current_class = None
    current_defect = None
    waiting_for_mse = False
    inside_mse_block = False
    captured_for_current_pair = False

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()

            run_match = RUN_RE.search(line)
            if run_match:
                current_class = run_match.group(1)
                current_defect = run_match.group(2)
                waiting_for_mse = True
                inside_mse_block = False
                captured_for_current_pair = False
                continue

            if current_class is None or current_defect is None or captured_for_current_pair:
                continue

            # Enter MSE section for the current class/defect experiment
            if waiting_for_mse and "---MSE---" in line:
                inside_mse_block = True
                waiting_for_mse = False
                continue

            # If we are in the MSE block, grab the first ROC-AUC
            if inside_mse_block:
                roc_match = ROC_RE.search(line)
                if roc_match:
                    roc_auc = float(roc_match.group(1))
                    results.append(
                        {
                            "class": current_class,
                            "defect": current_defect,
                            "roc_auc": roc_auc,
                        }
                    )
                    captured_for_current_pair = True
                    inside_mse_block = False

    return results


def make_plot(results, output_path):
    if not results:
        raise ValueError("No MSE ROC-AUC entries were found in the log file.")

    grouped = defaultdict(list)
    labels = defaultdict(list)

    for row in results:
        grouped[row["class"]].append(row["roc_auc"])
        labels[row["class"]].append(row["defect"])

    class_names = sorted(grouped.keys())
    data = [grouped[c] for c in class_names]

    # Figure size scales with number of classes
    fig_width = max(8, 0.7 * len(class_names) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))

    # Boxplot
    bp = ax.boxplot(
        data,
        positions=np.arange(1, len(class_names) + 1),
        widths=0.55,
        patch_artist=False,
        showfliers=False,  # dots are shown explicitly below
    )

    # Overlay jittered dots: each dot = one class+defect pair
    rng = np.random.default_rng(42)
    for i, class_name in enumerate(class_names, start=1):
        y = np.array(grouped[class_name], dtype=float)
        x = i + rng.uniform(-0.16, 0.16, size=len(y))
        ax.scatter(x, y, s=24, alpha=0.85)

    # Horizontal 0.5 baseline
    ax.axhline(0.5, linestyle="--", linewidth=1.0)

    # Labels and formatting
    ax.set_xlabel("Class name")
    ax.set_ylabel("ROC-AUC")
    ax.set_xticks(np.arange(1, len(class_names) + 1))
    ax.set_xticklabels(class_names, rotation=45, ha="right")

    # ROC-AUC usually lies in [0, 1], but leave a little padding
    ymin = min(min(vals) for vals in data)
    ymax = max(max(vals) for vals in data)
    lower = min(0.0, ymin - 0.03)
    upper = max(1.0, ymax + 0.03)
    ax.set_ylim(lower, upper)

    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    fig.tight_layout()

    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot boxplot + dots of MSE ROC-AUC by class from log file."
    )
    parser.add_argument(
        "log_file",
        help="Path to the experiment log file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output figure path (default: <logfile_stem>_mse_rocauc_boxdots.pdf)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.log_file):
        print(f"Error: file not found: {args.log_file}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        stem = os.path.splitext(os.path.basename(args.log_file))[0]
        args.output = f"{stem}_mse_rocauc_boxdots.pdf"

    results = parse_log(args.log_file)

    # Optional sanity print
    print(f"Parsed {len(results)} class-defect MSE ROC-AUC points.")
    if len(results) == 0:
        print("No valid entries found.", file=sys.stderr)
        sys.exit(2)

    make_plot(results, args.output)


if __name__ == "__main__":
    main()