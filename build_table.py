import re
import csv
import argparse
from pathlib import Path


RUN_RE = re.compile(r"Running class='([^']+)', defect='([^']+)'")
STRATEGY_RE = re.compile(r"timestep_strategy:\s*(?:TimestepStrategy\.)?([A-Z_a-z]+)")
BLOCK_RE = re.compile(r"---([A-Z]+)---")
TOPK_OPEN_RE = re.compile(r"(top[\d.]+_mean)\s*\{")

FLIPPED_ROC_RE = re.compile(r"\[diagnostic\]\s*ROC-AUC \(flipped\):\s*([0-9.]+)")

GOOD_STATS_RE = re.compile(
    r"\[diagnostic\]\s*good scores:\s*n=\d+,\s*mean=([0-9.eE+-]+),\s*median=([0-9.eE+-]+),"
)
DEFECT_STATS_RE = re.compile(
    r"\[diagnostic\]\s*defect scores:\s*n=\d+,\s*mean=([0-9.eE+-]+),\s*median=([0-9.eE+-]+),"
)

WARN_STRONG_RE = re.compile(r"WARN:\s*Strong score inversion:")


def normalize_strategy(raw):
    raw = raw.strip().lower()
    if raw == "default":
        return "baseline"
    if raw == "exponential":
        return "exponential"
    return raw


def normalize_aggregation(current_block, current_topk):
    if current_topk:
        return current_topk
    if not current_block:
        return None
    return current_block.lower()


def make_empty_case(strategy, cls, defect, aggregation):
    return {
        "strategy": strategy,
        "class": cls,
        "defect": defect,
        "aggregation": aggregation,
        "flipped_roc_auc": None,
        "median_good": None,
        "median_defect": None,
        "delta_median": None,
        "interpretation": None,
        "strong_flag": False,
    }


def finalize_if_flagged(current_case, rows):
    if current_case is None:
        return None

    if not current_case["strong_flag"]:
        return None

    medg = current_case["median_good"]
    medd = current_case["median_defect"]

    if medg is not None and medd is not None:
        current_case["delta_median"] = medd - medg

    current_case["interpretation"] = "strong score suspicion"
    rows.append(current_case)
    return None


def parse_log(log_path):
    rows = []

    current_class = None
    current_defect = None
    current_strategy = None
    current_block = None
    current_topk = None
    current_case = None

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()

            m = RUN_RE.search(line)
            if m:
                current_case = None
                current_class, current_defect = m.group(1), m.group(2)
                current_block = None
                current_topk = None
                continue

            m = STRATEGY_RE.search(line)
            if m:
                current_strategy = normalize_strategy(m.group(1))
                continue

            m = BLOCK_RE.search(line)
            if m:
                current_case = None
                current_block = m.group(1)
                current_topk = None
                continue

            m = TOPK_OPEN_RE.search(line)
            if m:
                current_case = None
                current_topk = m.group(1)
                continue

            if current_block is None and current_topk is None:
                continue

            if current_case is None:
                current_case = make_empty_case(
                    current_strategy,
                    current_class,
                    current_defect,
                    normalize_aggregation(current_block, current_topk),
                )

            m = FLIPPED_ROC_RE.search(line)
            if m:
                current_case["flipped_roc_auc"] = float(m.group(1))
                continue

            m = GOOD_STATS_RE.search(line)
            if m:
                current_case["median_good"] = float(m.group(2))
                continue

            m = DEFECT_STATS_RE.search(line)
            if m:
                current_case["median_defect"] = float(m.group(2))
                continue

            if WARN_STRONG_RE.search(line):
                if current_case is not None:
                    current_case["strong_flag"] = True
                current_case = finalize_if_flagged(current_case, rows)
                continue

    current_case = finalize_if_flagged(current_case, rows)
    return rows


def write_csv(rows, out_path):
    fieldnames = [
        "class",
        "defect",
        "aggregation",
        "flipped_roc_auc",
        "median_good",
        "median_defect",
        "delta_median",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {k: row.get(k) for k in fieldnames}
            for row in rows
        )


def main():
    print("This script extracts strong inversion cases from the experiment log and builds a CSV table.")
    parser = argparse.ArgumentParser(
        description="Build appendix table with only strong inversion cases."
    )
    parser.add_argument("logfile", type=Path, help="Path to log file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("appendix_inversion_cases.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    print("Parsing log file {}...".format(args.logfile))

    rows = parse_log(args.logfile)
    write_csv(rows, args.output)
    print("Wrote {} rows to {}".format(len(rows), args.output))

    # Convert the written CSV into a LaTeX longtable
    import pandas as pd

    tex_output = args.output.with_suffix(".tex")
    df = pd.read_csv(args.output)

    numeric_cols = [
        "flipped_roc_auc",
        "median_good",
        "median_defect",
        "delta_median",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    df = df.rename(columns={
        "class": "class",
        "defect": "defect",
        "aggregation": "aggregation",
        "flipped_roc_auc": "flipped ROC-AUC",
        "median_good": "median(good)",
        "median_defect": "median(defect)",
        "delta_median": "Δmedian = median(defect) - median(good)",
    })

    latex = df.to_latex(
        index=False,
        longtable=True,
        escape=True,
        caption="Strong score suspicion cases extracted from the experiment log.",
        label="tab:strong-score-suspicion-cases"
    )

    with open(tex_output, "w", encoding="utf-8") as f:
        f.write(latex)

    print("Wrote LaTeX table to {}".format(tex_output))

if __name__ == "__main__":
    main()