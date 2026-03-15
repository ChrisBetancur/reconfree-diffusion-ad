#!/usr/bin/env python3
import re
import csv
import argparse
from pathlib import Path


EXPERIMENT_RE = re.compile(r"Experiment Configurations <\s*([^,]+)\s*,\s*([^>]+)\s*>")
SECTION_RE = re.compile(r"---([A-Z\-]+)---")
TOPK_OPEN_RE = re.compile(r"(top[0-9.]+_mean)\s*\{")
ROC_RE = re.compile(r"ROC-AUC:\s*([0-9.]+)")
AP_RE = re.compile(r"AP:\s*([0-9.]+)")
COUNT_RE = re.compile(r"\[(all|good|defect)\]\s+n=(\d+)\s+std=([0-9.eE+-]+)\s+var=([0-9.eE+-]+)")


def parse_log_file(path: Path):
    rows = []

    current_class = None
    current_defect = None
    current_metric = None
    current_topk = None

    in_experiment = False
    experiment_has_scores = False

    overall_mode = False
    seen_first_overall_metric = False

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()

            exp_match = EXPERIMENT_RE.search(line)
            if exp_match:
                current_class = exp_match.group(1).strip()
                current_defect = exp_match.group(2).strip()
                current_metric = None
                current_topk = None
                in_experiment = True
                experiment_has_scores = False
                continue

            if "---Anomaly Scores---" in line and in_experiment:
                experiment_has_scores = True
                current_metric = None
                current_topk = None
                continue

            if "Experiment end" in line:
                # After all experiment blocks, the log prints the overall summary block.
                # We detect that by waiting for metrics after the last experiment end.
                in_experiment = False
                current_metric = None
                current_topk = None
                continue

            sec_match = SECTION_RE.search(line)
            if sec_match:
                sec_name = sec_match.group(1).strip()

                # Normalize TOP-K spelling
                if sec_name == "TOP-K":
                    sec_name = "TOPK"

                current_metric = sec_name
                current_topk = None

                # Detect overall summary:
                # metric sections appearing outside experiment blocks are treated as overall.
                if not in_experiment:
                    overall_mode = True
                    seen_first_overall_metric = True
                continue

            topk_match = TOPK_OPEN_RE.search(line)
            if topk_match and current_metric == "TOPK":
                current_topk = topk_match.group(1).strip()
                continue

            if line == "}":
                current_topk = None
                continue

            roc_match = ROC_RE.search(line)
            if roc_match and current_metric is not None:
                score_name = current_topk if (current_metric == "TOPK" and current_topk) else current_metric
                score_value = float(roc_match.group(1))

                scope = "overall" if overall_mode and not in_experiment else "defect"

                rows.append({
                    "source_file": str(path),
                    "class_name": current_class,
                    "defect_type": "__overall__" if scope == "overall" else current_defect,
                    "score_name": score_name,
                    "metric_type": "ROC-AUC",
                    "value": score_value,
                })
                continue

            ap_match = AP_RE.search(line)
            if ap_match and current_metric is not None:
                score_name = current_topk if (current_metric == "TOPK" and current_topk) else current_metric
                score_value = float(ap_match.group(1))

                scope = "overall" if overall_mode and not in_experiment else "defect"

                rows.append({
                    "source_file": str(path),
                    "class_name": current_class,
                    "defect_type": "__overall__" if scope == "overall" else current_defect,
                    "score_name": score_name,
                    "metric_type": "AP",
                    "value": score_value,
                })
                continue

            count_match = COUNT_RE.search(line)
            if count_match and current_metric is not None:
                split_name = count_match.group(1)
                n = int(count_match.group(2))
                std = float(count_match.group(3))
                var = float(count_match.group(4))
                score_name = current_topk if (current_metric == "TOPK" and current_topk) else current_metric
                scope = "overall" if overall_mode and not in_experiment else "defect"

                defect_value = "__overall__" if scope == "overall" else current_defect

                rows.append({
                    "source_file": str(path),
                    "class_name": current_class,
                    "defect_type": defect_value,
                    "score_name": score_name,
                    "metric_type": f"count_{split_name}",
                    "value": n,
                })
                rows.append({
                    "source_file": str(path),
                    "class_name": current_class,
                    "defect_type": defect_value,
                    "score_name": score_name,
                    "metric_type": f"std_{split_name}",
                    "value": std,
                })
                rows.append({
                    "source_file": str(path),
                    "class_name": current_class,
                    "defect_type": defect_value,
                    "score_name": score_name,
                    "metric_type": f"var_{split_name}",
                    "value": var,
                })
                continue

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Parse *_noMAD.txt logs and generate a CSV of defect and overall scores."
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=".",
        help="Directory to search recursively for *_noMAD.txt files",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="parsed_noMAD_scores.csv",
        help="Output CSV file",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    log_files = sorted(input_dir.rglob("*_noMAD.txt"))

    if not log_files:
        print(f"No files matching '*_noMAD.txt' found under: {input_dir}")
        return

    all_rows = []
    for log_file in log_files:
        try:
            rows = parse_log_file(log_file)
            all_rows.extend(rows)
        except Exception as e:
            print(f"Failed to parse {log_file}: {e}")

    if not all_rows:
        print("No rows were parsed.")
        return

    fieldnames = [
        "source_file",
        "class_name",
        "defect_type",
        "score_name",
        "metric_type",
        "value",
    ]

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()