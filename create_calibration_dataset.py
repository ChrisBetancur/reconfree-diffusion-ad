#!/usr/bin/env python3
import argparse
import json
import math
import random
from pathlib import Path
from typing import List

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if is_image_file(p)])


def rel_to_class(class_dir: Path, file_path: Path) -> str:
    return str(file_path.relative_to(class_dir))


def process_class(class_dir: Path, output_root: Path, ratio: float, seed: int) -> None:
    test_dir = class_dir / "test"
    train_good_dir = class_dir / "train" / "good"

    if not test_dir.exists():
        print(f"[SKIP] {class_dir.name}: no test/ directory")
        return

    if not train_good_dir.exists():
        print(f"[SKIP] {class_dir.name}: no train/good directory")
        return

    rng = random.Random(seed)

    defect_dirs = [
        d for d in sorted(test_dir.iterdir())
        if d.is_dir() and d.name != "good"
    ]

    if not defect_dirs:
        print(f"[SKIP] {class_dir.name}: no defect folders under test/")
        return

    calibration = {
        "class_name": class_dir.name,
        "good": [],
        "defects": {}
    }

    test_split = {
        "class_name": class_dir.name,
        "good": [],
        "defects": {}
    }

    total_defect_calibration = 0

    print(f"\n[CLASS] {class_dir.name}")

    # Split each defect folder into calibration/test
    for defect_dir in defect_dirs:
        defect_images = list_images(defect_dir)
        n = len(defect_images)

        if n == 0:
            print(f"  [SKIP] defect {defect_dir.name}: no images")
            calibration["defects"][defect_dir.name] = []
            test_split["defects"][defect_dir.name] = []
            continue

        k = max(1, int(n * ratio))
        k = min(k, n)

        selected_cal = rng.sample(defect_images, k)
        selected_cal_set = set(selected_cal)
        selected_test = [p for p in defect_images if p not in selected_cal_set]

        calibration["defects"][defect_dir.name] = [
            rel_to_class(class_dir, p) for p in selected_cal
        ]
        test_split["defects"][defect_dir.name] = [
            rel_to_class(class_dir, p) for p in selected_test
        ]

        total_defect_calibration += len(selected_cal)

        print(
            f"  defect {defect_dir.name}: "
            f"calibration={len(selected_cal)}/{n}, "
            f"test={len(selected_test)}/{n}"
        )

    # Good images come from train/good
    good_images = list_images(train_good_dir)
    n_good = len(good_images)

    if n_good < total_defect_calibration:
        raise RuntimeError(
            f"{class_dir.name}: not enough train/good images. "
            f"Need {total_defect_calibration}, found {n_good}."
        )

    selected_good_cal = rng.sample(good_images, total_defect_calibration)

    calibration["good"] = [rel_to_class(class_dir, p) for p in selected_good_cal]

    # test_split good remains all test/good images, untouched
    test_good_dir = test_dir / "good"
    test_good_images = list_images(test_good_dir)
    test_split["good"] = [rel_to_class(class_dir, p) for p in test_good_images]

    print(
        f"  good(train): calibration={len(selected_good_cal)}/{n_good}"
    )
    print(
        f"  good(test): test={len(test_good_images)}"
    )

    calibration["summary"] = {
        "ratio": ratio,
        "seed": seed,
        "num_good": len(calibration["good"]),
        "num_defect_total": sum(len(v) for v in calibration["defects"].values()),
        "good_source": "train/good",
    }

    test_split["summary"] = {
        "ratio": ratio,
        "seed": seed,
        "num_good": len(test_split["good"]),
        "num_defect_total": sum(len(v) for v in test_split["defects"].values()),
        "good_source": "test/good",
    }

    class_output_dir = output_root / class_dir.name
    class_output_dir.mkdir(parents=True, exist_ok=True)

    cal_path = class_output_dir / "calibration_split.json"
    test_path = class_output_dir / "test_split.json"

    with open(cal_path, "w") as f:
        json.dump(calibration, f, indent=2)

    with open(test_path, "w") as f:
        json.dump(test_split, f, indent=2)

    print(f"  wrote: {cal_path}")
    print(f"  wrote: {test_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create disjoint calibration/test split files for MVTec."
    )
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Path to mvtec_anomaly_detection root",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        required=True,
        help="Writable directory where split JSON files will be saved",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.20,
        help="Fraction of each defect type assigned to calibration (default: 0.20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_root = Path(args.output_root).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Root path does not exist: {root}")

    output_root.mkdir(parents=True, exist_ok=True)

    class_dirs = [d for d in sorted(root.iterdir()) if d.is_dir()]

    for class_dir in class_dirs:
        process_class(
            class_dir=class_dir,
            output_root=output_root,
            ratio=args.ratio,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()