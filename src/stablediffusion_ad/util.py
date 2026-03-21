
from pathlib import Path
from datetime import datetime
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline
import json
from pathlib import Path
from PIL import Image



class CoreLog:
    def __init__(self, log_path, also_print=True, flush=True, mode="a"):
        """
        log_path: str or Path to the log file
        also_print: if True, prints to console too
        flush: if True, flushes file after each write
        mode: "a" append, "w" overwrite
        """
        self.log_path = Path(log_path)
        self.also_print = also_print
        self.flush = flush

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_path, mode, encoding="utf-8")

    def _stamp(self):
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _write(self, level, msg):
        line = f"[{self._stamp()}] {level}: {msg}"
        if self.also_print:
            print(line)
        self._fh.write(line + "\n")
        if self.flush:
            self._fh.flush()

    def info(self, msg):
        self._write("INFO", msg)

    def warn(self, msg):
        self._write("WARN", msg)

    def error(self, msg):
        self._write("ERROR", msg)

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        self.info("=== Log started ===")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            self.error(f"Exception: {exc!r}")
        self.info("=== Log ended ===")
        self.close()

class MvtecSample:
    def __init__(self, img, label, defect_type):
        self.image = img
        self.label = label         # 0=good, 1=anomaly
        self.defect_type = defect_type    # "good" or folder name like "crack"



# HERE
'''
def get_anomaly_imgs(class_name: str, defect_type : str, limiter: int):
    base_dataset_dirpath = "dataset/mvtec_anomaly_detection"
    if defect_type != "calibration":
        dir_path = base_dataset_dirpath + "/" + class_name + "/test/" + defect_type
    else:
        dir_path = base_dataset_dirpath + "/" + class_name + "/test/good"


    iter_dir_path = Path(dir_path)

    mvtec_samples = []

    is_defect = 1 if defect_type == "good" or defect_type == "calibration" else 0

    count = 0
    for p in sorted(iter_dir_path.iterdir()):
        if p.is_file() and p.suffix.lower() == ".png":
            img = Image.open(dir_path + "/" + p.name).convert("RGB") 
            mvtec_samples.append(MvtecSample(img, is_defect, p.name))

        if count == limiter - 1:
            break

        if limiter > 0:
            count += 1
    

    return mvtec_samples'''

def get_membank_imgs(
    class_name: str,
    limiter: int = 0,
) -> list[MvtecSample]:
    base_dataset_dirpath = Path("dataset/mvtec_anomaly_detection")
    train_good_dir = base_dataset_dirpath / class_name / "train" / "good"

    if not train_good_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_good_dir}")

    img_paths = sorted(train_good_dir.glob("*.png"))

    if len(img_paths) == 0:
        raise ValueError(f"No images found in {train_good_dir}")

    if limiter > 0:
        img_paths = img_paths[:limiter]

    train_samples = []
    for img_path in img_paths:
        img = Image.open(img_path).convert("RGB")
        train_samples.append(MvtecSample(img, 0, img_path.name))

    return train_samples




def get_anomaly_imgs(
    class_name: str,
    defect_type: str,
    limiter: int = 0,
    split: str = "test",
):
    base_dataset_dirpath = Path("dataset/mvtec_anomaly_detection")
    split_json_path = Path("mvtec_splits") / class_name / f"{split}_split.json"

    if not split_json_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_json_path}")

    with open(split_json_path, "r") as f:
        split_data = json.load(f)

    # Get the list of image relative paths from the JSON
    if defect_type == "good":
        rel_paths = split_data.get("good", [])
        is_defect = 0
    else:
        if defect_type == "*":
            return {
                defect_name: [
                    MvtecSample(
                        Image.open((base_dataset_dirpath / class_name / rel_path)).convert("RGB"),
                        1,
                        Path(rel_path).name,
                    )
                    for rel_path in rel_paths
                ]
                for defect_name, rel_paths in split_data.get("defects", {}).items()
            }
        else:
            rel_paths = split_data.get("defects", {}).get(defect_type, [])
        is_defect = 1  

    if defect_type != "good" and defect_type not in split_data.get("defects", {}):
        raise ValueError(
            f"Defect type '{defect_type}' not found in {split_json_path}"
        )

    if limiter > 0:
        rel_paths = rel_paths[:limiter]

    mvtec_samples = []
    class_root = base_dataset_dirpath / class_name

    for rel_path in rel_paths:
        img_path = class_root / rel_path

        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = Image.open(img_path).convert("RGB")
        mvtec_samples.append(MvtecSample(img, is_defect, Path(rel_path).name))

    return mvtec_samples

def compute_median_mad(scores: list[torch.Tensor], eps: float = 1e-12):
    if len(scores) == 0:
        raise ValueError("scores is an empty list")

    if not all(torch.is_tensor(x) for x in scores):
        raise TypeError("scores must be a list of torch.Tensor")

    s = torch.cat([x.detach().float().flatten() for x in scores], dim=0)

    med = torch.median(s)
    mad = torch.median(torch.abs(s - med))
    mad = torch.clamp(mad, min=eps)

    return med, mad

import json

def get_prompt(prompt_config_filepath: str, class_name: str) -> tuple[str, str]:
    with open(prompt_config_filepath, "r", encoding="utf-8") as f:
        prompt_map = json.load(f)

    if class_name not in prompt_map:
        raise KeyError(f"Class '{class_name}' not found in prompt config: {prompt_config_filepath}")

    prompts = prompt_map[class_name]
    return prompts["cond"], prompts["uncond"]

def normalize(scores):
    mu = scores.mean()
    std = scores.std() + 1e-8
    return (scores - mu) / std