
from pathlib import Path
from datetime import datetime
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline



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


