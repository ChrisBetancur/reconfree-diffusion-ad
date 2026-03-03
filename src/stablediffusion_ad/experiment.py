import torch
from PIL import Image
import torchvision.transforms as T
from .util import CoreLog, get_anomaly_imgs, MvtecSample
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy, TextPromptSet
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import math

def load_png_to_vae_input_tensor(
    png_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    target_size=(512, 512),   # must be multiples of 8 for SD
):
    # Load PNG -> RGB
    img = Image.open(png_path).convert("RGB")

    # Resize (keep it simple + correct for SD)
    img = img.resize(target_size, resample=Image.BICUBIC)

    # PIL -> tensor in [0,1] then map to [-1,1]
    x = T.ToTensor()(img).unsqueeze(0)          # (1, 3, H, W), float32
    x = (x * 2.0 - 1.0).to(device=device, dtype=dtype)

    return x  # ready to feed into pipe.vae.encode(x)




class Experiment:
    def __init__(
        self,
        log: CoreLog,
        model_config_filepath: str,
        class_name: str
    ):
        self.log = log

        self.model = StableDiffusion_AD(self.log)
        self.model.configure_ad(model_config_filepath)

        self.anomaly_score_hist = {}
        self.class_name = class_name


    def configure_exp(self, exp_config_filepath: str, defect_type: str) -> None:
        self.log.info("Experiment Configurations <" + self.class_name + ", " + defect_type + ">")

        with open(exp_config_filepath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # --- experiment configs (uses [] like your configure_ad) ---
        self.text_prompt_set = cfg["baseline_configs"]["text_prompt_set"]

        self.defect_type = defect_type
        self.limiter = int(cfg["baseline_configs"]["limiter"])

        self.image_W = cfg["baseline_configs"]["image_batch"]["image_W"]
        self.image_H = cfg["baseline_configs"]["image_batch"]["image_H"]


        self.mvtec_samples = get_anomaly_imgs(self.class_name, self.defect_type, self.limiter)
        self.batch_size = len(self.mvtec_samples)



        
        # TEMPORARY USING ONLY EMPTY
        if self.text_prompt_set == "empty":
            self.text_prompt_batch = [""] * self.batch_size
            # self.text_prompt_batch = [f"a photo of a {self.defect_type} {self.class_name}"] * self.batch_size
        else:
            self.log.error("Temporary implementation, invalid text_prompt_set type")
            raise TypeError("Temporary implementation, invalid text_prompt_set type")

        self.residual_definition_type = cfg["baseline_configs"]["residual_definition_type"]
        self.timestep_strategy = cfg["baseline_configs"]["timestep_strategy"]
        # self.inference_step = cfg["baseline_configs"]["inference_step"]
        self.total_timesteps = cfg["baseline_configs"]["total_timesteps"]
        self.sample_interval = cfg["baseline_configs"]["sample_interval"]

        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("baseline_configs.batch_size must be a positive int.")
        # if not isinstance(self.inference_step, int) or self.inference_step <= 0:
        #    raise ValueError("baseline_configs.inference_step must be a positive int.")

        # --- logging (mirrors your style) ---
        self.log.info("Experiment Configurations {")
        self.log.info("baseline_configs:")

        self.log.info(f"    text_prompt_set: {self.text_prompt_set}")

        self.log.info("    image_batch:")
        self.log.info(f"        class_name: {self.class_name}")
        self.log.info(f"        defect_type: {self.defect_type}")

        self.log.info(f"    batch_size: {self.batch_size}")
        self.log.info(f"    residual_definition_type: {self.residual_definition_type}")
        self.log.info(f"    timestep_strategy: {self.timestep_strategy}")
        self.log.info(f"    total_timesteps: {self.total_timesteps}")
        self.log.info(f"    sample_interval: {self.sample_interval}")
        self.log.info("}")

    def measure_performance(self):
        if "good" not in self.anomaly_score_hist:
            raise ValueError("Need 'good' scores to evaluate.")
        if len(self.anomaly_score_hist) < 2:
            raise ValueError("Need at least one defect type in addition to 'good'.")

        y_true = []
        y_score = []

        for k, v in self.anomaly_score_hist.items():
            label = 0 if k == "good" else 1
            for t in v:
                y_true.append(label)
                y_score.append(t.detach().cpu().item())

        roc_auc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        self.log.info(f"ROC-AUC: {roc_auc:.4f}")
        self.log.info(f"AP: {ap:.4f}")

        y_true_np = np.asarray(y_true, dtype=np.int32)
        y_score_np = np.asarray(y_score, dtype=np.float64)

        good_scores = y_score_np[y_true_np == 0]
        defect_scores = y_score_np[y_true_np == 1]

        def _log_var_std(name, arr):
            n = arr.size
            if n < 2:
                self.log.info(f"[{name}] n={n} (need >=2 for sample var/std)")
                return None
            var = float(arr.var(ddof=1))  # sample variance
            std = float(arr.std(ddof=1))  # sample std
            self.log.info(f"[{name}] n={n} std={std:.6g} var={var:.6g}")
            return {"n": n, "std": std, "var": var}

        all_stats = _log_var_std("all", y_score_np)
        good_stats = _log_var_std("good", good_scores)
        defect_stats = _log_var_std("defect", defect_scores)

        # Optional: quick relative comparison (remove if you want even less output)
        if good_stats is not None and defect_stats is not None:
            var_ratio = defect_stats["var"] / good_stats["var"] if good_stats["var"] > 0 else float("nan")
            std_ratio = defect_stats["std"] / good_stats["std"] if good_stats["std"] > 0 else float("nan")
            self.log.info(f"[defect] vs good: var_ratio={var_ratio:.3g} std_ratio={std_ratio:.3g}")

        # Plot stays optional (unchanged)
        if plt:
            plt.figure()
            plt.hist(good_scores, bins=50, alpha=0.6, density=True, label="good")
            plt.hist(defect_scores, bins=50, alpha=0.6, density=True, label="defect")
            plt.xlabel("Anomaly score")
            plt.ylabel("Density")
            plt.title("Anomaly score distribution by class")
            plt.legend()

            fname = self.class_name
            out_path = os.path.join(os.getcwd(), fname)
            plt.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close()
            self.log.info(f"Saved score distribution plot to: {out_path}")

    def run_experiment(self, micro_batch_size = -1):
        self.log.info("Experiment Start")

        if micro_batch_size == -1:      
            anomaly_score_map = self.model.compute_anomaly_scores(
                mvtec_samples=self.mvtec_samples,
                image_W=self.image_W,
                image_H=self.image_H,
                text_prompt_batch=self.text_prompt_batch,
                residualDefinitionType=ResidualDefinitionType.DEFAULT,
                timestep_strategy=TimestepStrategy.DEFAULT,
                # num_inference_steps=self.inference_step
                total_timesteps = self.total_timesteps,
                sample_interval = self.sample_interval
            )
        else:
            anomaly_score_map = []
            
            n = len(self.mvtec_samples)
            steps_per_sample = math.ceil(self.total_timesteps / self.sample_interval)
            total = n * steps_per_sample

            with tqdm(total=total, desc="Experiment", unit="step") as pbar:
                for i in range(0, len(self.mvtec_samples), micro_batch_size):
                    sample_chunk = self.mvtec_samples[i:i+micro_batch_size]
                    prompt_chunk = self.text_prompt_batch[i:i+micro_batch_size]

                    def cb(k=1):
                        pbar.update(k)

                    scores = self.model.compute_anomaly_scores(
                        mvtec_samples=sample_chunk,
                        image_W=self.image_W,
                        image_H=self.image_H,
                        text_prompt_batch=prompt_chunk,
                        residualDefinitionType=ResidualDefinitionType.DEFAULT,
                        timestep_strategy=TimestepStrategy.DEFAULT,
                        total_timesteps=self.total_timesteps,
                        sample_interval=self.sample_interval,
                        show_progress=False,
                        progress_cb=cb
                    )

                    anomaly_score_map.extend([s.detach().cpu() for s in scores])
                    del scores


        self.log.info("---Anomaly Scores---")
        self.log.info(anomaly_score_map)
        self.log.info("Experiment end")

        self.anomaly_score_hist[self.defect_type] = anomaly_score_map


            