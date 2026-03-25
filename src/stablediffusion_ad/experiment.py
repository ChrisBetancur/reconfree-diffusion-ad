import torch
from PIL import Image
import torchvision.transforms as T
from .util import CoreLog, get_anomaly_imgs, MvtecSample, compute_median_mad, get_prompt, get_membank_imgs
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy, TextPromptSet, generate_timestep_batch
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import math
import clip
import csv

THRESHOLD = 0.4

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

        self.anomaly_score_mse = {}
        self.anomaly_score_max = {}
        self.anomaly_score_topk = {}
        self.anomaly_score_var = {}
        self.anomaly_score_std = {}

        self.anomaly_score_mse_clip = {}
        self.anomaly_score_max_clip = {}
        self.anomaly_score_topk_clip = {}
        self.anomaly_score_var_clip = {}
        self.anomaly_score_std_clip = {}

        self.roc_auc_score_hist = {}

        self.patching_enabled = False
        self.patch_size = None
        self.patch_stride = None
        self.patch_aggregation = "mean"

        self.class_name = class_name
        self.calibration_params = {}
        self.cached_good_scores = None

        self.calibration_done = False


    def configure_exp(self, exp_config_filepath: str, defect_type: str) -> None:
        self.log.info("Experiment Configurations <" + self.class_name + ", " + defect_type + ">")

        with open(exp_config_filepath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # --- experiment configs (uses [] like your configure_ad) ---
        self.text_prompt_set = cfg["baseline_configs"]["text_prompt_set"]
        self.guidance_scale = cfg["baseline_configs"]["guidance_scale"]
        self.use_cfg = cfg["baseline_configs"]["use_cfg"]


        self.defect_type = defect_type
        self.limiter = int(cfg["baseline_configs"]["limiter"])

        self.image_W = cfg["baseline_configs"]["image_batch"]["image_W"]
        self.image_H = cfg["baseline_configs"]["image_batch"]["image_H"]


        self.mvtec_samples = get_anomaly_imgs(self.class_name, self.defect_type, self.limiter)

        self.is_calibrated = cfg["baseline_configs"]["calibration"]

        self.batch_size = len(self.mvtec_samples)

        self.model.k_run = 0
        
        if self.text_prompt_set == "empty":
            self.cond_prompt_batch = [""] * self.batch_size
            self.uncond_prompt_batch = [""] * self.batch_size

            if self.use_cfg:
                self.log.warn(
                    "use_cfg=True with text_prompt_set='empty': "
                    "cond and uncond are both empty strings — CFG will have no effect."
                )
        elif self.text_prompt_set == "class_specific":
            cond_prompt, uncond_prompt = get_prompt(cfg["baseline_configs"]["prompt_config"], self.class_name)
            # self.cond_prompt_batch = [f"a clean photo of a {self.class_name}"] * self.batch_size
            self.cond_prompt_batch = [cond_prompt] * self.batch_size
            self.uncond_prompt_batch = [uncond_prompt] * self.batch_size
        else:
            self.log.error("Temporary implementation, invalid text_prompt_set type")
            raise TypeError("Temporary implementation, invalid text_prompt_set type")

        self.patching_enabled = cfg["baseline_configs"]["patching"]["patching_enabled"]
        self.patch_size = cfg["baseline_configs"]["patching"]["patch_size"]
        self.patch_stride = cfg["baseline_configs"]["patching"]["patch_stride"]
        self.patch_aggregation = cfg["baseline_configs"]["patching"]["patch_aggregation"]

        if self.patch_aggregation not in ["mean", "max"]:
            raise ValueError("Invalid patch_aggregation type. Must be 'mean' or 'max'.")

        '''if self.patching_enabled:
            self.model.set_patching(self.patching_enabled, self.patch_size, self.patch_stride, self.patch_aggregation)'''
        self.model.set_patching(
            self.patching_enabled,
            self.patch_size if self.patching_enabled else None,
            self.patch_stride if self.patching_enabled else None,
            self.patch_aggregation,
        )

        self.residual_definition_type = cfg["baseline_configs"]["residual_definition_type"]
        self.timestep_strategy = cfg["baseline_configs"]["timestep_strategy"]

        if self.timestep_strategy == "default":
            self.timestep_strategy = TimestepStrategy.DEFAULT
        elif self.timestep_strategy == "exponential":
            self.timestep_strategy = TimestepStrategy.EXPONENTIAL

        self.timestep_percent = float(cfg["baseline_configs"]["timestep_percent"])

        # self.inference_step = cfg["baseline_configs"]["inference_step"]
        self.total_timesteps = cfg["baseline_configs"]["total_timesteps"]
        self.sample_interval = cfg["baseline_configs"]["sample_interval"]

        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("baseline_configs.batch_size must be a positive int.")

        self.log.info("Experiment Configurations {")
        self.log.info("baseline_configs:")
        self.log.info(f"    text_prompt_set: {self.text_prompt_set}")
        self.log.info(f"    use_cfg: {self.use_cfg}")
        self.log.info(f"    guidance_scale: {self.guidance_scale}")

        if self.text_prompt_set != "empty":
            self.log.info(f"    cond_prompt: {self.cond_prompt_batch[0]}")
            self.log.info(f"    uncond_prompt: {self.uncond_prompt_batch[0]}")

        self.log.info("    image_batch:")
        self.log.info(f"        class_name: {self.class_name}")
        self.log.info(f"        defect_type: {self.defect_type}")
        self.log.info(f"        image_W: {self.image_W}")
        self.log.info(f"        image_H: {self.image_H}")

        self.log.info("    patching:")
        self.log.info(f"        patching_enabled: {self.patching_enabled}")
        self.log.info(f"        patch_size: {self.patch_size}")
        self.log.info(f"        patch_stride: {self.patch_stride}")
        self.log.info(f"        patch_aggregation: {self.patch_aggregation}")

        self.log.info(f"    batch_size: {self.batch_size}")
        self.log.info(f"    residual_definition_type: {self.residual_definition_type}")
        self.log.info(f"    timestep_strategy: {self.timestep_strategy}")
        self.log.info(f"    timestep_percent: {self.timestep_percent}")
        self.log.info(f"    total_timesteps: {self.total_timesteps}")
        self.log.info(f"    sample_interval: {self.sample_interval}")
        self.log.info(f"    is_calibrated: {self.is_calibrated}")
        self.log.info("}")

        self.membank = []

        # SHOULD RUN ONLY ONCE
        if self.is_calibrated and self.calibration_done == False:
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.model.torch_device)
            self.clip_model.eval()
            membank_samples = get_membank_imgs(self.class_name)


            for good_sample in membank_samples:
                with torch.no_grad():
                    img_tensor = self.clip_preprocess(good_sample.image).unsqueeze(0).to(self.model.torch_device)  # (1, 3, 224, 224)
                    feat = self.clip_model.encode_image(img_tensor)   # (1, D)
                self.membank.append(feat.squeeze(0))   # store (D,) vector


            self.calibration_params["name_good"] = self.class_name
            self.calibration_params["samples_good"] = membank_samples
            self.calibration_params["membank_good"] = torch.stack(self.membank)

            self.model.setup_calibration_params({"membank_good": self.calibration_params["membank_good"]})

            self.log.info("Calibrating model...")

            '''text_prompt_batch = []
            
            if self.text_prompt_set == "empty":
                text_prompt_batch = [""] * len(self.calibration_params["samples_good"])

            anomaly_score_map = self._generate_anomaly_score_map(
                samples = self.calibration_params["samples_good"],
                text_prompt_batch = text_prompt_batch,
                micro_batch_size = 2
            )'''

            calibration_cond_prompt_batch = [self.cond_prompt_batch[0]] * len(self.calibration_params["samples_good"])
            calibration_uncond_prompt_batch = [self.uncond_prompt_batch[0]] * len(self.calibration_params["samples_good"])

            anomaly_score_map = self._generate_anomaly_score_map(
                samples = self.calibration_params["samples_good"],
                cond_prompt_batch=calibration_cond_prompt_batch,
                uncond_prompt_batch=calibration_uncond_prompt_batch,
                micro_batch_size = 2
            )

            med, mad = compute_median_mad(anomaly_score_map["mse"])

            self.calibration_params["mse_median_good"] = float(med.cpu().item())
            self.calibration_params["mse_mad_good"] = float(mad.cpu().item())
            self.calibration_params["mse_n_good"] = int(sum(x.numel() for x in anomaly_score_map["mse"]))


            med, mad = compute_median_mad(anomaly_score_map["max"])

            self.calibration_params["max_median_good"] = float(med.cpu().item())
            self.calibration_params["max_mad_good"] = float(mad.cpu().item())
            self.calibration_params["max_n_good"] = int(sum(x.numel() for x in anomaly_score_map["max"]))


            self.calibration_params["topk"] = {}

            for topk_name, topk_tensor in anomaly_score_map["topk"].items():
                med, mad = compute_median_mad(topk_tensor)
                self.calibration_params["topk"][topk_name] = {}
                self.calibration_params["topk"][topk_name]["median_good"] = float(med.cpu().item())
                self.calibration_params["topk"][topk_name]["mad_good"] = float(mad.cpu().item())
                self.calibration_params["topk"][topk_name]["n_good"] = int(sum(x.numel() for x in anomaly_score_map["topk"][topk_name]))
            

            med, mad = compute_median_mad(anomaly_score_map["var"])

            self.calibration_params["var_median_good"] = float(med.cpu().item())
            self.calibration_params["var_mad_good"] = float(mad.cpu().item())
            self.calibration_params["var_n_good"] = int(sum(x.numel() for x in anomaly_score_map["var"]))

            med, mad = compute_median_mad(anomaly_score_map["std"])

            self.calibration_params["std_median_good"] = float(med.cpu().item())
            self.calibration_params["std_mad_good"] = float(mad.cpu().item())
            self.calibration_params["std_n_good"] = int(sum(x.numel() for x in anomaly_score_map["std"]))


            med, mad = compute_median_mad(anomaly_score_map["clip"])

            self.calibration_params["clip_median_good"] = float(med.cpu().item())
            self.calibration_params["clip_mad_good"] = float(mad.cpu().item())
            self.calibration_params["clip_n_good"] = int(sum(x.numel() for x in anomaly_score_map["clip"]))




            self.log.info("Calibration params:")
            self.log.info(f"    mse_median_good: {self.calibration_params['mse_median_good']:.6e}")
            self.log.info(f"    mse_mad_good: {self.calibration_params['mse_mad_good']:.6e}")
            self.log.info(f"    mse_n_good: {self.calibration_params['mse_n_good']}")

            self.log.info(f"    max_median_good: {self.calibration_params['max_median_good']:.6e}")
            self.log.info(f"    max_mad_good: {self.calibration_params['max_mad_good']:.6e}")
            self.log.info(f"    max_n_good: {self.calibration_params['max_n_good']}")

            self.log.info(f"    var_median_good: {self.calibration_params['var_median_good']:.6e}")
            self.log.info(f"    var_mad_good: {self.calibration_params['var_mad_good']:.6e}")
            self.log.info(f"    var_n_good: {self.calibration_params['var_n_good']}")

            self.log.info(f"    std_median_good: {self.calibration_params['std_median_good']:.6e}")
            self.log.info(f"    std_mad_good: {self.calibration_params['std_mad_good']:.6e}")
            self.log.info(f"    std_n_good: {self.calibration_params['std_n_good']}")

            self.log.info(f"    clip_median_good: {self.calibration_params['clip_median_good']:.6e}")
            self.log.info(f"    clip_mad_good: {self.calibration_params['clip_mad_good']:.6e}")
            self.log.info(f"    clip_n_good: {self.calibration_params['clip_n_good']}")

            if "topk" in self.calibration_params:
                self.log.info("    topk:")
                for topk_name, params in self.calibration_params["topk"].items():
                    self.log.info(f"        {topk_name}:")
                    self.log.info(f"            median_good: {params['median_good']:.6e}")
                    self.log.info(f"            mad_good: {params['mad_good']:.6e}")
                    self.log.info(f"            n_good: {params['n_good']}")

            self.model.setup_calibration_params(self.calibration_params)

            self.calibration_done = True
            
            



    def report_ROC(self, defect_type, metric_name, anomaly_score, is_calibration_step=False):
        y_true = []
        y_score = []

        for k, v in anomaly_score.items():
            label = 0 if k == "good" else 1
            for t in v:
                y_true.append(label)
                y_score.append(t.detach().cpu().item())

        y_true  = np.array(y_true)
        y_score = np.array(y_score)

        roc_auc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        self.log.info(f"ROC-AUC: {roc_auc:.4f}")
        self.log.info(f"AP: {ap:.4f}")

        # Diagnostic only: check whether the ranking is inverted
        roc_auc_flipped = 1.0 - roc_auc          # exact, no need to recompute
        ap_flipped = average_precision_score(y_true, -y_score)  # NOT redundant, keep this

        ap_also_inverted = ap_flipped > ap

        strong_inversion     = roc_auc < 0.30 and ap_also_inverted
        suspicious_inversion = 0.30 <= roc_auc < 0.45 and ap_also_inverted
        catastrophic_failure = 0.45 <= roc_auc <= 0.55  # no ap check, signal is just absent

        should_diagnose = strong_inversion or suspicious_inversion or catastrophic_failure

        if should_diagnose:
            good_scores = [t.detach().cpu().item() for t in anomaly_score.get("good", [])]
            defect_scores = []
            for k, v in anomaly_score.items():
                if k != "good":
                    defect_scores.extend([t.detach().cpu().item() for t in v])

            self.log.info(f"[diagnostic] ROC-AUC (flipped): {roc_auc_flipped:.4f}")
            self.log.info(f"[diagnostic] AP (flipped): {ap_flipped:.4f}")
            
            if len(good_scores) > 0:
                self.log.info(
                    f"[diagnostic] good scores: n={len(good_scores)}, "
                    f"mean={np.mean(good_scores):.4f}, median={np.median(good_scores):.4f}, "
                    f"min={np.min(good_scores):.4f}, max={np.max(good_scores):.4f}"
                )
            if len(defect_scores) > 0:
                self.log.info(
                    f"[diagnostic] defect scores: n={len(defect_scores)}, "
                    f"mean={np.mean(defect_scores):.4f}, median={np.median(defect_scores):.4f}, "
                    f"min={np.min(defect_scores):.4f}, max={np.max(defect_scores):.4f}"
                )

            if strong_inversion:
                self.log.warn(
                    f"Strong score inversion: ROC-AUC={roc_auc:.4f}, "
                    f"flipped={roc_auc_flipped:.4f}, AP flipped={ap_flipped:.4f} > raw={ap:.4f}"
                )
            elif suspicious_inversion:
                self.log.warn(
                    f"Suspicious score inversion: ROC-AUC={roc_auc:.4f}, "
                    f"AP corroborates (flipped={ap_flipped:.4f} > raw={ap:.4f})"
                )
            elif catastrophic_failure:
                self.log.warn(
                    f"Catastrophic failure: ROC-AUC={roc_auc:.4f}, near-chance, no discriminative signal"
                )

        if defect_type not in self.roc_auc_score_hist:
            self.roc_auc_score_hist[defect_type] = {}

        if metric_name not in self.roc_auc_score_hist[defect_type]:
            self.roc_auc_score_hist[defect_type][metric_name] = []

        self.roc_auc_score_hist[defect_type][metric_name].append(roc_auc)

        return y_true, y_score


    def measure_performance(self):
        def _validate_score_map(name, score_map):
            if "good" not in score_map:
                raise ValueError(f"Need 'good' scores to evaluate {name}.")
            if len(score_map) < 2:
                raise ValueError(f"Need at least one defect type in addition to 'good' for {name}.")

        def _log_var_std(group_name, arr):
            n = arr.size
            if n < 2:
                self.log.info(f"[{group_name}] n={n} (need >=2 for sample var/std)")
                return None
            var = float(arr.var(ddof=1))
            std = float(arr.std(ddof=1))
            self.log.info(f"[{group_name}] n={n} std={std:.6g} var={var:.6g}")
            return {"n": n, "std": std, "var": var}

        def _log_distribution_stats(y_true, y_score):
            y_true_np = np.asarray(y_true, dtype=np.int32)
            y_score_np = np.asarray(y_score, dtype=np.float64)
            good_scores   = y_score_np[y_true_np == 0]
            defect_scores = y_score_np[y_true_np == 1]
            _log_var_std("all",    y_score_np)
            _log_var_std("good",   good_scores)
            _log_var_std("defect", defect_scores)

        def _flatten_good(score_map):
            """If good scores are nested lists (multi-seed), flatten all runs into one list."""
            result = {}
            for defect_name, scores in score_map.items():
                if (defect_name == "good"
                        and isinstance(scores, list)
                        and len(scores) > 0
                        and isinstance(scores[0], list)):
                    result[defect_name] = [s for run in scores for s in run]
                else:
                    result[defect_name] = scores
            return result

        def _evaluate_score_family(name, score_map):
            self.log.info(f"---{name}---")
            flat_map = _flatten_good(score_map)
            _validate_score_map(name, flat_map)
            y_true, y_score = self.report_ROC("overall", name, flat_map, True)
            _log_distribution_stats(y_true, y_score)

        def _evaluate_topk_family(topk_score_map, label_suffix=""):
            self.log.info(f"---TOPK{label_suffix}---")

            # get topk key names safely for both single and multi-seed
            good_val = topk_score_map["good"]
            if isinstance(good_val, list) and len(good_val) > 0 and isinstance(good_val[0], dict):
                topk_keys = good_val[0].keys()   # multi-seed: list of dicts
            else:
                topk_keys = good_val.keys()       # single-seed: plain dict

            for topk_name in topk_keys:
                topk_map = {}
                for defect_name, defect_topk_map in topk_score_map.items():
                    if (defect_name == "good"
                            and isinstance(defect_topk_map, list)
                            and len(defect_topk_map) > 0
                            and isinstance(defect_topk_map[0], dict)):
                        # multi-seed: flatten all runs into one list
                        topk_map[defect_name] = [s for run in defect_topk_map for s in run[topk_name]]
                    else:
                        topk_map[defect_name] = defect_topk_map[topk_name]

                self.log.info(topk_name + " {")
                y_true, y_score = self.report_ROC("overall", topk_name + label_suffix, topk_map, True)
                _log_distribution_stats(y_true, y_score)
                self.log.info("}")

        # ── plain SD residual scores ──────────────────────────────────────────
        score_families = [
            ("mse", self.anomaly_score_mse),
            ("max", self.anomaly_score_max),
            ("var", self.anomaly_score_var),
            ("std", self.anomaly_score_std),
        ]

        for name, score_map in score_families:
            _evaluate_score_family(name, score_map)

        if "good" in self.anomaly_score_topk and len(self.anomaly_score_topk) >= 2:
            _evaluate_topk_family(self.anomaly_score_topk, label_suffix="")

        # ── clip combined scores ──────────────────────────────────────────────
        if self.is_calibrated:
            clip_families = [
                ("mse_clip", self.anomaly_score_mse_clip),
                ("max_clip", self.anomaly_score_max_clip),
                ("var_clip", self.anomaly_score_var_clip),
                ("std_clip", self.anomaly_score_std_clip),
            ]

            for name, score_map in clip_families:
                if "good" in score_map and len(score_map) >= 2:
                    _evaluate_score_family(name, score_map)

            if "good" in self.anomaly_score_topk_clip and len(self.anomaly_score_topk_clip) >= 2:
                _evaluate_topk_family(self.anomaly_score_topk_clip, label_suffix="_clip")

        
    def write_roc_auc_score_history(self):
        with open("roc_results.csv", "w", newline="") as f:
            writer = csv.writer(f)

            max_runs = 0
            for defect_type, metrics in self.roc_auc_score_hist.items():
                for metric, values in metrics.items():
                    max_runs = max(max_runs, len(values))

            header = ["class_name", "defect_type", "metric"] + [f"run_{i}" for i in range(max_runs)]
            writer.writerow(header)

            for defect_type, metrics in self.roc_auc_score_hist.items():
                for metric, values in metrics.items():
                    row = [self.class_name, defect_type, metric] + values
                    row += [""] * (max_runs - len(values))
                    writer.writerow(row)


    def _generate_anomaly_score_map(self, 
        samples, cond_prompt_batch, uncond_prompt_batch, micro_batch_size):


        if micro_batch_size == -1:      
            anomaly_score_map = self.model.compute_anomaly_scores(
                mvtec_samples=samples,
                cond_prompt_batch=cond_prompt_batch,
                uncond_prompt_batch=uncond_prompt_batch,
                timestep_strategy=self.timestep_strategy,
                timestep_percent = self.timestep_percent,
                total_timesteps = self.total_timesteps,
                sample_interval = self.sample_interval,
                guidance_scale = self.guidance_scale,
                use_cfg = self.use_cfg,
                clip_model=self.clip_model if self.is_calibrated else None,
                clip_preprocess=self.clip_preprocess if self.is_calibrated else None,
            )
        else:
            anomaly_score_map = {
                "mse": [], "max": [], "var": [], "std": [],
                "topk": {},
                "clip": [],
                "mse_clip": [], "max_clip": [], "var_clip": [], "std_clip": [],
                "topk_clip": {}
            }
            
            '''n = len(samples)
            steps_per_sample = math.ceil(self.total_timesteps / self.sample_interval)
            total = n * steps_per_sample'''

            n = len(samples)
            num_chunks = math.ceil(n / micro_batch_size)

            T = int(getattr(self.model.pipe.scheduler.config, "num_train_timesteps", self.total_timesteps))
            safe_max = min(self.total_timesteps, T) - 1  # never exceed scheduler range

            timesteps = generate_timestep_batch(
                timestep_strategy=self.timestep_strategy,
                max_timesteps=safe_max,
                sample_interval=self.sample_interval,
                timestep_percent=self.timestep_percent,
            )

            
            
            '''steps_per_chunk = len(range(self.sample_interval // 2, self.total_timesteps, self.sample_interval))
            total = num_chunks * steps_per_chunk'''
            steps_per_chunk = len(timesteps)
            total = num_chunks * steps_per_chunk


            with tqdm(total=total, desc="Experiment", unit="step") as pbar:
                for i in range(0, len(samples), micro_batch_size):
                    sample_chunk = samples[i:i+micro_batch_size]
                    cond_prompt_chunk = cond_prompt_batch[i:i+micro_batch_size]
                    uncond_prompt_chunk = uncond_prompt_batch[i:i+micro_batch_size]

                    def cb(k=1):
                        pbar.update(k)

                    scores = self.model.compute_anomaly_scores(
                        mvtec_samples=sample_chunk,
                        cond_prompt_batch=cond_prompt_chunk,
                        uncond_prompt_batch=uncond_prompt_chunk,
                        timestep_strategy=self.timestep_strategy,
                        timestep_percent = self.timestep_percent,
                        total_timesteps=safe_max + 1,
                        sample_interval=self.sample_interval,
                        guidance_scale = self.guidance_scale,
                        use_cfg = self.use_cfg,
                        clip_model=self.clip_model if self.is_calibrated else None,
                        clip_preprocess=self.clip_preprocess if self.is_calibrated else None,
                        show_progress=False,
                        progress_cb=cb
                    )


                    anomaly_score_map["mse"].extend([s.detach().cpu() for s in scores["mse"]])
                    anomaly_score_map["max"].extend([s.detach().cpu() for s in scores["max"]])
                    
                    for topk_name, topk_tensor in scores["topk"].items():
                        if topk_name not in anomaly_score_map["topk"]:
                            anomaly_score_map["topk"][topk_name] = []
                        anomaly_score_map["topk"][topk_name].extend([s.detach().cpu() for s in topk_tensor])

                    anomaly_score_map["var"].extend([s.detach().cpu() for s in scores["var"]])
                    anomaly_score_map["std"].extend([s.detach().cpu() for s in scores["std"]])
                    
                    if self.is_calibrated:
                        anomaly_score_map["clip"].extend([s.detach().cpu() for s in scores["clip"]])
                        anomaly_score_map["mse_clip"].extend([s.detach().cpu() for s in scores["mse_clip"]])
                        anomaly_score_map["max_clip"].extend([s.detach().cpu() for s in scores["max_clip"]])
                        
                        for topk_name, topk_tensor in scores["topk_clip"].items():
                            if topk_name not in anomaly_score_map["topk_clip"]:
                                anomaly_score_map["topk_clip"][topk_name] = []
                            anomaly_score_map["topk_clip"][topk_name].extend([s.detach().cpu() for s in topk_tensor])

                        anomaly_score_map["var_clip"].extend([s.detach().cpu() for s in scores["var_clip"]])
                        anomaly_score_map["std_clip"].extend([s.detach().cpu() for s in scores["std_clip"]])


                    del scores

        return anomaly_score_map


    def run_experiment(self, micro_batch_size = -1):
        is_multi_seed = isinstance(self.model.seed, list) and len(self.model.seed) > 1
        
        if not is_multi_seed or self.defect_type == "good":
            self.log.info("Experiment Start")
        elif is_multi_seed and self.defect_type != "good":
            if "good" not in self.anomaly_score_mse:
                raise ValueError("Multi-seed defect run requires 'good' scores to be generated first.")
            self.log.info(f"Experiment Start - Run {self.model.k_run + 1}/{len(self.model.seed)}")




        raw_anomaly_score_map = self._generate_anomaly_score_map(
            samples = self.mvtec_samples,
            cond_prompt_batch=self.cond_prompt_batch,
            uncond_prompt_batch=self.uncond_prompt_batch,
            micro_batch_size = micro_batch_size
        )

        anomaly_score_map = {}

        '''if self.is_calibrated:

            

            anomaly_score_map["mse"] = self.calibrate_scores(raw_anomaly_score_map["mse"], "mse")
            anomaly_score_map["max"] = self.calibrate_scores(raw_anomaly_score_map["max"], "max")

            for topk_name in anomaly_score_map["topk"]:
                anomaly_score_map["topk"][topk_name] = self.calibrate_topk_scores(raw_anomaly_score_map["topk"][topk_name], topk_name)

            anomaly_score_map["var"] = self.calibrate_scores(raw_anomaly_score_map["var"], "var")
            anomaly_score_map["std"] = self.calibrate_scores(raw_anomaly_score_map["std"], "std")


            raw = torch.cat([x.detach().float().flatten().cpu() for x in raw_anomaly_score_map["mse"]], dim=0)
            cal = torch.cat([x.detach().float().flatten().cpu() for x in anomaly_score_map], dim=0)

            med = float(self.calibration_params["mse_median_good"])
            mad = float(self.calibration_params["mse_mad_good"])

            pred = (raw - med) / mad

            print("same shape:", raw.shape, cal.shape, pred.shape)
            print("cal equals predicted:", torch.allclose(cal, pred, atol=1e-6, rtol=1e-6))
            print("max abs diff:", (cal - pred).abs().max().item())
            print(torch.equal(torch.argsort(raw), torch.argsort(cal)))

            exit(1)'''

        #if self.defect_type != "calibration":
        if self.defect_type != "good":
            self.log.info("---Anomaly Scores---")

        if is_multi_seed and self.defect_type == "good":
            if self.model.k_run == 0:
                self.anomaly_score_mse[self.defect_type] = []
                self.anomaly_score_max[self.defect_type] = []
                self.anomaly_score_topk[self.defect_type] = []
                self.anomaly_score_var[self.defect_type] = []
                self.anomaly_score_std[self.defect_type] = []

                if self.is_calibrated:
                    self.anomaly_score_mse_clip[self.defect_type] = []
                    self.anomaly_score_max_clip[self.defect_type] = []
                    self.anomaly_score_var_clip[self.defect_type] = []
                    self.anomaly_score_std_clip[self.defect_type] = []
                    self.anomaly_score_topk_clip[self.defect_type] = []

            self.anomaly_score_mse[self.defect_type].append(raw_anomaly_score_map["mse"])
            self.anomaly_score_max[self.defect_type].append(raw_anomaly_score_map["max"])
            self.anomaly_score_topk[self.defect_type].append(raw_anomaly_score_map["topk"])
            self.anomaly_score_var[self.defect_type].append(raw_anomaly_score_map["var"])
            self.anomaly_score_std[self.defect_type].append(raw_anomaly_score_map["std"])

            if self.is_calibrated:
                self.anomaly_score_mse_clip[self.defect_type].append(raw_anomaly_score_map["mse_clip"])
                self.anomaly_score_max_clip[self.defect_type].append(raw_anomaly_score_map["max_clip"])
                self.anomaly_score_var_clip[self.defect_type].append(raw_anomaly_score_map["var_clip"])
                self.anomaly_score_std_clip[self.defect_type].append(raw_anomaly_score_map["std_clip"])
                self.anomaly_score_topk_clip[self.defect_type].append(raw_anomaly_score_map["topk_clip"])
        else:
            self.anomaly_score_mse[self.defect_type] = raw_anomaly_score_map["mse"]
            self.anomaly_score_max[self.defect_type] = raw_anomaly_score_map["max"]
            self.anomaly_score_topk[self.defect_type] = raw_anomaly_score_map["topk"]
            self.anomaly_score_var[self.defect_type] = raw_anomaly_score_map["var"]
            self.anomaly_score_std[self.defect_type] = raw_anomaly_score_map["std"]

            if self.is_calibrated:
                self.anomaly_score_mse_clip[self.defect_type] = raw_anomaly_score_map["mse_clip"]
                self.anomaly_score_max_clip[self.defect_type] = raw_anomaly_score_map["max_clip"]
                self.anomaly_score_var_clip[self.defect_type] = raw_anomaly_score_map["var_clip"]
                self.anomaly_score_std_clip[self.defect_type] = raw_anomaly_score_map["std_clip"]
                self.anomaly_score_topk_clip[self.defect_type] = raw_anomaly_score_map["topk_clip"]

        '''self.log.info(self.anomaly_score_mse[self.defect_type])
        self.log.info(self.anomaly_score_max[self.defect_type])
        self.log.info(self.anomaly_score_topk[self.defect_type])'''
        

        if self.defect_type != "good" and is_multi_seed:
            if isinstance(self.anomaly_score_mse["good"], list) == False:
                self.log.error(f"Need to run good for {is_multi_seed}")
                exit(1)

        if "good" in self.anomaly_score_mse and len(self.anomaly_score_mse) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_mse["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_mse[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_mse["good"],
                    self.defect_type: self.anomaly_score_mse[self.defect_type],
                }

            self.log.info("---MSE---")
            self.report_ROC(self.defect_type, "mse", local_map)

        if "good" in self.anomaly_score_max and len(self.anomaly_score_max) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_max["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_max[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_max["good"],
                    self.defect_type: self.anomaly_score_max[self.defect_type],
                }

            self.log.info("---MAX---")
            self.report_ROC(self.defect_type, "max", local_map)

        if "good" in self.anomaly_score_topk and len(self.anomaly_score_topk) >= 2:
            self.log.info("---TOPK---")
            topk_metrics = None
            if is_multi_seed:
                topk_metrics = self.anomaly_score_topk["good"][self.model.k_run]
            else:
                topk_metrics = self.anomaly_score_topk["good"]

            for topk_name in topk_metrics:
                if is_multi_seed:
                    local_map = {
                        "good": self.anomaly_score_topk["good"][self.model.k_run][topk_name],
                        self.defect_type: self.anomaly_score_topk[self.defect_type][topk_name],
                    }
                else:
                    local_map = {
                        "good": self.anomaly_score_topk["good"][topk_name],
                        self.defect_type: self.anomaly_score_topk[self.defect_type][topk_name],
                    }
                self.log.info(topk_name + " {")
                self.report_ROC(self.defect_type, topk_name, local_map)
                self.log.info("}")

        if "good" in self.anomaly_score_var and len(self.anomaly_score_var) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_var["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_var[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_var["good"],
                    self.defect_type: self.anomaly_score_var[self.defect_type],
                }
            self.log.info("---VAR---")
            self.report_ROC(self.defect_type, "var", local_map)

        if "good" in self.anomaly_score_std and len(self.anomaly_score_std) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_std["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_std[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_std["good"],
                    self.defect_type: self.anomaly_score_std[self.defect_type],
                }
            self.log.info("---STD---")
            self.report_ROC(self.defect_type, "std", local_map)

        



        # CLIP
        if "good" in self.anomaly_score_mse_clip and len(self.anomaly_score_mse_clip) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_mse_clip["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_mse_clip[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_mse_clip["good"],
                    self.defect_type: self.anomaly_score_mse_clip[self.defect_type],
                }
            self.log.info("---MSE+CLIP---")
            self.report_ROC(self.defect_type, "mse_clip", local_map)

        if "good" in self.anomaly_score_max_clip and len(self.anomaly_score_max_clip) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_max_clip["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_max_clip[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_max_clip["good"],
                    self.defect_type: self.anomaly_score_max_clip[self.defect_type],
                }

            self.log.info("---MAX+CLIP---")
            self.report_ROC(self.defect_type, "max_clip", local_map)

        if "good" in self.anomaly_score_var_clip and len(self.anomaly_score_var_clip) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_var_clip["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_var_clip[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_var_clip["good"],
                    self.defect_type: self.anomaly_score_var_clip[self.defect_type],
                }

            self.log.info("---VAR+CLIP---")
            self.report_ROC(self.defect_type, "var_clip", local_map)

        if "good" in self.anomaly_score_std_clip and len(self.anomaly_score_std_clip) >= 2:
            if is_multi_seed:
                local_map = {
                    "good": self.anomaly_score_std_clip["good"][self.model.k_run],
                    self.defect_type: self.anomaly_score_std_clip[self.defect_type],
                }
            else:
                local_map = {
                    "good": self.anomaly_score_std_clip["good"],
                    self.defect_type: self.anomaly_score_std_clip[self.defect_type],
                }
                
            self.log.info("---STD+CLIP---")
            self.report_ROC(self.defect_type, "std_clip", local_map)

        if "good" in self.anomaly_score_topk_clip and len(self.anomaly_score_topk_clip) >= 2:
            self.log.info("---TOPK+CLIP---")
            topk_metrics = None
            if is_multi_seed:
                topk_metrics = self.anomaly_score_topk_clip["good"][self.model.k_run]
            else:
                topk_metrics = self.anomaly_score_topk_clip["good"]

            for topk_name in topk_metrics:
                if is_multi_seed:
                    local_map = {
                        "good": self.anomaly_score_topk_clip["good"][self.model.k_run][topk_name],
                        self.defect_type: self.anomaly_score_topk_clip[self.defect_type][topk_name],
                    }
                else:
                    local_map = {
                        "good": self.anomaly_score_topk_clip["good"][topk_name],
                        self.defect_type: self.anomaly_score_topk_clip[self.defect_type][topk_name],
                    }
                self.log.info(topk_name + " {")
                self.report_ROC(self.defect_type, f"{topk_name}_clip", local_map)
                self.log.info("}")


        self.log.info("Experiment end")
        
        if is_multi_seed:
            self.model.k_run += 1


            