import torch
from PIL import Image
import torchvision.transforms as T
from .util import CoreLog, get_anomaly_imgs, MvtecSample, compute_median_mad
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy, TextPromptSet
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import math
import csv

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


def compute_seperation_perf(self, y_true, y_score):
    auc = roc_auc_score(y_true, y_score)
    auc_inv = roc_auc_score(y_true, -y_score)
    best = max(auc, auc_inv)

    return best

    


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

        self.roc_auc_score_hist = {}



        self.class_name = class_name
        self.calibration_params = {}
        self.cached_good_scores = None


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

        self.is_calibrated = cfg["baseline_configs"]["calibration"]

        self.batch_size = len(self.mvtec_samples)

        self.model.k_run = 0



        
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
        self.log.info(f"    is_calibrated: {self.is_calibrated}")
        self.log.info("}")

        # SHOULD RUN ONLY ONCE
        if self.is_calibrated and (
            len(self.calibration_params) == 0
            or self.calibration_params.get("name_good") != self.class_name
        ):
                
            
            self.calibration_params["name_good"] = self.class_name
            self.calibration_params["samples_good"] = get_anomaly_imgs(self.class_name, "calibration", self.limiter)

            self.log.info("Calibrating model...")

            text_prompt_batch = []
            
            if self.text_prompt_set == "empty":
                text_prompt_batch = [""] * len(self.calibration_params["samples_good"])

            anomaly_score_map = self._generate_anomaly_score_map(
                samples = self.calibration_params["samples_good"],
                text_prompt_batch = text_prompt_batch,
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

            if "topk" in self.calibration_params:
                self.log.info("    topk:")
                for topk_name, params in self.calibration_params["topk"].items():
                    self.log.info(f"        {topk_name}:")
                    self.log.info(f"            median_good: {params['median_good']:.6e}")
                    self.log.info(f"            mad_good: {params['mad_good']:.6e}")
                    self.log.info(f"            n_good: {params['n_good']}")

            self.model.setup_calibration_params(self.calibration_params)



    def report_ROC(self, defect_type, metric_name, anomaly_score):
        y_true = []
        y_score = []

        for k, v in anomaly_score.items():
            label = 0 if k == "good" else 1
            for t in v:
                y_true.append(label)
                y_score.append(t.detach().cpu().item())

        roc_auc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        self.log.info(f"ROC-AUC: {roc_auc:.4f}")
        self.log.info(f"AP: {ap:.4f}")

        if defect_type not in self.roc_auc_score_hist:
            self.roc_auc_score_hist[defect_type] = {}

        if metric_name not in self.roc_auc_score_hist[defect_type]:
            self.roc_auc_score_hist[defect_type][metric_name] = []

        self.roc_auc_score_hist[defect_type][metric_name].append(roc_auc)

        return y_true, y_score


    def calibrate_scores(self, scores, metric_name):
        if not self.is_calibrated:
            return scores

        if f"{metric_name}_median_good" not in self.calibration_params or f"{metric_name}_mad_good" not in self.calibration_params:
            raise RuntimeError("Calibration params are missing. Run calibration first.")

        median_good = float(self.calibration_params[f"{metric_name}_median_good"])
        mad_good = float(self.calibration_params[f"{metric_name}_mad_good"])

        if mad_good <= 0:
            raise ValueError(f"Invalid mad_good={mad_good}. Must be > 0.")

        calibrated = []
        for s in scores:
            if not torch.is_tensor(s):
                raise TypeError("All scores must be torch.Tensor")
            x = s.detach().float().cpu()
            x = (x - median_good) / mad_good
            calibrated.append(x)

        return calibrated

    # ONLY FOR TOPK METRICS
    def calibrate_topk_scores(self, scores, topk_name):
        if not self.is_calibrated:
            return scores

        if "topk" not in self.calibration_params or topk_name not in self.calibration_params["topk"]:
            raise RuntimeError(f"Top-k calibration params missing for '{topk_name}'.")

        median_good = float(self.calibration_params["topk"][topk_name]["median_good"])
        mad_good = float(self.calibration_params["topk"][topk_name]["mad_good"])

        if mad_good <= 0:
            raise ValueError(f"Invalid mad_good={mad_good} for topk '{topk_name}'. Must be > 0.")

        calibrated = []
        for s in scores:
            if not torch.is_tensor(s):
                raise TypeError("All scores must be torch.Tensor")
            x = s.detach().float().cpu()
            x = (x - median_good) / mad_good
            calibrated.append(x)

        return calibrated

    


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

            var = float(arr.var(ddof=1))   # sample variance
            std = float(arr.std(ddof=1))   # sample std
            self.log.info(f"[{group_name}] n={n} std={std:.6g} var={var:.6g}")
            return {"n": n, "std": std, "var": var}

        def _log_distribution_stats(y_true, y_score):
            y_true_np = np.asarray(y_true, dtype=np.int32)
            y_score_np = np.asarray(y_score, dtype=np.float64)

            good_scores = y_score_np[y_true_np == 0]
            defect_scores = y_score_np[y_true_np == 1]

            all_stats = _log_var_std("all", y_score_np)
            good_stats = _log_var_std("good", good_scores)
            defect_stats = _log_var_std("defect", defect_scores)

        def _evaluate_score_family(name, score_map):

            self.log.info(f"---{name}---")

            _validate_score_map(name, score_map)
            y_true, y_score = self.report_ROC("overall", name, score_map)
            _log_distribution_stats(y_true, y_score)

        score_families = [
            ("MSE", self.anomaly_score_mse),
            ("MAX", self.anomaly_score_max),
            ("TOP-K", self.anomaly_score_topk),
            ("VAR", self.anomaly_score_var),
            ("STD", self.anomaly_score_std)
        ]

        for name, score_map in score_families:
            if name == "TOP-K":
                self.log.info("---TOP-K---")
                for topk_name in self.anomaly_score_topk["good"]:
                    topk_map = {}
                    for defect_name, defect_topk_map in self.anomaly_score_topk.items():
                        topk_map[defect_name] = defect_topk_map[topk_name]
                    self.log.info(topk_name + " {")
                    y_true, y_score = self.report_ROC("overall", topk_name, topk_map)
                    _log_distribution_stats(y_true, y_score)
                    self.log.info("}")

            else:
                _evaluate_score_family(name, score_map)

        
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
        samples, text_prompt_batch, micro_batch_size):


        if micro_batch_size == -1:      
            anomaly_score_map = self.model.compute_anomaly_scores(
                mvtec_samples=samples,
                image_W=self.image_W,
                image_H=self.image_H,
                text_prompt_batch=text_prompt_batch,
                residualDefinitionType=self.residual_definition_type,
                timestep_strategy=self.timestep_strategy,
                total_timesteps = self.total_timesteps,
                sample_interval = self.sample_interval
            )
        else:
            anomaly_score_map = {"mse": [], "max": [], "topk": {}, "var": [], "std": []}
            
            '''n = len(samples)
            steps_per_sample = math.ceil(self.total_timesteps / self.sample_interval)
            total = n * steps_per_sample'''

            n = len(samples)
            num_chunks = math.ceil(n / micro_batch_size)
            steps_per_chunk = len(range(self.sample_interval // 2, self.total_timesteps, self.sample_interval))
            total = num_chunks * steps_per_chunk

            with tqdm(total=total, desc="Experiment", unit="step") as pbar:
                for i in range(0, len(samples), micro_batch_size):
                    sample_chunk = samples[i:i+micro_batch_size]
                    prompt_chunk = text_prompt_batch[i:i+micro_batch_size]

                    def cb(k=1):
                        pbar.update(k)

                    scores = self.model.compute_anomaly_scores(
                        mvtec_samples=sample_chunk,
                        image_W=self.image_W,
                        image_H=self.image_H,
                        text_prompt_batch=prompt_chunk,
                        residualDefinitionType=self.residual_definition_type,
                        timestep_strategy=self.timestep_strategy,
                        total_timesteps=self.total_timesteps,
                        sample_interval=self.sample_interval,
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


                    del scores

        return anomaly_score_map


    def run_experiment(self, micro_batch_size = -1):
        if len(self.model.seed) <= 1 or self.defect_type == "good":
            self.log.info("Experiment Start")
        else:
            self.log.info(f"Experiment Start - Run {self.model.k_run + 1}/{len(self.model.seed)}")


        raw_anomaly_score_map = self._generate_anomaly_score_map(
            samples = self.mvtec_samples,
            text_prompt_batch = self.text_prompt_batch,
            micro_batch_size = micro_batch_size
        )

        anomaly_score_map = {}

        if self.is_calibrated:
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

            exit(1)

        if self.defect_type != "calibration":
            if self.defect_type != "good":
                self.log.info("---Anomaly Scores---")

            if len(self.model.seed) > 1 and self.defect_type == "good":
                if self.model.k_run == 0:
                    self.anomaly_score_mse[self.defect_type] = []
                    self.anomaly_score_max[self.defect_type] = []
                    self.anomaly_score_topk[self.defect_type] = []
                    self.anomaly_score_var[self.defect_type] = []
                    self.anomaly_score_std[self.defect_type] = []

                self.anomaly_score_mse[self.defect_type].append(raw_anomaly_score_map["mse"])
                self.anomaly_score_max[self.defect_type].append(raw_anomaly_score_map["max"])
                self.anomaly_score_topk[self.defect_type].append(raw_anomaly_score_map["topk"])
                self.anomaly_score_var[self.defect_type].append(raw_anomaly_score_map["var"])
                self.anomaly_score_std[self.defect_type].append(raw_anomaly_score_map["std"])
            else:
                self.anomaly_score_mse[self.defect_type] = raw_anomaly_score_map["mse"]
                self.anomaly_score_max[self.defect_type] = raw_anomaly_score_map["max"]
                self.anomaly_score_topk[self.defect_type] = raw_anomaly_score_map["topk"]
                self.anomaly_score_var[self.defect_type] = raw_anomaly_score_map["var"]
                self.anomaly_score_std[self.defect_type] = raw_anomaly_score_map["std"]

            '''self.log.info(self.anomaly_score_mse[self.defect_type])
            self.log.info(self.anomaly_score_max[self.defect_type])
            self.log.info(self.anomaly_score_topk[self.defect_type])'''

            if self.defect_type != "good" and len(self.model.seed) > 1:
                if isinstance(self.anomaly_score_mse["good"], list) == False:
                    self.log.error(f"Need to run good for {len(self.model.seed)}")
                    exit(1)

            if "good" in self.anomaly_score_mse and len(self.anomaly_score_mse) >= 2:
                if len(self.model.seed) > 1:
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
                if len(self.model.seed) > 1:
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
                if len(self.model.seed) > 1:
                    topk_metrics = self.anomaly_score_topk["good"][self.model.k_run]
                else:
                    topk_metrics = self.anomaly_score_topk["good"]

                for topk_name in topk_metrics:
                    if len(self.model.seed) > 1:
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
                if len(self.model.seed) > 1:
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
                if len(self.model.seed) > 1:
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

            self.log.info("Experiment end")
        
        if len(self.model.seed) > 1:
            self.model.k_run += 1


            