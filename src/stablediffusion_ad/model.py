from enum import Enum, auto
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler, DDPMScheduler, DDIMScheduler
import clip
import torch
import yaml
import gc

from .util import CoreLog, MvtecSample, normalize
from tqdm.auto import tqdm
from PIL import Image

import inspect
import os
import matplotlib.pyplot as plt
import uuid
import torch.nn.functional as F

'''
        TODO:
        Make it such that I can turn on and off CFG (Investigate if its needed)
        Allow the stable diffusion to do multiple draws (K > 1)
        Determine how we can utilize different timestep strategies
        MUST MAKE IT DEFECTIVE VS NON DEFECTIVE when running the experiments, or figure out a way to make a good experiment
'''

'''

timesteps
guidance_scale
image_test_batch = []
image_size

'''





class ResidualDefinitionType (Enum):
    DEFAULT = auto()

class TimestepStrategy (Enum):
    EXPONENTIAL = auto()
    DEFAULT = auto()

class TextPromptSet (Enum):
    CLASS_SPECIFIC = auto()
    EMPTY = auto()

def generate_timestep_batch(timestep_strategy, max_timesteps, sample_interval, timestep_percent):
    T = max_timesteps + 1

    if not (0.0 <= timestep_percent <= 1.0):
        msg = f"timestep_percent must be in [0, 1], got {timestep_percent!r}"
        raise ValueError(msg)

    cutoff = int(max_timesteps * timestep_percent)

    if timestep_strategy == TimestepStrategy.DEFAULT:
        timesteps = list(range(sample_interval // 2, T, sample_interval))
        return [t for t in timesteps if t <= cutoff]

    if timestep_strategy == TimestepStrategy.EXPONENTIAL:
        num_inference_steps = max(2, T // sample_interval)

        x = torch.linspace(0, 1, steps=num_inference_steps)
        start = 1.0
        end = float(max_timesteps) if max_timesteps > 0 else 1.0

        timesteps = start * (end / start) ** x
        timesteps = timesteps.round().to(torch.long)

        timesteps[0] = 0
        timesteps[-1] = max_timesteps

        timesteps = torch.unique_consecutive(timesteps)
        timesteps = timesteps[timesteps <= cutoff]
        return timesteps.tolist()

class StableDiffusion_AD:
    def __init__(self, log: CoreLog):

        self.log = log

        log.info("===StableDiffusion AD Model Class===")

        self.pipe = None
        self.generator = None

        # Stable Diffusion Configurations
        self.model_id = None
        self.revision = None
        self.torch_dtype = None
        self.torch_device = None
        self.seed = None
        self.padding = None
        self.max_length = None
        self.truncation = None
        self.return_tensors = None

    def configure_ad(self, config_filepath: str) -> None:
        self.log.info("StableDiffusion AD Model Configurations:")
        with open(config_filepath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # model configs
        self.model_id = cfg["model"]["model_id"]
        self.revision = cfg["model"]["revision"]
        dtype_map = {"float16": torch.float16, "float32": torch.float32}
        self.torch_dtype = dtype_map[cfg["model"]["torch_dtype"]]
        self.torch_device = cfg["model"]["torch_device"]
        self.seed = cfg["model"]["seed"]


        # model tokenizer configs
        self.padding = cfg["model_tokenizer"]["padding"]
        self.max_length = cfg["model_tokenizer"]["max_length"]
        self.truncation = cfg["model_tokenizer"]["truncation"]
        self.return_tensors = cfg["model_tokenizer"]["return_tensors"]

        self.log.info("StableDiffusion AD Model Configurations {")

        self.log.info("model:")
        self.log.info(f"    model_id: {self.pipe}")
        self.log.info(f"    revision: {self.revision}")
        self.log.info(f"    torch_dtype: {self.torch_dtype}")
        self.log.info(f"    torch_device: {self.torch_device}")
        self.log.info(f"    seed: {self.seed}")


        self.log.info("model_tokenizer:")
        self.log.info(f"    padding: {self.padding}")
        self.log.info(f"    max_length: {self.max_length}")
        self.log.info(f"    truncation: {self.truncation}")
        self.log.info(f"    return_tensors: {self.return_tensors}")
        self.log.info("}")


        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            revision = self.revision,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        ).to(self.torch_device)

        # Only the unet with be fp32
        self.pipe.unet.to(dtype=torch.float32)



        # NOT A CLUE WHAT THIS DOES BUT IT MIGHT HELP WITH SPEED
        self.pipe.enable_attention_slicing()
        self.pipe.enable_vae_slicing()

        # CURRENT SCHEDULER IS NOT WORKING FOR CUSTOMIZED TIMESTEPS, MAYBE THIS WORKS?
        # NEED TO RESEARCH THIS SCHEDULER and why latents = latents * self.pipe.scheduler.init_noise_sigma is used

        self.pipe.scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config) # EulerDiscreteScheduler.from_config(self.pipe.scheduler.config)  

        
        # --- prediction type logging (epsilon vs v) ---
        pred_type = getattr(getattr(self.pipe, "scheduler", None), "config", None)
        pred_type = getattr(pred_type, "prediction_type", None)

        self.log.info("scheduler_prediction:")
        self.log.info(f"    scheduler_class: {self.pipe.scheduler.__class__.__name__}")
        self.log.info(f"    prediction_type: {pred_type}")  # usually 'epsilon' or 'v_prediction'
        self.log.info(f"    num_train_timesteps: {getattr(self.pipe.scheduler.config, 'num_train_timesteps', None)}")
        self.log.info(f"    beta_schedule: {getattr(self.pipe.scheduler.config, 'beta_schedule', None)}")
        self.log.info(f"    steps_offset: {getattr(self.pipe.scheduler.config, 'steps_offset', None)}")

        self.k_run = 0

        self.use_calibration_params = False

    def setup_calibration_params(self, calibration_params: dict):
        self.calibration_params = calibration_params
        self.use_calibration_params = True



    def _extract_images(self, mvtec_samples: list):
        img_batch = []
        for sample in mvtec_samples:
            img_batch.append(sample.image)

        return img_batch

    def set_patching(
        self,
        enabled: bool,
        patch_size: int | None = None,
        patch_stride: int | None = None,
        aggregation: str = "mean",
    ) -> None:
        self.patching_enabled = enabled

        if not enabled:
            self.patch_size = None
            self.patch_stride = None
            self.patch_aggregation = "mean"
            return

        if patch_size is None or patch_stride is None:
            raise ValueError("patch_size and patch_stride must be provided when patching is enabled")

        if patch_size <= 0 or patch_stride <= 0:
            raise ValueError("patch_size and patch_stride must be > 0")

        if aggregation not in {"mean", "max"}:
            raise ValueError("aggregation must be one of {'mean', 'max'}")

        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.patch_aggregation = aggregation

    def _setup_generator(self) -> None:
        if self.seed != "-1":
            if isinstance(self.seed, list):
                if self.k_run >= len(self.seed):
                    raise RuntimeError(
                        f"Exceeded number of seeds defined in config file "
                        f"(Max number of runs defined {len(self.seed)})"
                    )
                curr_seed = self.seed[self.k_run]
                self.generator = torch.Generator(device=self.torch_device).manual_seed(curr_seed)
            else:
                self.generator = torch.Generator(device=self.torch_device).manual_seed(self.seed)
        else:
            self.generator = torch.Generator(device=self.torch_device)

    def _encode_text_prompts(
        self,
        cond_prompt_batch: list,
        uncond_prompt_batch: list,
        use_cfg: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.pipe.text_encoder.to(self.torch_device)

        text_input = self.pipe.tokenizer(
            cond_prompt_batch,
            padding=self.padding,
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=self.truncation,
            return_tensors=self.return_tensors,
        )

        with torch.no_grad():
            cond_embeddings = self.pipe.text_encoder(
                text_input.input_ids.to(self.torch_device)
            )[0]

        cond_embeddings = cond_embeddings.to(dtype=self.pipe.unet.dtype)

        if use_cfg:
            uncond_input = self.pipe.tokenizer(
                uncond_prompt_batch,
                padding=self.padding,
                max_length=self.pipe.tokenizer.model_max_length,
                truncation=self.truncation,
                return_tensors=self.return_tensors,
            )

            with torch.no_grad():
                uncond_embeddings = self.pipe.text_encoder(
                    uncond_input.input_ids.to(self.torch_device)
                )[0]

            uncond_embeddings = uncond_embeddings.to(dtype=self.pipe.unet.dtype)
            del uncond_input
        else:
            uncond_embeddings = None

        del text_input
        return cond_embeddings, uncond_embeddings

    def _encode_images_to_latents(self, mvtec_samples: list) -> torch.Tensor:
        self.pipe.vae.to(self.torch_device)

        image_test_batch = self._extract_images(mvtec_samples)
        image_tensor = self.pipe.image_processor.preprocess(image_test_batch).to(
            device=self.torch_device,
            dtype=self.pipe.vae.dtype,
        )

        with torch.no_grad():
            latent_dist = self.pipe.vae.encode(image_tensor).latent_dist
            latents = latent_dist.mean * self.pipe.vae.config.scaling_factor

        del image_tensor, latent_dist
        return latents

    def _move_text_encoder_and_vae_off_device(self) -> None:
        self.pipe.text_encoder.to("cpu")
        self.pipe.vae.to("cpu")
        gc.collect()

    def _compute_clip_scores(
        self,
        mvtec_samples: list,
        clip_model=None,
        clip_preprocess=None,
    ) -> torch.Tensor | None:
        if not self.use_calibration_params:
            return None

        if self.calibration_params.get("membank_good") is None:
            return None

        if clip_model is None or clip_preprocess is None:
            return None

        with torch.no_grad():
            clip_feats = clip_model.encode_image(
                torch.stack([clip_preprocess(s.image) for s in mvtec_samples]).to(self.torch_device)
            )
            clip_feats = F.normalize(clip_feats.float(), dim=-1)
            bank = F.normalize(
                self.calibration_params["membank_good"].float(),
                dim=-1,
            ).to(self.torch_device)
            sims = clip_feats @ bank.T
            clip_scores = 1.0 - sims.max(dim=1).values

        return clip_scores

    def _initialize_score_map(self, batch_size: int) -> tuple[dict, dict]:
        topk_ratios = {
            "top5_mean": 0.05,
            "top2_mean": 0.02,
            "top1_mean": 0.01,
            "top0.5_mean": 0.005,
            "top0.1_mean": 0.001,
        }

        anomaly_score_map = {
            "mse": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "mse_clip": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "max": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "max_clip": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "var": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "var_clip": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "std": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "std_clip": torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32),
            "topk": {
                key: torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32)
                for key in topk_ratios
            },
            "topk_clip": {
                key: torch.zeros(batch_size, device=self.torch_device, dtype=torch.float32)
                for key in topk_ratios
            },
        }
        return anomaly_score_map, topk_ratios

    def _extract_patches(
        self, latents: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        B, C, H, W = latents.shape
        ps, st = self.patch_size, self.patch_stride

        # Validate that the patch / stride combo produces at least one patch
        n_h = (H - ps) // st + 1
        n_w = (W - ps) // st + 1
        if n_h <= 0 or n_w <= 0:
            raise ValueError(
                f"patch_size={ps} is larger than latent spatial dims ({H}×{W}). "
            )

        # unfold spatial dims → [B, C, n_h, n_w, ps, ps]
        patches = latents.unfold(2, ps, st).unfold(3, ps, st)

        # reorder to [B, n_h, n_w, C, ps, ps] then flatten patches into batch dim
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.reshape(B * n_h * n_w, C, ps, ps)

        return patches, (B, n_h, n_w)


    def _aggregate_patch_scores(
        self,
        patch_scores: torch.Tensor,   # [B * N_patches]  or  [B * N_patches, ...]
        B: int,
        n_patches: int,
    ) -> torch.Tensor:
        if patch_scores.ndim == 1:
            scores = patch_scores.view(B, n_patches)   # [B, N_patches]

            if self.patch_aggregation == "max":
                return scores.max(dim=1).values
            elif self.patch_aggregation == "mean":
                return scores.mean(dim=1)
            else:
                self.log.error(
                    f"Invalid patch_aggregation type for 1D patch_scores: {self.patch_aggregation}"
                )
                raise ValueError(
                    f"Invalid patch_aggregation type for 1D patch_scores: {self.patch_aggregation}"
                )

        # 2-D case (e.g. top-k values)
        scores = patch_scores.reshape(B, n_patches, -1)   # [B, N, K]

        if self.patch_aggregation == "mean":
            return scores.mean(dim=(1, 2))
        elif self.patch_aggregation == "max":
            return scores.max(dim=1).values.mean(dim=1)
        else:
            self.log.error(
                f"Invalid patch_aggregation type: {self.patch_aggregation}"
            )
            raise ValueError(
                f"Invalid patch_aggregation type: {self.patch_aggregation}"
            )

    def compute_anomaly_scores(
        self,
        mvtec_samples: MvtecSample,
        cond_prompt_batch: list,
        uncond_prompt_batch: list,
        timestep_strategy: TimestepStrategy,
        timestep_percent: float,
        total_timesteps: int,
        sample_interval: int,
        guidance_scale: float = 1.0,
        use_cfg: bool = False,
        clip_model=None,
        clip_preprocess=None,
        progress_cb=None, 
        show_progress=True
    )->torch.Tensor:

        if len(mvtec_samples) != len(cond_prompt_batch):
            self.log.error(
                f"Batch Shape Mismatch, mvtec_samples.size={len(mvtec_samples)} "
                f"does not match cond_prompt_batch.size={len(cond_prompt_batch)}"
            )
            raise RuntimeError(f"Batch Shape Mismatch, mvtec_samples.size={len(mvtec_samples)} does not match cond_prompt_batch.size={len(cond_prompt_batch)}")
        
        if use_cfg and len(mvtec_samples) != len(uncond_prompt_batch):
            self.log.error(
                f"Batch Shape Mismatch, mvtec_samples.size={len(mvtec_samples)} "
                f"does not match uncond_prompt_batch.size={len(uncond_prompt_batch)}"
            )
            raise RuntimeError(f"Batch Shape Mismatch for uncond_prompt_batch")
        


        self.pipe.text_encoder.to(self.torch_device)
        self.pipe.vae.to(self.torch_device)


        cond_embeddings, uncond_embeddings = self._encode_text_prompts(
            cond_prompt_batch,
            uncond_prompt_batch,
            use_cfg=use_cfg,
        )
        # image_test_batch = self._extract_images(mvtec_samples)

        self._setup_generator()

        plot_timesteps = []
        plot_values = []

        save_dir = "plots"
        os.makedirs(save_dir, exist_ok=True)

        # CURRENTLY ONE K=1 NOISE DRAWS
        latents = self._encode_images_to_latents(mvtec_samples)
        B, C, h, w = latents.shape

        anomaly_score_map, topk_ratios = self._initialize_score_map(B)


        mean = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        m2 = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        curr_count = torch.zeros(B, device=self.torch_device, dtype=torch.float32)

        original_latents = latents.float() # original latents 

        # We only needed the text_encoder (for text_embeddings) and the VAE (to encode images into latents) once.
        # Moving them to CPU frees MPS memory so the UNet (running in FP32 for stability) can fit without OOM.
        # gc + empty_cache release Python references and PyTorch’s cached MPS allocations to reduce fragmentation/peak usage.
        self.pipe.text_encoder.to("cpu")
        self.pipe.vae.to("cpu")
        

        anomaly_score_map["clip"] = self._compute_clip_scores(mvtec_samples, clip_model, clip_preprocess)

        plot_timesteps = []
        per_image_scores = [[] for _ in range(B)]


        T = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", total_timesteps))

        timesteps = generate_timestep_batch(
            timestep_strategy=timestep_strategy,
            max_timesteps=T - 1,
            sample_interval=sample_interval,
            timestep_percent=timestep_percent
        )

        iterator = tqdm(timesteps, total=len(timesteps), desc="timesteps") if show_progress else timesteps

        self._move_text_encoder_and_vae_off_device()

        for i, t in enumerate(iterator):
            # NOTE: scheduler.timesteps often yields a CPU scalar (sometimes float32, shape=[]) even when latents are on MPS/GPU.
            # Many scheduler/UNet calls expect timesteps as a 1D tensor on the SAME device (and often int64 indices),
            # so we reshape/move/cast it to avoid CPU↔MPS device mismatches and dtype/shape edge cases that can cause errors/NaNs.
            if torch.is_tensor(t):
                t = t.to(device=self.torch_device, dtype=torch.long)
                if t.ndim == 0:
                    t = t.view(1)  # shape (1,)
                else:
                    t = t.view(-1)[:1]  # keep one value
            else:
                t = torch.tensor([t], device=self.torch_device, dtype=torch.long)
            

            t_batch = t.expand(B)  # shape (B,)

            noise = torch.randn((B, C, h, w), device=self.torch_device, dtype=torch.float32, generator=self.generator)

            latents = self.pipe.scheduler.add_noise(original_latents, noise, t_batch)
            latent_model_input = self.pipe.scheduler.scale_model_input(latents, t_batch)

            # predict the noise residual and ensures we dont do backward_propagationa and optimization
            with torch.inference_mode():
                if use_cfg:
                    latent_model_input_cfg = torch.cat([latent_model_input, latent_model_input], dim=0)
                    t_batch_cfg = torch.cat([t_batch, t_batch], dim=0)
                    text_embeddings_cfg = torch.cat([uncond_embeddings, cond_embeddings], dim=0)

                    noise_pred_all = self.pipe.unet(
                        latent_model_input_cfg,
                        t_batch_cfg,
                        encoder_hidden_states=text_embeddings_cfg
                    ).sample

                    noise_pred_uncond, noise_pred_cond = noise_pred_all.chunk(2, dim=0)

                    if i == 0:
                        pred_gap = (noise_pred_cond - noise_pred_uncond).abs().mean().item()
                        pred_mag_uncond = noise_pred_uncond.abs().mean().item()
                        pred_mag_cond = noise_pred_cond.abs().mean().item()
                        pred_gap_ratio = pred_gap / (pred_mag_cond + 1e-12)

                        self.log.info(
                            f"pred_gap={pred_gap:.8f}, "
                            f"pred_mag_uncond={pred_mag_uncond:.8f}, "
                            f"pred_mag_cond={pred_mag_cond:.8f}, "
                            f"pred_gap_ratio={pred_gap_ratio:.6f}, "
                            f"guidance_scale={guidance_scale}"
                        )

                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = self.pipe.unet(
                        latent_model_input,
                        t_batch,
                        encoder_hidden_states=cond_embeddings
                    ).sample
            
            residuals = (noise_pred.float() - noise).detach()

            # Per-sample MSE at timestep t: square the residual (C×H×W per image) and average over all elements,
            # producing one scalar score per image in the batch.
            residual_sq = residuals.pow(2).flatten(1)      # [B, C*H*W]

            residual_sq_map = residuals.pow(2)   # [B, C, H, W]

            if self.patching_enabled:
                patch_maps, (B0, n_h, n_w) = self._extract_patches(residual_sq_map)
                n_patches = n_h * n_w

                patch_scores = patch_maps.flatten(1).mean(dim=1).view(B0, n_patches)
                mse_t = self._aggregate_patch_scores(patch_scores.reshape(-1), B0, n_patches)

                patch_peak = patch_maps.flatten(1).max(dim=1).values
                curr_residual_max = self._aggregate_patch_scores(patch_peak, B0, n_patches)

                var_t = patch_scores.var(dim=1, unbiased=False)
                std_t = torch.sqrt(var_t + 1e-12)


            else:
                residual_sq = residual_sq_map.flatten(1)
                mse_t = residual_sq.mean(dim=1)
                curr_residual_max = residual_sq.max(dim=1).values
                curr_count += 1

                delta = mse_t - mean
                mean += delta / curr_count
                delta2 = mse_t - mean
                m2 += delta * delta2

                anomaly_score_map["var"] = m2 / curr_count
                anomaly_score_map["std"] = torch.sqrt(anomaly_score_map["var"])

            anomaly_score_map["mse"] += mse_t
            anomaly_score_map["max"] = torch.maximum(anomaly_score_map["max"], curr_residual_max)




            if self.patching_enabled:
                anomaly_score_map["var"] += var_t
                anomaly_score_map["std"] += std_t

            N = residual_sq.shape[1]

            for key, ratio in topk_ratios.items():
                if self.patching_enabled:
                    k = max(1, min(n_patches, int(n_patches * ratio)))
                    patch_scores = patch_maps.flatten(1).mean(dim=1)
                    patch_scores = patch_scores.view(B0, n_patches)
                    topk_vals = torch.topk(patch_scores, k=k, dim=1, largest=True).values
                else:
                    k = max(1, int(N * ratio))
                    topk_vals = torch.topk(residual_sq, k=k, dim=1, largest=True).values

                topk_mean = topk_vals.mean(dim=1)                                       # [B]
                anomaly_score_map["topk"][key] += topk_mean

            t_scalar = int(t[0].item())
            plot_timesteps.append(t_scalar)
            mse_cpu = mse_t.detach().cpu().tolist()
            for b in range(B):
                per_image_scores[b].append(float(mse_cpu[b]))


            del noise_pred, residuals, latent_model_input, latents, noise

            if progress_cb is not None:
                progress_cb(1)


        anomaly_score_map["mse"] /= len(timesteps)
        if self.patching_enabled:
            anomaly_score_map["var"] /= len(timesteps)
            anomaly_score_map["std"] /= len(timesteps)

        if anomaly_score_map["clip"] is not None and "clip_median_good" in self.calibration_params:
            def _robust_norm(tensor, key):
                median = self.calibration_params[f"{key}_median_good"]
                mad    = self.calibration_params[f"{key}_mad_good"]
                z = (tensor - median) / (mad + 1e-8)
                return torch.tanh(z / 3.0)

            clip_norm = _robust_norm(anomaly_score_map["clip"], "clip")

            anomaly_score_map["mse_clip"] = 0.5 * _robust_norm(anomaly_score_map["mse"], "mse") + 0.5 * clip_norm
            anomaly_score_map["max_clip"] = 0.5 * _robust_norm(anomaly_score_map["max"], "max") + 0.5 * clip_norm
            anomaly_score_map["var_clip"] = 0.5 * _robust_norm(anomaly_score_map["var"], "var") + 0.5 * clip_norm
            anomaly_score_map["std_clip"] = 0.5 * _robust_norm(anomaly_score_map["std"], "std") + 0.5 * clip_norm

            anomaly_score_map["topk_clip"] = {
                key: 0.5 * torch.tanh(
                    (anomaly_score_map["topk"][key] - self.calibration_params["topk"][key]["median_good"])
                    / (self.calibration_params["topk"][key]["mad_good"] + 1e-8)
                    / 3.0
                ) + 0.5 * clip_norm
                for key in topk_ratios
            }



        return anomaly_score_map


