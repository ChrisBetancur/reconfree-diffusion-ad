from enum import Enum, auto
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler, DDPMScheduler, DDIMScheduler
import torch
import yaml
import gc

from .util import CoreLog, MvtecSample
from tqdm.auto import tqdm
from PIL import Image

import inspect
import os
import matplotlib.pyplot as plt
import uuid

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

    def _generate_timestep_batch(self, timestep_strategy, max_timesteps, sample_interval, timestep_percent):
        T = max_timesteps + 1

        if not (0.0 <= timestep_percent <= 1.0):
            msg = f"timestep_percent must be in [0, 1], got {timestep_percent!r}"
            self.log.error(msg)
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

        msg = f"Unknown timestep_strategy: {timestep_strategy!r}"
        self.log.error(msg)
        raise ValueError(msg)


    def _extract_images(self, mvtec_samples: list):
        img_batch = []
        for sample in mvtec_samples:
            img_batch.append(sample.image)

        return img_batch
            
        
    def compute_anomaly_scores(
        self,
        mvtec_samples: MvtecSample, 
        image_W: int, 
        image_H: int,
        cond_prompt_batch: list,
        uncond_prompt_batch: list,
        residualDefinitionType: ResidualDefinitionType,
        timestep_strategy: TimestepStrategy,
        timestep_percent: float,
        total_timesteps: int,
        sample_interval: int,
        guidance_scale: float = 1.0,
        use_cfg: bool = False,
        progress_cb=None, 
        show_progress=True
    )->torch.Tensor:
        '''self.log.info(f"image_W: {image_W}")
        self.log.info(f"image_H: {image_H}")
        self.log.info(f"residualDefinitionType: {residualDefinitionType}")'''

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
        else:
            uncond_embeddings = None

        '''latents = torch.randn(
            (cond_prompt_batch_size, self.pipe.unet.config.in_channels, image_H // 8, image_W // 8),
            generator=self.generator,
            device=self.torch_device,
        )
        latents = latents * self.pipe.scheduler.init_noise_sigma'''

        image_test_batch = self._extract_images(mvtec_samples)
                
        image_tensor = self.pipe.image_processor.preprocess(image_test_batch).to(
            device=self.torch_device, dtype=self.pipe.vae.dtype
        )  # should become (B, 3, H, W)



        with torch.no_grad():
            latent_dist = self.pipe.vae.encode(image_tensor).latent_dist
            # Using latent_dist.sample() injects extra randomness into the “original” latent, so the noise-residual score varies even for the same image and blurs normal vs anomaly separation.
            # Using latent_dist.mean gives a deterministic latent anchor, so residual errors reflect the image content/model fit instead of VAE sampling noise, improving stability and detection.
            latents = latent_dist.mean * self.pipe.vae.config.scaling_factor  # (B, 4, h, w)

        if self.seed != "-1":
            if isinstance(self.seed, list) or len(self.seed) > 1:
                if self.k_run >= len(self.seed):
                    self.log.error(f"Exceeded number of seeds defined in config file (Max number of runs defined {len(self.seed)})")
                self.generator = torch.Generator(device=self.torch_device).manual_seed(self.seed[self.k_run])
            else:
                self.generator = torch.Generator(device=self.torch_device).manual_seed(self.seed)  # Seed generator to create the initial latent noise
        else:
            self.generator = torch.Generator(device=self.torch_device)

        plot_timesteps = []
        plot_values = []

        save_dir = "plots"
        os.makedirs(save_dir, exist_ok=True)

       
        

        '''self.log.info(f"init_noise_sigma={self.pipe.scheduler.init_noise_sigma}")'''

        # CURRENTLY WE WILL USE THE DEFAULT TIMESTEPS, LETS NOT TOUCH IT UNTIL BASELINE WORKS
        # self.pipe.scheduler.set_timesteps(num_inference_steps)
        # max_timesteps = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", 1000)) - 1
        
        anomaly_score_map = {}

        # CURRENTLY ONE K=1 NOISE DRAWS
        B, C, h, w = latents.shape
        topk_ratios = {
                "top5_mean": 0.05,
                "top2_mean": 0.02,
                "top1_mean": 0.01,
                "top0.5_mean": 0.005,
                "top0.1_mean": 0.001,
            }

        anomaly_score_map["mse"] = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        anomaly_score_map["max"] = torch.zeros(B, device=self.torch_device, dtype=torch.float32)

        mean = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        m2 = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        curr_count = torch.zeros(B, device=self.torch_device, dtype=torch.float32)

        anomaly_score_map["var"] = torch.zeros(B, device=self.torch_device, dtype=torch.float32)
        anomaly_score_map["std"] = torch.zeros(B, device=self.torch_device, dtype=torch.float32)

        anomaly_score_map["topk"] = {
            key: torch.zeros(B, device=self.torch_device, dtype=torch.float32)
            for key in topk_ratios
        }

        original_latents = latents.float() # original latents 

        # We only needed the text_encoder (for text_embeddings) and the VAE (to encode images into latents) once.
        # Moving them to CPU frees MPS memory so the UNet (running in FP32 for stability) can fit without OOM.
        # gc + empty_cache release Python references and PyTorch’s cached MPS allocations to reduce fragmentation/peak usage.
        self.pipe.text_encoder.to("cpu")
        self.pipe.vae.to("cpu")
        
        if use_cfg:
            del uncond_input
        del text_input
        del image_tensor, latent_dist
        gc.collect()

        plot_timesteps = []
        per_image_scores = [[] for _ in range(B)]

        # timesteps = self.pipe.scheduler.timesteps
        # iterator = timesteps if not show_progress else tqdm(timesteps)

        '''T = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", total_timesteps))
        
        timesteps = list(range(sample_interval // 2, T, sample_interval))'''

        T = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", total_timesteps))

        timesteps = self._generate_timestep_batch(
            timestep_strategy=timestep_strategy,
            max_timesteps=T - 1,
            sample_interval=sample_interval,
            timestep_percent=timestep_percent
        )

        iterator = tqdm(timesteps, total=len(timesteps), desc="timesteps") if show_progress else timesteps

        for i, t in enumerate(iterator):
            # NOTE: scheduler.timesteps often yields a CPU scalar (sometimes float32, shape=[]) even when latents are on MPS/GPU.
            # Many scheduler/UNet calls expect timesteps as a 1D tensor on the SAME device (and often int64 indices),
            # so we reshape/move/cast it to avoid CPU↔MPS device mismatches and dtype/shape edge cases that can cause errors/NaNs.
            '''if torch.is_tensor(t):
                t_tensor = t.reshape(1).to(device=original_latents.device, dtype=torch.float32)
            else:
                t_tensor = torch.tensor([t], device=original_latents.device, dtype=torch.float32)

            latents = self.pipe.scheduler.add_noise(original_latents, noise, t_tensor)

            latent_model_input = self.pipe.scheduler.scale_model_input(latents, timestep=t_tensor)'''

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

            # predict the noise residual and ensures we dont do backward_propagationa nd optimization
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

            mse_t = residual_sq.mean(dim=1)                # [B]
            curr_residual_max = residual_sq.max(dim=1).values  # [B]

            anomaly_score_map["mse"] += mse_t
            anomaly_score_map["max"] = torch.maximum(anomaly_score_map["max"], curr_residual_max)


            curr_count += 1

            delta = mse_t - mean
            mean += delta / curr_count
            delta2 = mse_t - mean
            m2 += delta * delta2

            anomaly_score_map["var"] = m2 / curr_count
            anomaly_score_map["std"] = torch.sqrt(anomaly_score_map["var"])

            N = residual_sq.shape[1]

            for key, ratio in topk_ratios.items():
                k = max(1, int(N * ratio))
                topk_vals = torch.topk(residual_sq, k=k, dim=1, largest=True).values   # [B, k]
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

        # Should only be used when calibration is done.
        if self.use_calibration_params:
            eps = 1e-12
            m = torch.tensor(self.calibration_params["mse_median_good"], device=anomaly_score_map["mse"].device)
            mad = torch.tensor(self.calibration_params["mse_mad_good"], device=anomaly_score_map["max"].device)

            anomaly_score_map["mse"]= (anomaly_score_map["mse"]- m).abs() / (mad + eps)


        
        flattened_count = 0

        for b in range(B):
            scores = per_image_scores[b]

            # fallback image name
            sample_name = f"image_{b}"
            sample = mvtec_samples[b]

            # try to use a useful identifier if available
            if hasattr(sample, "image_path"):
                sample_name = os.path.splitext(os.path.basename(sample.image_path))[0]
            elif hasattr(sample, "path"):
                sample_name = os.path.splitext(os.path.basename(sample.path))[0]
            elif hasattr(sample, "name"):
                sample_name = str(sample.name)

            flattened = False
            flatten_t = None

            if len(scores) >= 4:
                diffs = [abs(scores[j] - scores[j - 1]) for j in range(1, len(scores))]
                score_range = max(scores) - min(scores)
                eps_flat = max(1e-8, 0.05 * score_range)  # 5% of score range

                # flatten if 3 consecutive small changes
                for j in range(len(diffs) - 2):
                    if diffs[j] < eps_flat and diffs[j + 1] < eps_flat and diffs[j + 2] < eps_flat:
                        flattened = True
                        flatten_t = plot_timesteps[j + 1]
                        break

            '''if flattened:
                flattened_count += 1
                self.log.info(f"[FLATTENED] image={sample_name}, flatten_timestep={flatten_t}")
            else:
                self.log.info(f"[NOT_FLATTENED] image={sample_name}")'''

            # save one plot per image
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(plot_timesteps, scores, marker="o")
            ax.set_xlabel("Diffusion timestep")
            ax.set_ylabel("Residual score (MSE)")
            ax.set_title(f"Residual vs timestep - {sample_name}")
            ax.grid(True)

            if flattened and flatten_t is not None:
                ax.axvline(flatten_t, linestyle="--")
                ax.text(flatten_t, max(scores), f"flatten @ {flatten_t}", fontsize=9)

            plot_path = os.path.join(
                save_dir,
                f"residual_vs_timestep_run{self.k_run}_{sample_name}_{b}_{uuid.uuid4().hex[:8]}.png"
            )
            fig.savefig(plot_path, dpi=200, bbox_inches="tight")
            plt.close(fig)

        # self.log.info(f"Flattened images: {flattened_count}/{B}")




        return anomaly_score_map

