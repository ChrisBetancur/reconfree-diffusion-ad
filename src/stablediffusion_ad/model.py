from enum import Enum, auto
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler, DDPMScheduler, DDIMScheduler
import torch
import yaml
import gc

from .util import CoreLog, MvtecSample
from tqdm.auto import tqdm
from PIL import Image

import inspect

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
    DEFAULT = auto()

class TextPromptSet (Enum):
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
        self.log.info("}")

  
        if self.generator != "-1":
            self.generator = torch.Generator(device=self.torch_device).manual_seed(self.seed)  # Seed generator to create the initial latent noise
        else:
            self.generator = torch.Generator(device=self.torch_device)

    # internal method
    def _generate_timestep_batch(self, timestep_strategy, max_timesteps, num_inference_steps):
        if timestep_strategy == TimestepStrategy.DEFAULT:
            return (
                torch.linspace(max_timesteps, 0, steps=num_inference_steps)
                .round()
                .to(torch.long)
            )

        self.log.error(f"Unknown timestep_strategy: {timestep_strategy!r}")
        raise ValueError(msg)

    def _check_finite(self, name: str, x: torch.Tensor, t=None):
        if not torch.isfinite(x).all():
            bad = x[~torch.isfinite(x)]
            self.log.error(
                f"[NaN/Inf] {name} at t={t} | dtype={x.dtype} device={x.device} "
                f"| min={x.min().item()} max={x.max().item()} "
                f"| bad_count={bad.numel()}"
            )
            raise RuntimeError(f"Non-finite values in {name} at t={t}")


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
        text_prompt_batch: list,
        residualDefinitionType: ResidualDefinitionType,
        timestep_strategy: TimestepStrategy,
        num_inference_steps: int,
        progress_cb=None, 
        show_progress=True
    )->torch.Tensor:
        '''self.log.info(f"image_W: {image_W}")
        self.log.info(f"image_H: {image_H}")
        self.log.info(f"residualDefinitionType: {residualDefinitionType}")'''

        if len(mvtec_samples) != len(text_prompt_batch):
            self.log.error(
                f"Batch Shape Mismatch, mvtec_samples.size={len(mvtec_samples)} "
                f"does not match text_prompt_batch.size={len(text_prompt_batch)}"
            )
            raise RuntimeError(f"Batch Shape Mismatch, mvtec_samples.size={len(mvtec_samples)} does not match text_prompt_batch.size={len(text_prompt_batch)}")
        self.pipe.text_encoder.to(self.torch_device)
        self.pipe.vae.to(self.torch_device)


        text_input = self.pipe.tokenizer(
            text_prompt_batch, 
            padding = self.padding, 
            max_length = self.pipe.tokenizer.model_max_length, 
            truncation = self.truncation, 
            return_tensors = self.return_tensors
        )

        # We disble gradient computation because we are not training, therefore not necessary to use (it will potentially improve efficiency).
        with torch.no_grad():
            # 3D text embedding is located in [0]
            output = self.pipe.text_encoder(text_input.input_ids.to(self.torch_device))
            text_embeddings = output[0]
        
        text_embeddings = text_embeddings.to(dtype=self.pipe.unet.dtype)  # fp16 if UNet is fp16


        max_length = text_input.input_ids.shape[-1]
        

        text_prompt_batch_size = len(text_prompt_batch)

        uncond_input = self.pipe.tokenizer(
            [""] * text_prompt_batch_size, # empty prompts for ALL padding added
            padding = self.padding, 
            max_length = self.pipe.tokenizer.model_max_length, 
            truncation = self.truncation, 
            return_tensors = self.return_tensors
        )

        '''latents = torch.randn(
            (text_prompt_batch_size, self.pipe.unet.config.in_channels, image_H // 8, image_W // 8),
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
            latents = latent_dist.sample() * self.pipe.vae.config.scaling_factor  # (B, 4, h, w)


        '''self.log.info(f"init_noise_sigma={self.pipe.scheduler.init_noise_sigma}")'''

        # CURRENTLY WE WILL USE THE DEFAULT TIMESTEPS, LETS NOT TOUCH IT UNTIL BASELINE WORKS
        self.pipe.scheduler.set_timesteps(num_inference_steps)
        max_timesteps = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", 1000)) - 1
        

        # CURRENTLY ONE K=1 NOISE DRAWS
        B, C, h, w = latents.shape
        anomaly_score_map = torch.zeros(B, device=self.torch_device, dtype=torch.float32)

        original_latents = latents.float() # original latents 

        # We only needed the text_encoder (for text_embeddings) and the VAE (to encode images into latents) once.
        # Moving them to CPU frees MPS memory so the UNet (running in FP32 for stability) can fit without OOM.
        # gc + empty_cache release Python references and PyTorch’s cached MPS allocations to reduce fragmentation/peak usage.
        self.pipe.text_encoder.to("cpu")
        self.pipe.vae.to("cpu")
        

        del text_input, output
        del image_tensor, latent_dist
        gc.collect()

        timesteps = self.pipe.scheduler.timesteps
        iterator = timesteps if not show_progress else tqdm(timesteps)

        for t in iterator:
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
                noise_pred = self.pipe.unet(latent_model_input, t_batch, encoder_hidden_states=text_embeddings).sample
            
            residuals = (noise_pred.float() - noise).detach()

            # Per-sample MSE at timestep t: square the residual (C×H×W per image) and average over all elements,
            # producing one scalar score per image in the batch.
            residual = residuals.pow(2).flatten(1).mean(dim=1)
            anomaly_score_map += residual

            del noise_pred, residuals, latent_model_input, latents, noise

            if progress_cb is not None:
                progress_cb(1)


        anomaly_score_map /= len(self.pipe.scheduler.timesteps)
        return anomaly_score_map





    def test_func(
        self,
        image_test_batch: list, 
        image_W: int, 
        image_H: int,
        text_prompt_batch: list,
        guidance_scale: float, 
        residualDefinitionType: ResidualDefinitionType,
        timestep_strategy: TimestepStrategy,
        num_inference_steps: int
    )->list:
        self.log.info(f"image_W: {image_W}")
        self.log.info(f"image_H: {image_H}")
        self.log.info(f"guidance_scale: {guidance_scale}")
        self.log.info(f"residualDefinitionType: {residualDefinitionType}")

        if len(image_test_batch) != len(text_prompt_batch):
            self.log.error(f"Batch Shape Mismatch, image_test_batch.size={len(image_test_batch)} does not match timestep_batch.size={len(text_prompt_batch)}")
            raise RuntimeError(f"Batch Shape Mismatch, image_test_batch.size={len(image_test_batch)} does not match timestep_batch.size={len(text_prompt_batch)}")

        text_input = self.pipe.tokenizer(
            text_prompt_batch, 
            padding = self.padding, 
            max_length = self.pipe.tokenizer.model_max_length, 
            truncation = self.truncation, 
            return_tensors = self.return_tensors
        )

        # We disble gradient computation because we are not training, therefore not necessary to use (it will potentially improve efficiency).
        with torch.no_grad():
            # 3D text embedding is located in [0]
            output = self.pipe.text_encoder(text_input.input_ids.to(self.torch_device))
            text_embeddings = output[0]

        max_length = text_input.input_ids.shape[-1]

        text_prompt_batch_size = len(text_prompt_batch)

        '''uncond_input = self.pipe.tokenizer(
            [""] * text_prompt_batch_size, # empty prompts for ALL padding added
            padding = self.padding, 
            max_length = self.pipe.tokenizer.model_max_length, 
            truncation = self.truncation, 
            return_tensors = self.return_tensors
        )

        uncond_embeddings = self.pipe.text_encoder(uncond_input.input_ids.to(self.torch_device))[0]

        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])'''

        

        latents = torch.randn(
            (text_prompt_batch_size, self.pipe.unet.config.in_channels, image_H // 8, image_W // 8),
            generator=self.generator,
            device=self.torch_device,
        )
        latents = latents * self.pipe.scheduler.init_noise_sigma


        self.log.info(f"init_noise_sigma={self.pipe.scheduler.init_noise_sigma}")

        '''self.pipe.scheduler.set_timesteps(25) # working

        # 
        self.pipe.scheduler.set_timesteps(25, device=self.torch_device)
        num_train = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", 1000))
        max_timesteps = num_train - 1
        timestep_batch = torch.linspace(num_train - 1, 0, steps=25).round().to(torch.long).tolist()
        '''

        self.pipe.scheduler.set_timesteps(num_inference_steps)
        max_timesteps = int(getattr(self.pipe.scheduler.config, "num_train_timesteps", 1000)) - 1
        # self.pipe.scheduler.timesteps = self._generate_timestep_batch(timestep_strategy, max_timesteps, num_inference_steps)



        for t in tqdm(self.pipe.scheduler.timesteps):
            # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
            #latent_model_input = torch.cat([latents] * 2) # If we use CFG then we will have double amount of embedding for each prompt.
            # If we dont use CFG then comment out this code.

            latent_model_input = self.pipe.scheduler.scale_model_input(latents, timestep=t)

            # predict the noise residual
            with torch.no_grad():
                noise_pred = self.pipe.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

            # perform guidance
            '''noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)'''

            # compute the previous noisy sample x_t -> x_t-1
            latents = self.pipe.scheduler.step(noise_pred, t, latents).prev_sample
        



        # JUST FOR TESTING
        latents = latents / 0.18215

        with torch.no_grad():
            image = self.pipe.vae.decode(latents).sample   # (B, C, H, W)

        image = (image / 2 + 0.5).clamp(0, 1)              # still (B, C, H, W)

        # Convert to (B, H, W, C)
        image = (image.permute(0, 2, 3, 1) * 255).to(torch.uint8).cpu().numpy()

        for i in range(image.shape[0]):
            Image.fromarray(image[i]).show()



