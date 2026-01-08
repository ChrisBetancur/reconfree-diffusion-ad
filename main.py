# pip install -U diffusers transformers accelerate safetensors torch pillow

import torch
from diffusers import AutoencoderKL, UNet2DConditionModel, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
from typing import Optional


@torch.no_grad()
def sd15_eps_only_txt2img(
    prompt: str,
    negative_prompt: str = "",
    model_id: str = "jyoung105/stable-diffusion-v1-5",  # SD1.5 epsilon-pred config :contentReference[oaicite:1]{index=1}
    height: int = 512,
    width: int = 512,
    steps: int = 30,
    cfg: float = 7.5,
    seed: int = 0,
    device: Optional[str] = None,
):
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError("height/width must be divisible by 8.")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device)
    scheduler = PNDMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # STRICT epsilon-only gate:
    pred_type = getattr(scheduler.config, "prediction_type", None)
    if pred_type != "epsilon":
        raise RuntimeError(
            f"This checkpoint/scheduler is not epsilon-prediction (prediction_type={pred_type}). "
            f"Pick an epsilon model (e.g., SD1.5) or change checkpoints."
        )

    scheduler.set_timesteps(steps, device=device)

    def encode(text: str):
        ids = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids.to(device)
        return text_encoder(ids).last_hidden_state

    cond = encode(prompt)
    uncond = encode(negative_prompt)
    text_embeds = torch.cat([uncond, cond], dim=0)

    g = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, unet.config.in_channels, height // 8, width // 8),
        generator=g,
        device=device,
        dtype=dtype,
    )
    
    latents = latents * getattr(scheduler, "init_noise_sigma", 1.0)

    for t in scheduler.timesteps:
        latent_in = torch.cat([latents, latents], dim=0)
        if hasattr(scheduler, "scale_model_input"):
            latent_in = scheduler.scale_model_input(latent_in, t)

        eps = unet(latent_in, t, encoder_hidden_states=text_embeds).sample
        eps_u, eps_c = eps.chunk(2)
        eps = eps_u + cfg * (eps_c - eps_u)

        latents = scheduler.step(eps, t, latents).prev_sample

    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    latents = latents / scaling_factor

    img = vae.decode(latents).sample
    img = (img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    img = (img * 255).round().astype("uint8")
    return Image.fromarray(img)


if __name__ == "__main__":
    im = sd15_eps_only_txt2img(
        prompt="",
        negative_prompt="blurry, low quality",
        steps=30,
        cfg=7.5,
        seed=42,
    )
    im.save("out.png")
    print("Saved out.png")
