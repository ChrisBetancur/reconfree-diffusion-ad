from diffusers import StableDiffusionPipeline
import torch

model_id = "CompVis/stable-diffusion-v1-4"  # or "stable-diffusion-v1-5/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
).to("cpu")  # or "cpu" but much slower

prompt = "a high-resolution photo of a red fox in the snow"
image = pipe(prompt).images[0]

image.save("fox.png")
