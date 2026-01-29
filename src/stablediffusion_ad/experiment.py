import torch
from PIL import Image
import torchvision.transforms as T
from .util import CoreLog
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy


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
        log: CoreLog
    ):
        self.log = log

    def run_experiment(
        self,
        experiment_name: str,
        timestep_strategy: TimestepStrategy,
        num_noise_draws: int,
        residual_definition_type: ResidualDefinitionType
    ):
    