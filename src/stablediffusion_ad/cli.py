from pathlib import Path
from .util import CoreLog
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../project/
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def main() -> int:
    log = CoreLog("log.txt", flush=True, mode="w")
    try:
        log.info("Program start")
        model = StableDiffusion_AD(log)
        model.configure_ad("config.yaml")

        image_test_batch = [None]  # one None in the batch
        text_prompt_batch = ["a photo of mike tyson knocking out his opponent"]  # any prompt

        # Pick whatever size you want here
        image_W, image_H = 512, 512

        scores = model.compute_anomaly_scores(
            image_test_batch=image_test_batch,
            image_W=image_W,
            image_H=image_H,
            text_prompt_batch=text_prompt_batch,
            guidance_scale=7.5,
            residualDefinitionType=ResidualDefinitionType.DEFAULT,
            timestep_strategy=TimestepStrategy.DEFAULT,
            num_inference_steps=25
        )

        log.info("Program end")
    except Exception as e:
        log.error(f"Fatal error: {e!r}")
        raise
    finally:
        log.close()

        
    return 0
