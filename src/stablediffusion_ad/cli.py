from pathlib import Path
from .util import CoreLog, get_imgs
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy
from .experiment import Experiment
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../project/
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def main() -> int:
    log = CoreLog("log.txt", flush=True, mode="w")
    try:
        log.info("Program start")
        
        '''model = StableDiffusion_AD(log)
        model.configure_ad("config.yaml")

        image_test_batch = get_imgs("bottle", "broken_large", 3)  # one None in the batch
        # print(image_test_batch)


        text_prompt_batch = ["", 
        "", 
        ""]

        # Pick whatever size you want here
        image_W, image_H = 512, 512

        anomaly_score_map = model.compute_anomaly_scores(
            image_test_batch=image_test_batch,
            image_W=image_W,
            image_H=image_H,
            text_prompt_batch=text_prompt_batch,
            guidance_scale=7.5,
            residualDefinitionType=ResidualDefinitionType.DEFAULT,
            timestep_strategy=TimestepStrategy.DEFAULT,
            num_inference_steps=10
        )

        print("Anomalic: ", anomaly_score_map)

        image_test_batch = get_imgs("bottle", "good", 3)  # one None in the batch
        # print(image_test_batch)


        text_prompt_batch = ["", 
        "", 
        ""]


        # Pick whatever size you want here
        image_W, image_H = 512, 512

        anomaly_score_map = model.compute_anomaly_scores(
            image_test_batch=image_test_batch,
            image_W=image_W,
            image_H=image_H,
            text_prompt_batch=text_prompt_batch,
            guidance_scale=7.5,
            residualDefinitionType=ResidualDefinitionType.DEFAULT,
            timestep_strategy=TimestepStrategy.DEFAULT,
            num_inference_steps=10
        )

        print("Good: ", anomaly_score_map)'''

        '''model.test_func(
            image_test_batch=image_test_batch,
            image_W=image_W,
            image_H=image_H,
            text_prompt_batch=text_prompt_batch,
            guidance_scale=7.5,
            residualDefinitionType=ResidualDefinitionType.DEFAULT,
            timestep_strategy=TimestepStrategy.DEFAULT,
            num_inference_steps=25
        )'''

        exp = Experiment(log, "config.yaml")
        exp.configure_exp("experiments/baseline_exp.yaml")
        exp.run_experiment()


        log.info("Program end")
    except Exception as e:
        log.error(f"Fatal error: {e!r}")
        raise
    finally:
        log.close()

        
    return 0
