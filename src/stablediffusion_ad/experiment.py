import torch
from PIL import Image
import torchvision.transforms as T
from .util import CoreLog, get_anomaly_imgs, MvtecSample
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy, TextPromptSet
import yaml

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
        model_config_filepath: str
    ):
        self.log = log

        self.model = StableDiffusion_AD(self.log)
        self.model.configure_ad(model_config_filepath)


    def configure_exp(self, exp_config_filepath: str) -> None:
        self.log.info("Experiment Configurations:")
        with open(exp_config_filepath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # --- experiment configs (uses [] like your configure_ad) ---
        self.text_prompt_set = cfg["baseline_configs"]["text_prompt_set"]
        

        self.class_name = cfg["baseline_configs"]["image_batch"]["class_name"]
        is_defect = cfg["baseline_configs"]["image_batch"]["is_defect"] # MUST MAKE IT DEFECTIVE VS NON DEFECTIVE
        is_defect = int(is_defect)
        print(is_defect)
        self.image_W = cfg["baseline_configs"]["image_batch"]["image_W"]
        self.image_H = cfg["baseline_configs"]["image_batch"]["image_H"]

        self.batch_size = cfg["baseline_configs"]["batch_size"]

        self.mvtec_samples = get_anomaly_imgs(self.class_name, self.batch_size, is_defect)
        self.batch_size = len(self.mvtec_samples)


        '''if is_defect == "false":
            image_test_batch = get_imgs(self.class_name, "good", self.batch_size)

            for img in image_test_batch:
                self.mvtec_samples.append(MvtecSample(img, 0, "good"))
        else:
            image_test_batch = get_anomaly_imgs(self.class_name, self.batch_size)

            for img in image_test_batch:
                self.mvtec_samples.append(MvtecSample(img, 1, "good")'''

        
        # TEMPORARY USING ONLY EMPTY
        if self.text_prompt_set == "empty":
            self.text_prompt_batch = [""] * self.batch_size
        else:
            self.log.error("Temporary implementation, invalid text_prompt_set type")
            raise TypeError("Temporary implementation, invalid text_prompt_set type")


        self.residual_definition_type = cfg["baseline_configs"]["residual_definition_type"]
        self.timestep_strategy = cfg["baseline_configs"]["timestep_strategy"]
        self.inference_step = cfg["baseline_configs"]["inference_step"]

        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("baseline_configs.batch_size must be a positive int.")
        if not isinstance(self.inference_step, int) or self.inference_step <= 0:
            raise ValueError("baseline_configs.inference_step must be a positive int.")

        # --- logging (mirrors your style) ---
        self.log.info("Experiment Configurations {")
        self.log.info("baseline_configs:")

        self.log.info(f"    text_prompt_set: {self.text_prompt_set}")

        self.log.info("    image_batch:")
        self.log.info(f"        class_name: {self.class_name}")
        self.log.info(f"        is_defect: {is_defect}")

        self.log.info(f"    batch_size: {self.batch_size}")
        self.log.info(f"    residual_definition_type: {self.residual_definition_type}")
        self.log.info(f"    timestep_strategy: {self.timestep_strategy}")
        self.log.info(f"    inference_step: {self.inference_step}")
        self.log.info("}")




        

    def run_experiment(self):
        self.log.info("Experiment Start")
        
        
        anomaly_score_map = self.model.compute_anomaly_scores(
            mvtec_samples=self.mvtec_samples,
            image_W=self.image_W,
            image_H=self.image_H,
            text_prompt_batch=self.text_prompt_batch,
            residualDefinitionType=ResidualDefinitionType.DEFAULT,
            timestep_strategy=TimestepStrategy.DEFAULT,
            num_inference_steps=self.inference_step
        )

        self.log.info("---Anomaly Scores---")
        self.log.info(anomaly_score_map)

        
        self.log.info("Experiment end")

    