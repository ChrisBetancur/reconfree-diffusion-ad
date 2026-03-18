from pathlib import Path
from .util import CoreLog
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy
from .experiment import Experiment
import torch
import gc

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

        # bottle
        '''exp = Experiment(log, "config.yaml", "bottle")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");          exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "broken_large");  exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "broken_small");  exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "contamination"); exp.run_experiment()
        exp.measure_performance()'''

        # cable
        '''exp = Experiment(log, "config.yaml", "cable")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");                 exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "bent_wire");            exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cable_swap");           exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "combined");             exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cut_inner_insulation"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cut_outer_insulation"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "missing_cable");        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "missing_wire");         exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "poke_insulation");      exp.run_experiment(2)
        exp.measure_performance()'''

        # capsule
        '''exp = Experiment(log, "config.yaml", "capsule")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");           exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "crack");          exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "faulty_imprint"); exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "poke");           exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch");        exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "squeeze");        exp.run_experiment()
        exp.measure_performance()'''

        # carpet
        exp = Experiment(log, "config.yaml", "carpet")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");                exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "color");               exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "cut");                 exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "hole");                exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "metal_contamination"); exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "thread");              exp.run_experiment()
        exp.measure_performance()

        # grid
        '''exp = Experiment(log, "config.yaml", "grid")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");                exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "bent");                exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "broken");              exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "glue");                exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "metal_contamination"); exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "thread");              exp.run_experiment()
        exp.measure_performance()'''

        # hazelnut
        '''exp = Experiment(log, "config.yaml", "hazelnut")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");  exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "crack"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cut");   exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "hole");  exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "print"); exp.run_experiment(2)
        exp.measure_performance()'''

        # leather
        '''exp = Experiment(log, "config.yaml", "leather")
        exp.configure_exp("experiments/baseline_exp.yaml", "good"); exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "color"); exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cut");   exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "fold");  exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "glue");  exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "poke");  exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)

        exp.write_roc_auc_score_history()
        #exp.measure_performance()'''

        # metal_nut
        '''exp = Experiment(log, "config.yaml", "metal_nut")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");    exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)

        exp.configure_exp("experiments/baseline_exp.yaml", "bent");    exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)

        exp.configure_exp("experiments/baseline_exp.yaml", "color");   exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "flip");    exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch"); exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)
        exp.run_experiment(2)

        exp.write_roc_auc_score_history()'''

        # exp.measure_performance()

        # pill
        '''exp = Experiment(log, "config.yaml", "pill")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");           exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "color");          exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "combined");       exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "contamination");  exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "crack");          exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "faulty_imprint"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "pill_type");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch");        exp.run_experiment(2)
        exp.measure_performance()'''

        # screw
        '''exp = Experiment(log, "config.yaml", "screw")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");              exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "manipulated_front"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch_head");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch_neck");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "thread_side");       exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "thread_top");        exp.run_experiment(2)
        exp.measure_performance()'''

        # tile
        '''exp = Experiment(log, "config.yaml", "tile")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");       exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "crack");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "glue_strip"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "gray_stroke");exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "oil");        exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "rough");      exp.run_experiment(2)
        exp.measure_performance()'''

        # toothbrush
        '''exp = Experiment(log, "config.yaml", "toothbrush")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "defective"); exp.run_experiment(2)
        exp.measure_performance()'''

        # transistor
        '''exp = Experiment(log, "config.yaml", "transistor")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");         exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "bent_lead");    exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "cut_lead");     exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "damaged_case"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "misplaced");    exp.run_experiment(2)
        exp.measure_performance()'''

        # wood
        '''exp = Experiment(log, "config.yaml", "wood")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");     exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "color");    exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "combined"); exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "hole");     exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "liquid");   exp.run_experiment()
        exp.configure_exp("experiments/baseline_exp.yaml", "scratch");  exp.run_experiment()
        exp.measure_performance()'''
        
        # zipper
        '''exp = Experiment(log, "config.yaml", "zipper")
        exp.configure_exp("experiments/baseline_exp.yaml", "good");          exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "broken_teeth");  exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "combined");      exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "fabric_border"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "fabric_interior"); exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "rough");         exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "split_teeth");   exp.run_experiment(2)
        exp.configure_exp("experiments/baseline_exp.yaml", "squeezed_teeth");exp.run_experiment(2)
        exp.measure_performance()'''

        del exp
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect() 



        log.info("Program end")
    except Exception as e:
        log.error(f"Fatal error: {e!r}")
        raise
    finally:
        log.close()

        
    return 0
