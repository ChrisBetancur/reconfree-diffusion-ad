from pathlib import Path
from .util import CoreLog
from .model import StableDiffusion_AD, ResidualDefinitionType, TimestepStrategy
from .experiment import Experiment
import torch
import gc

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../project/
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

MVTec_DEFECTS = {
    "bottle": ["good", "broken_large", "broken_small", "contamination"],
    "cable": ["good", "bent_wire", "cable_swap", "combined", "cut_inner_insulation", "cut_outer_insulation", "missing_cable", "missing_wire", "poke_insulation"],
    "capsule": ["good", "crack", "faulty_imprint", "poke", "scratch", "squeeze"],
    "carpet": ["good", "color", "cut", "hole", "metal_contamination", "thread"],
    "grid": ["good", "bent", "broken", "glue", "metal_contamination", "thread"],
    "hazelnut": ["good", "crack", "cut", "hole", "print"],
    "leather": ["good", "color", "cut", "fold", "glue", "poke"],
    "metal_nut": ["good", "bent", "color", "flip", "scratch"],
    "pill": ["good", "color", "combined", "contamination", "crack", "faulty_imprint", "pill_type", "scratch"],
    "screw": ["good", "manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
    "tile": ["good", "crack", "glue_strip", "gray_stroke", "oil", "rough"],
    "toothbrush": ["good", "defective"],
    "transistor": ["good", "bent_lead", "cut_lead", "damaged_case", "misplaced"],
    "wood": ["good", "color", "combined", "hole", "liquid", "scratch"],
    "zipper": ["good", "broken_teeth", "combined", "fabric_border", "fabric_interior", "rough", "split_teeth", "squeezed_teeth"],
}

def run_mvtec_class(
    log,
    config_path: str,
    exp_yaml_path: str,
    class_name: str,
    batch_size: int = 1,
    runs_per_defect: int = 1,
    defect_types: list[str] | None = None,
    write_history: bool = True,
    measure_performance: bool = True,
) -> None:
    if class_name not in MVTec_DEFECTS:
        raise ValueError(
            f"Unknown class '{class_name}'. Valid classes: {sorted(MVTec_DEFECTS.keys())}"
        )

    selected_defects = defect_types if defect_types is not None else MVTec_DEFECTS[class_name]

    invalid = [d for d in selected_defects if d not in MVTec_DEFECTS[class_name]]
    if invalid:
        raise ValueError(
            f"Invalid defect types for class '{class_name}': {invalid}. "
            f"Valid defect types: {MVTec_DEFECTS[class_name]}"
        )

    exp = Experiment(log, config_path, class_name)

    try:
        for defect in selected_defects:
            log.info(
                f"Running class='{class_name}', defect='{defect}', runs={runs_per_defect}"
            )
            exp.configure_exp(exp_yaml_path, defect)
            for i in range(runs_per_defect):
                exp.run_experiment(batch_size)

        if write_history:
            exp.write_roc_auc_score_history()

        if measure_performance:
            exp.measure_performance()

    finally:
        del exp
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main() -> int:
    log = CoreLog("log.txt", flush=True, mode="w")
    try:
        log.info("Program start")

        # --baseline_exp.yaml--
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="bottle", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="cable", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="grid", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="leather", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="pill", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="screw", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="tile", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="toothbrush", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="transistor", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="wood", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/baseline_exp.yaml", class_name="zipper", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)'''

        # --phase_1a1_exp.yaml--
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a1_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a1_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a1_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a1_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)

        # --phase_1a3_exp.yaml--
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a3_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a3_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a3_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a3_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)

        # --phase_1a4_exp.yaml--
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a4_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a4_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a4_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a4_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)'''

        # --phase_1a5_exp.yaml--
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a5_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a5_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a5_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a5_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)'''

        # --phase_1a6_exp.yaml--
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a6_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a6_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a6_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1a6_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)'''

        # --phase_1b1_exp.yaml--        
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="bottle", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="cable", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="grid", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="leather", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="pill", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="screw", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="tile", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="toothbrush", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="transistor", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="wood", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_exp.yaml", class_name="zipper", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        '''

        # --phase_1b2_exp.yaml--
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b2_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=2, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b2_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b2_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        # run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b2_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)

        # --phase_1b3_exp.yaml--
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b3_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b3_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b3_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b3_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)'''

        #log = CoreLog("patching_log.txt", flush=True, mode="w")
        # --phase_1b1_patching_exp.yaml--
        '''run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="bottle", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="cable", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="capsule", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="carpet", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="grid", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="hazelnut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="leather", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="metal_nut", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="pill", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="screw", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="tile", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="toothbrush", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="transistor", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="wood", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        run_mvtec_class(log, config_path="config.yaml", exp_yaml_path="experiments/phase_1b1_patching_exp.yaml", class_name="zipper", batch_size=2, runs_per_defect=1, write_history=True, measure_performance=True)
        '''


        log.info("Program end")
    except Exception as e:
        log.error(f"Fatal error: {e!r}")
        raise
    finally:
        log.close()

        
    return 0
