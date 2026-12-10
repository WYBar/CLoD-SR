"""Local experiment outputs."""

import json
import os

def write_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_log_paths(model_path, config):
    log_dir = os.path.join(model_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    return {
        "log_dir": log_dir,
        "loss_breakdown": os.path.join(log_dir, "loss_breakdown.jsonl"),
        "data_coverage": os.path.join(log_dir, "data_coverage.json"),
        "param_snapshot": os.path.join(log_dir, "param_snapshot.json"),
    }


def save_runtime_snapshot(dataset, config, pipeline, paths):
    snapshot = {
        "iterations": config.iterations,
        "input_scale": dataset.lr_scale,
        "target_scale": config.target_scale,
        "pseudo_scales": config.pseudo_scales,
        "pseudo_weights": config.pseudo_weights,
        "lr_consistency_weight": config.lr_consistency_weight,
        "warmup_iterations": config.warmup_iterations,
        "growth_end_iteration": config.growth_end_iteration,
        "sampling_exponent": config.sampling_exponent,
        "level_initial_value": config.level_initial_value,
        "level_learning_rate": config.level_learning_rate,
        "regularization_weight": config.level_regularization_weight,
        "regularization_min_weight": config.level_regularization_min_weight,
        "gate_temperature": pipeline.gate_temperature,
        "gate_bias": pipeline.gate_bias,
        "routing": {
            "gate_probability" if config.routing_mode == "gate" else "fixed_threshold":
                config.routing_value,
        },
        "reliability_enabled": config.reliability_enabled,
    }
    with open(paths["param_snapshot"], "w", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, ensure_ascii=False)


def prepare_output_directory(dataset):
    if not dataset.model_path:
        raise ValueError("An output directory is required")
    print(f"Output folder: {dataset.model_path}")
    os.makedirs(dataset.model_path, exist_ok=True)
