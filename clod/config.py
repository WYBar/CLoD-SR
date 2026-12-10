"""Strict YAML configuration loading for CLoD-SR training."""

from __future__ import annotations

from argparse import Namespace
import math
from pathlib import Path
from typing import Any

import yaml


SCHEMA = {
    "data": {
        "input_scale", "image_template", "evaluation_template", "sh_degree",
        "white_background", "evaluate",
    },
    "training": {"iterations", "ssim_weight", "lr_consistency_weight"},
    "optimizer": {
        "position_lr_initial", "position_lr_final", "position_lr_delay_multiplier",
        "feature_lr", "opacity_lr", "scaling_lr", "rotation_lr",
        "exposure_lr_initial", "exposure_lr_final", "percent_dense",
    },
    "densification": {
        "start_iteration", "end_iteration", "interval", "gradient_threshold",
        "opacity_reset_interval",
    },
    "hierarchy": {
        "target_scale", "pseudo_scales", "pseudo_weights", "pseudo_image_template",
        "warmup_iterations", "growth_end_iteration", "sampling_exponent",
        "level_initial_value", "level_learning_rate", "regularization_weight",
        "regularization_min_weight", "gate_temperature", "gate_bias",
        "routing",
    },
    "reliability": {
        "enabled", "scales", "map_template", "file_extension",
        "minimum_weight", "power", "invert",
    },
    "runtime": {"checkpoint_iterations", "log_interval"},
}


def _validate_schema(config: dict[str, Any]) -> None:
    unknown_sections = sorted(set(config).difference(SCHEMA))
    if unknown_sections:
        raise KeyError(f"Unknown configuration sections: {', '.join(unknown_sections)}")
    for section, values in config.items():
        if not isinstance(values, dict):
            raise TypeError(f"Configuration section {section} must be a mapping")
        unknown_fields = sorted(set(values).difference(SCHEMA[section]))
        if unknown_fields:
            names = ", ".join(f"{section}.{field}" for field in unknown_fields)
            raise KeyError(f"Unknown configuration fields: {names}")
    routing = config.get("hierarchy", {}).get("routing")
    if routing is not None:
        if not isinstance(routing, dict) or set(routing) not in (
            {"gate_probability"}, {"fixed_threshold"}
        ):
            raise ValueError(
                "hierarchy.routing must contain exactly one of "
                "gate_probability or fixed_threshold"
            )


def _parse_override(value: str) -> Any:
    return yaml.safe_load(value)


def _apply_override(config: dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ValueError(f"Override must use key=value syntax: {expression}")
    dotted_key, raw_value = expression.split("=", 1)
    keys = dotted_key.split(".")
    target = config
    for key in keys[:-1]:
        if key not in target or not isinstance(target[key], dict):
            raise KeyError(f"Unknown configuration field: {dotted_key}")
        target = target[key]
    if keys[-1] not in target:
        raise KeyError(f"Unknown configuration field: {dotted_key}")
    target[keys[-1]] = _parse_override(raw_value)


def load_yaml(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise TypeError("The configuration root must be a mapping")
    config = raw
    _validate_schema(config)
    for expression in overrides or []:
        _apply_override(config, expression)
    _validate_schema(config)
    return config


def _require(config: dict[str, Any], section: str, fields: set[str]) -> None:
    missing = sorted(fields.difference(config.get(section, {})))
    if missing:
        raise KeyError(f"Missing fields in {section}: {', '.join(missing)}")


def build_runtime_config(raw: dict[str, Any], paths: Namespace) -> Namespace:
    """Translate the public structured config into runtime namespaces.

    The runtime names preserve the interfaces expected by the upstream 3DGS
    scene and optimizer code. Only settings used by the public method are part
    of the schema.
    """
    _validate_schema(raw)
    required = {
        "data": {"input_scale", "image_template", "evaluation_template"},
        "training": {"iterations", "ssim_weight"},
        "optimizer": {
            "position_lr_initial", "position_lr_final", "position_lr_delay_multiplier",
            "feature_lr", "opacity_lr", "scaling_lr", "rotation_lr",
            "exposure_lr_initial", "exposure_lr_final", "percent_dense",
        },
        "densification": {
            "start_iteration", "end_iteration", "interval", "gradient_threshold",
            "opacity_reset_interval",
        },
        "hierarchy": {
            "target_scale", "pseudo_scales", "pseudo_weights", "pseudo_image_template",
            "warmup_iterations", "growth_end_iteration", "sampling_exponent",
            "level_initial_value", "level_learning_rate", "regularization_weight",
            "regularization_min_weight", "gate_temperature", "gate_bias",
            "routing",
        },
        "runtime": {"log_interval"},
    }
    for section, fields in required.items():
        _require(raw, section, fields)

    data = raw["data"]
    training = raw["training"]
    optimizer = raw["optimizer"]
    densification = raw["densification"]
    hierarchy = raw["hierarchy"]
    reliability = raw.get("reliability", {})
    runtime_data = raw["runtime"]

    pseudo_scales = [int(scale) for scale in hierarchy["pseudo_scales"]]
    if pseudo_scales != sorted(set(pseudo_scales)) or any(scale <= 1 for scale in pseudo_scales):
        raise ValueError("hierarchy.pseudo_scales must contain unique ascending integers above 1")
    target_scale = float(hierarchy["target_scale"])
    if not pseudo_scales or pseudo_scales[-1] != int(target_scale):
        raise ValueError("The highest pseudo scale must equal hierarchy.target_scale")

    weight_map = {int(scale): float(weight) for scale, weight in hierarchy["pseudo_weights"].items()}
    if set(weight_map) != set(pseudo_scales):
        raise ValueError("hierarchy.pseudo_weights must define every pseudo scale exactly once")
    iterations = int(training["iterations"])
    warmup = int(hierarchy["warmup_iterations"])
    growth_end = int(hierarchy["growth_end_iteration"])
    if not 0 <= warmup < growth_end <= iterations:
        raise ValueError(
            "Expected 0 <= hierarchy.warmup_iterations < "
            "hierarchy.growth_end_iteration <= training.iterations"
        )
    if float(hierarchy["gate_temperature"]) <= 0:
        raise ValueError("hierarchy.gate_temperature must be positive")
    routing = hierarchy["routing"]
    routing_mode = "gate" if "gate_probability" in routing else "fixed"
    routing_value = float(next(iter(routing.values())))
    if not math.isfinite(routing_value):
        raise ValueError("hierarchy.routing value must be finite")
    if routing_mode == "gate" and not 0.0 < routing_value < 1.0:
        raise ValueError("hierarchy.routing.gate_probability must lie in (0, 1)")
    if any(weight <= 0 for weight in weight_map.values()):
        raise ValueError("hierarchy.pseudo_weights must be positive")
    if float(training.get("lr_consistency_weight", 0.0)) < 0.0:
        raise ValueError("training.lr_consistency_weight must be non-negative")

    dataset = Namespace(
        sh_degree=int(data.get("sh_degree", 3)),
        source_path=str(Path(paths.source).expanduser().resolve()),
        model_path=str(Path(paths.output).expanduser().resolve()),
        images="",
        depths="",
        resolution=-1,
        white_background=bool(data.get("white_background", False)),
        lr_scale=int(data["input_scale"]),
        base_images_subdir_tpl=str(data["image_template"]),
        eval_images_subdir_tpl=str(data["evaluation_template"]),
        train_test_exp=False,
        data_device="cuda",
        eval=bool(data.get("evaluate", True)),
    )

    pipeline = Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False,
        enable_frequency_gate_render=True,
        gate_temperature=float(hierarchy["gate_temperature"]),
        gate_bias=float(hierarchy["gate_bias"]),
        target_scale=target_scale,
    )

    options = Namespace(
        iterations=iterations,
        ssim_weight=float(training["ssim_weight"]),
        lr_consistency_weight=float(training.get("lr_consistency_weight", 0.0)),
        position_lr_initial=float(optimizer["position_lr_initial"]),
        position_lr_final=float(optimizer["position_lr_final"]),
        position_lr_delay_multiplier=float(optimizer["position_lr_delay_multiplier"]),
        position_lr_steps=iterations,
        feature_lr=float(optimizer["feature_lr"]),
        opacity_lr=float(optimizer["opacity_lr"]),
        scaling_lr=float(optimizer["scaling_lr"]),
        rotation_lr=float(optimizer["rotation_lr"]),
        exposure_lr_initial=float(optimizer["exposure_lr_initial"]),
        exposure_lr_final=float(optimizer["exposure_lr_final"]),
        percent_dense=float(optimizer["percent_dense"]),
        densification_start_iteration=int(densification["start_iteration"]),
        densification_end_iteration=int(densification["end_iteration"]),
        densification_interval=int(densification["interval"]),
        densification_gradient_threshold=float(densification["gradient_threshold"]),
        opacity_reset_interval=int(densification["opacity_reset_interval"]),
        level_initial_value=float(hierarchy["level_initial_value"]),
        level_learning_rate=float(hierarchy["level_learning_rate"]),
        level_regularization_weight=float(hierarchy["regularization_weight"]),
        level_regularization_min_weight=float(hierarchy["regularization_min_weight"]),
        pseudo_directory=str(Path(paths.pseudo).expanduser().resolve()),
        pseudo_scales=pseudo_scales,
        pseudo_weights=weight_map,
        pseudo_image_template=str(hierarchy["pseudo_image_template"]),
        target_scale=target_scale,
        warmup_iterations=warmup,
        growth_end_iteration=growth_end,
        sampling_exponent=float(hierarchy["sampling_exponent"]),
        gate_temperature=float(hierarchy["gate_temperature"]),
        gate_bias=float(hierarchy["gate_bias"]),
        routing_mode=routing_mode,
        routing_value=routing_value,
        reliability_enabled=bool(reliability.get("enabled", False)),
        reliability_scales=[int(value) for value in reliability.get("scales", [])],
        reliability_map_template=str(reliability.get("map_template", "uncertainty_x{scale}")),
        reliability_minimum_weight=float(reliability.get("minimum_weight", 0.2)),
        reliability_power=float(reliability.get("power", 1.0)),
        reliability_file_extension=str(reliability.get("file_extension", ".npy")),
        reliability_invert=bool(reliability.get("invert", False)),
        log_interval=int(runtime_data["log_interval"]),
    )

    runtime = Namespace(
        test_iterations=[iterations],
        save_iterations=[iterations],
        checkpoint_iterations=[int(value) for value in runtime_data.get("checkpoint_iterations", [])],
        resume_checkpoint=paths.resume,
        quiet=bool(paths.quiet),
    )
    return Namespace(dataset=dataset, pipeline=pipeline, options=options, runtime=runtime)
