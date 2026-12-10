"""Normalized scale curriculum and induced anchor sampling."""

import math
import random


def maximum_active_scale(iteration, config):
    if iteration <= config.warmup_iterations:
        return 1.0
    if iteration >= config.growth_end_iteration:
        return config.target_scale
    progress = (iteration - config.warmup_iterations) / (
        config.growth_end_iteration - config.warmup_iterations
    )
    smooth_progress = 0.5 * (1.0 - math.cos(math.pi * progress))
    return 1.0 + (config.target_scale - 1.0) * smooth_progress


def sample_supervision_anchor(iteration, config, pseudo_scales):
    """Sample an integer scale bin and map it to its nearest lower anchor."""
    active_max = maximum_active_scale(iteration, config)
    bins = list(range(1, max(1, int(math.floor(active_max))) + 1))
    weights = [float(scale) ** config.sampling_exponent for scale in bins]
    requested_scale = random.choices(bins, weights=weights, k=1)[0]
    anchors = [1] + sorted(int(scale) for scale in pseudo_scales)
    anchor = max(scale for scale in anchors if scale <= requested_scale)
    if anchor == 1:
        return f"smax={active_max:.2f}:base", []
    pseudo_weight = config.pseudo_weights[anchor]
    return f"smax={active_max:.2f}:x{anchor}", [(anchor, pseudo_weight)]


def regularization_weight(iteration, config):
    base_weight = config.level_regularization_weight
    minimum_weight = config.level_regularization_min_weight
    if iteration < config.warmup_iterations:
        return base_weight
    if iteration < config.growth_end_iteration:
        return minimum_weight
    recovery_length = config.iterations - config.growth_end_iteration
    if recovery_length <= 0:
        return base_weight
    progress = (iteration - config.growth_end_iteration) / recovery_length
    progress = max(0.0, min(1.0, progress))
    smooth_progress = 0.5 * (1.0 - math.cos(math.pi * progress))
    return minimum_weight + (base_weight - minimum_weight) * smooth_progress
