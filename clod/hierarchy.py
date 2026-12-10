"""Scale-frequency level regularization and pseudo-HR gradient routing."""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch


def scale_coordinate(scale, target_scale):
    if scale <= 0 or target_scale <= 1:
        return 0.0
    return math.log2(float(scale)) / math.log2(float(target_scale))


def gate_boundary(scale, probability, config):
    probability = max(1e-4, min(1.0 - 1e-4, float(probability)))
    logit = math.log(probability / (1.0 - probability))
    return scale_coordinate(scale, config.target_scale) + (
        config.gate_bias - logit
    ) / config.gate_temperature


def level_regularization(gaussians):
    return torch.mean(
        gaussians.get_opacity * gaussians.get_frequency_level.square()
    )


@dataclass
class RoutingStats:
    active: bool = False
    threshold: float = float("nan")
    recipient_fraction: float = 0.0
    recipient_opacity_fraction: float = 0.0


@contextmanager
def route_pseudo_hr_sh_gradients(gaussians, pseudo_scale, pseudo_scales, config):
    """Route the highest-anchor SH gradients to elevated-level Gaussians."""
    anchors = sorted(int(scale) for scale in pseudo_scales)
    if not anchors or int(pseudo_scale) != anchors[-1]:
        yield RoutingStats()
        return

    if config.routing_mode == "fixed":
        threshold = config.routing_value
    else:
        lower_anchors = [scale for scale in anchors if scale < anchors[-1]]
        previous_anchor = lower_anchors[-1] if lower_anchors else 1
        threshold = gate_boundary(previous_anchor, config.routing_value, config)
    recipient_mask = (gaussians.get_frequency_level > threshold).float().reshape(-1)
    opacity = gaussians.get_opacity.detach().reshape(-1)
    stats = RoutingStats(
        active=True,
        threshold=float(threshold),
        recipient_fraction=float(recipient_mask.mean().item()),
        recipient_opacity_fraction=float(
            (opacity * recipient_mask).sum().item() / max(opacity.sum().item(), 1e-8)
        ),
    )

    mask = recipient_mask.view(-1, 1, 1)
    original_dc = gaussians._features_dc
    original_rest = gaussians._features_rest
    gaussians._features_dc = original_dc * mask + original_dc.detach() * (1.0 - mask)
    gaussians._features_rest = original_rest * mask + original_rest.detach() * (1.0 - mask)
    try:
        yield stats
    finally:
        gaussians._features_dc = original_dc
        gaussians._features_rest = original_rest
