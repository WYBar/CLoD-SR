"""Losses used by the public CLoD-SR training configuration."""

import torch.nn.functional as F

from utils.loss_utils import l1_loss, ssim

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except Exception:
    FUSED_SSIM_AVAILABLE = False


def structural_similarity(prediction, target):
    if FUSED_SSIM_AVAILABLE:
        return fused_ssim(prediction.unsqueeze(0), target.unsqueeze(0))
    return ssim(prediction, target)


def reconstruction_loss(prediction, target, ssim_weight):
    l1_value = l1_loss(prediction, target)
    ssim_value = structural_similarity(prediction, target)
    loss = (1.0 - ssim_weight) * l1_value + ssim_weight * (1.0 - ssim_value)
    return loss, l1_value


def downsample_to_size(image, target_size):
    target_height, target_width = (int(value) for value in target_size)
    source_height, source_width = image.shape[-2:]
    if (source_height, source_width) == (target_height, target_width):
        return image
    if source_height < target_height or source_width < target_width:
        raise ValueError(
            "Cannot downsample an image below its source resolution: "
            f"source={source_height}x{source_width}, "
            f"target={target_height}x{target_width}"
        )
    return F.interpolate(
        image.unsqueeze(0),
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)


def uncertainty_weighted_l1(prediction, target, uncertainty, minimum, power, invert=False):
    if uncertainty.shape[0] != 1 or uncertainty.shape[-2:] != target.shape[-2:]:
        raise ValueError("The uncertainty map must be single-channel and match the target size")
    uncertainty = uncertainty.clamp(0.0, 1.0)
    confidence = uncertainty if invert else 1.0 - uncertainty
    weight = minimum + (1.0 - minimum) * confidence.pow(power)
    absolute_error = (prediction - target).abs().mean(dim=0, keepdim=True)
    return (absolute_error * weight).mean()
