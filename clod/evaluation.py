"""Lightweight validation during Gaussian optimization."""

import torch

from clod.data import create_scaled_camera, load_eval_gt_tensor
from clod.logging import write_jsonl
from utils.image_utils import psnr
from utils.loss_utils import l1_loss


def report_training(
    iteration,
    test_iterations,
    scene,
    render_function,
    render_args,
    train_test_exposure,
    source_path,
    input_scale,
    metrics_path,
    evaluation_template="",
    evaluation_scales=None,
):
    if iteration not in test_iterations:
        return

    torch.cuda.empty_cache()
    validation_sets = (
        ("test", scene.getTestCameras()),
        (
            "train",
            [
                scene.getTrainCameras()[index % len(scene.getTrainCameras())]
                for index in range(5, 30, 5)
            ],
        ),
    )
    requested_scales = evaluation_scales or (1, 2, 4)
    scales = sorted({
        int(scale) for scale in requested_scales
        if int(scale) == float(scale) and input_scale % int(scale) == 0
    })
    for split, cameras in validation_sets:
        if not cameras:
            continue
        if split == "test" and evaluation_template:
            continue

        totals = {scale: {"l1": 0.0, "psnr": 0.0, "count": 0} for scale in scales}
        for viewpoint in cameras:
            for scale in scales:
                try:
                    target, _ = load_eval_gt_tensor(
                        source_path, input_scale, scale, viewpoint.image_name,
                        evaluation_template,
                    )
                except FileNotFoundError:
                    continue
                camera = viewpoint if scale == 1 else create_scaled_camera(viewpoint, scale)
                prediction = render_function(
                    camera, scene.gaussians, *render_args, render_scale=float(scale)
                )["render"].clamp(0.0, 1.0)
                target = target.clamp(0.0, 1.0)
                if target.shape[-2:] != prediction.shape[-2:]:
                    continue
                if train_test_exposure:
                    prediction = prediction[..., prediction.shape[-1] // 2:]
                    target = target[..., target.shape[-1] // 2:]
                totals[scale]["l1"] += l1_loss(prediction, target).mean().double()
                totals[scale]["psnr"] += psnr(prediction, target).mean().double()
                totals[scale]["count"] += 1
        for scale, values in totals.items():
            if values["count"] == 0:
                continue
            mean_l1 = values["l1"] / values["count"]
            mean_psnr = values["psnr"] / values["count"]
            print(
                f"\n[ITER {iteration}] {split}@x{scale}: "
                f"L1 {mean_l1} PSNR {mean_psnr}"
            )
            write_jsonl(
                metrics_path,
                {
                    "iteration": iteration,
                    "split": split,
                    "scale": scale,
                    "l1": float(mean_l1),
                    "psnr": float(mean_psnr),
                    "views": values["count"],
                },
            )
    torch.cuda.empty_cache()
