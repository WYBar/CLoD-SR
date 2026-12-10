#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from clod.config import load_yaml
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
try:
    import lpips as _lpips
    LPIPS_AVAILABLE = True
except Exception:
    _lpips = None
    LPIPS_AVAILABLE = False

_LPIPS_FN = None
from clod.data import (
    create_scaled_camera,
    format_eval_images_subdir,
    load_eval_gt_tensor,
    load_rgb_tensor,
    resolve_image_path_for_eval,
)

def initialize_lpips():
    """Initialize LPIPS after CLI parsing so ``--help`` stays lightweight."""
    global _LPIPS_FN, LPIPS_AVAILABLE
    if not LPIPS_AVAILABLE or _LPIPS_FN is not None:
        return
    try:
        _LPIPS_FN = _lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    except Exception as exc:
        LPIPS_AVAILABLE = False
        print(f"[Warning] LPIPS is unavailable: {exc}")


def ensure_metrics_layout(model_path, metrics_subdir="metrics"):
    metrics_dir = os.path.join(model_path, metrics_subdir)
    visuals_dir = os.path.join(metrics_dir, "visuals")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(visuals_dir, exist_ok=True)
    return metrics_dir, visuals_dir


def infer_split_rule(source_path, eval_flag):
    if not eval_flag:
        return "eval=False: all cameras are assigned to the training split"
    if "360" in source_path:
        return "eval=True: LLFF hold=8 split for 360 scenes"
    return "eval=True: dataset-defined test split or LLFF hold=8"


def scale_label(scale):
    value = float(scale)
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def scale_json_value(scale):
    value = float(scale)
    if abs(value - round(value)) < 1e-6:
        return int(round(value))
    return value


def is_integral_divisor_scale(lr_scale, render_scale):
    value = float(render_scale)
    rounded = round(value)
    if abs(value - rounded) > 1e-6:
        return False
    if rounded <= 0:
        return False
    return int(lr_scale) % int(rounded) == 0


def parse_eval_scales(scale_text):
    values = []
    for raw in str(scale_text).split(","):
        raw = raw.strip()
        if raw == "":
            continue
        value = float(raw)
        if value <= 0:
            raise ValueError(f"eval scale must be positive, got {raw}")
        values.append(value)
    if len(values) == 0:
        raise ValueError("eval_scales is empty")
    return values


def prepare_visual_dirs(visuals_dir, split_name, scale):
    label = scale_label(scale)
    render_dir = os.path.join(visuals_dir, split_name, f"x{label}", "render")
    gt_dir = os.path.join(visuals_dir, split_name, f"x{label}", "gt")
    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    return render_dir, gt_dir


def get_max_training_gt_dir(source_path, lr_scale, sr_scale=4, eval_images_subdir_tpl=""):
    """Highest-resolution GT the model was trained against.

    max_remain = lr_scale // sr_scale
    e.g. lr=4,sr=4 -> remain=1 -> images/     (db/tandt full res)
         lr=8,sr=4 -> remain=2 -> images_2x/  (mip360 pseudo x4)
         lr=8,sr=8 -> remain=1 -> images/
    """
    if eval_images_subdir_tpl not in [None, ""]:
        return os.path.join(source_path, format_eval_images_subdir(eval_images_subdir_tpl, int(lr_scale), 1, 1))
    remain = int(lr_scale) // int(sr_scale)
    if remain <= 1:
        return os.path.join(source_path, "images")
    return os.path.join(source_path, f"images_{remain}x")


def get_scale_gt_cache_dir(source_path, lr_scale, render_scale):
    """Cache directory: images_{lr}x_x{scale}, e.g. images_4x_x35, images_8x_x57."""
    scale_str = str(render_scale).replace(".", "")
    return os.path.join(source_path, f"images_{lr_scale}x_x{scale_str}")


def resize_gt_to_hw(gt, target_hw):
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if gt.shape[-2:] == (target_h, target_w):
        return gt
    resized = F.interpolate(
        gt.unsqueeze(0),
        size=(target_h, target_w),
        mode="bicubic",
        align_corners=False,
    ).squeeze(0)
    return torch.clamp(resized, 0.0, 1.0)


def get_or_create_scale_gt(source_path, lr_scale, sr_scale, render_scale, image_name, target_hw, eval_images_subdir_tpl=""):
    cache_dir = get_scale_gt_cache_dir(source_path, lr_scale, render_scale)
    cache_name = image_name if Path(image_name).suffix else f"{image_name}.png"
    cache_path = os.path.join(cache_dir, cache_name)
    if os.path.isfile(cache_path):
        return cache_path, "cached"

    max_gt_dir = get_max_training_gt_dir(source_path, lr_scale, sr_scale, eval_images_subdir_tpl)
    max_gt_path = resolve_image_path_for_eval(max_gt_dir, image_name)  # must exist
    gt = load_rgb_tensor(max_gt_path)
    gt = resize_gt_to_hw(gt, target_hw)

    os.makedirs(cache_dir, exist_ok=True)
    from torchvision.utils import save_image
    save_image(gt, cache_path)
    return cache_path, "generated"


def load_eval_gt_tensor_any_scale(source_path, lr_scale, sr_scale, render_scale, image_name, target_hw, eval_images_subdir_tpl=""):
    if is_integral_divisor_scale(lr_scale, render_scale):
        gt, gt_path = load_eval_gt_tensor(
            source_path,
            int(lr_scale),
            int(round(float(render_scale))),
            image_name,
            eval_images_subdir_tpl,
        )
        return gt, gt_path, "native"

    gt_path, mode = get_or_create_scale_gt(
        source_path, int(lr_scale), int(sr_scale), render_scale, image_name, target_hw, eval_images_subdir_tpl,
    )
    gt = load_rgb_tensor(gt_path)
    return gt, gt_path, mode


def evaluate_split(
    split_name,
    cameras,
    scene,
    pipeline,
    background,
    source_path,
    lr_scale,
    sr_scale,
    eval_images_subdir_tpl,
    eval_scales,
    train_test_exp,
    visuals_dir,
):
    rows = []
    for render_scale in eval_scales:
        render_dir, gt_dir = prepare_visual_dirs(visuals_dir, split_name, render_scale)
        total_l1 = 0.0
        total_psnr = 0.0
        total_ssim = 0.0
        total_lpips = 0.0
        for idx, viewpoint in enumerate(tqdm(cameras, desc=f"Eval {split_name} x{render_scale}")):
            if render_scale == 1:
                eval_camera = viewpoint
            else:
                eval_camera = create_scaled_camera(viewpoint, render_scale)
            pred = torch.clamp(
                render(
                    eval_camera,
                    scene.gaussians,
                    pipeline,
                    background,
                    use_trained_exp=train_test_exp,
                    separate_sh=False,
                    render_scale=float(render_scale),
                )["render"],
                0.0,
                1.0,
            )
            gt, gt_path, gt_mode = load_eval_gt_tensor_any_scale(
                source_path,
                lr_scale,
                sr_scale,
                render_scale,
                viewpoint.image_name,
                pred.shape[-2:],
                eval_images_subdir_tpl,
            )
            gt = torch.clamp(gt, 0.0, 1.0)
            if gt.shape[-2:] != pred.shape[-2:]:
                raise ValueError(
                    f"Eval shape mismatch split={split_name} scale={render_scale} camera={viewpoint.image_name} "
                    f"pred={tuple(pred.shape[-2:])} gt={tuple(gt.shape[-2:])} path={gt_path} gt_mode={gt_mode}"
                )
            if train_test_exp:
                pred = pred[..., pred.shape[-1] // 2:]
                gt = gt[..., gt.shape[-1] // 2:]
            total_l1 += float(l1_loss(pred, gt).mean().double())
            total_psnr += float(psnr(pred, gt).mean().double())
            with torch.no_grad():
                total_ssim += float(ssim(pred.unsqueeze(0), gt.unsqueeze(0)).item())
            if LPIPS_AVAILABLE:
                total_lpips += float(_LPIPS_FN(pred.unsqueeze(0) * 2 - 1, gt.unsqueeze(0) * 2 - 1).item())
            stem = Path(viewpoint.image_name).stem
            torchvision.utils.save_image(pred, os.path.join(render_dir, f"{idx:05d}_{stem}.png"))
            torchvision.utils.save_image(gt, os.path.join(gt_dir, f"{idx:05d}_{stem}.png"))
        denom = max(1, len(cameras))
        mean_ssim = total_ssim / denom
        mean_lpips = total_lpips / denom
        mean_l1 = total_l1 / denom
        mean_psnr = total_psnr / denom
        lpips_str = f" LPIPS={mean_lpips:.6f}" if LPIPS_AVAILABLE else ""
        print(f"[Eval] split={split_name} x{render_scale} L1={mean_l1:.6f} PSNR={mean_psnr:.6f} SSIM={mean_ssim:.6f}{lpips_str}")
        row = {
            "split": split_name,
            "scale": scale_json_value(render_scale),
            "l1": mean_l1,
            "psnr": mean_psnr,
            "ssim": mean_ssim,
            "lpips": mean_lpips if LPIPS_AVAILABLE else None,
            "num_views": int(len(cameras)),
        }
        rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description="CLoD-SR render and multi-scale evaluation")
    parser.add_argument("--config", default="configs/clod_x4.yaml")
    parser.add_argument("--source", required=True, help="Scene directory")
    parser.add_argument("--model", required=True, help="Trained model directory")
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--scales", default="1,2,3,4")
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    initialize_lpips()

    raw_config = load_yaml(args.config)
    data_config = raw_config["data"]
    hierarchy_config = raw_config["hierarchy"]
    source_path = str(Path(args.source).expanduser().resolve())
    model_path = str(Path(args.model).expanduser().resolve())
    eval_scales = parse_eval_scales(args.scales)
    target_scale = float(hierarchy_config["target_scale"])

    dataset = Namespace(
        sh_degree=int(data_config.get("sh_degree", 3)),
        source_path=source_path,
        model_path=model_path,
        images="",
        depths="",
        resolution=-1,
        white_background=bool(data_config.get("white_background", False)),
        lr_scale=int(data_config["input_scale"]),
        base_images_subdir_tpl=str(data_config["image_template"]),
        eval_images_subdir_tpl=str(data_config["evaluation_template"]),
        train_test_exp=False,
        data_device="cuda",
        eval=bool(data_config.get("evaluate", True)),
    )
    pipeline = Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False,
        enable_frequency_gate_render=True,
        gate_temperature=float(hierarchy_config["gate_temperature"]),
        gate_bias=float(hierarchy_config["gate_bias"]),
        target_scale=target_scale,
    )
    safe_state(args.quiet)

    # Blender format auto-detection: no sparse/, has transforms_train.json
    is_blender = (
        not os.path.isdir(os.path.join(dataset.source_path, "sparse"))
        and os.path.isfile(os.path.join(dataset.source_path, "transforms_train.json"))
    )
    if is_blender:
        if getattr(dataset, "base_images_subdir_tpl", "") in [None, "images_{scale}x", ""]:
            dataset.base_images_subdir_tpl = "train_{scale}x"
        if getattr(dataset, "eval_images_subdir_tpl", "") in [None, ""]:
            dataset.eval_images_subdir_tpl = "test_rgb_{scale}x"
        dataset.test_images = format_eval_images_subdir(
            dataset.eval_images_subdir_tpl,
            int(dataset.lr_scale),
            1,
            int(dataset.lr_scale),
        )

    base_images_subdir = dataset.base_images_subdir_tpl.format(scale=dataset.lr_scale)
    dataset.images = base_images_subdir
    source_image_dir = os.path.join(dataset.source_path, dataset.images)
    if not os.path.isdir(source_image_dir):
        raise FileNotFoundError(f"Base LR image directory not found {source_image_dir}")

    for scale in eval_scales:
        if scale > float(dataset.lr_scale) + 1e-6:
            raise ValueError(f"eval scale {scale} exceeds lr_scale {dataset.lr_scale}")

    gaussians = GaussianModel(
        dataset.sh_degree,
        level_initial_value=1.0,
    )
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    metrics_dir, visuals_dir = ensure_metrics_layout(dataset.model_path)
    eval_jsonl_path = os.path.join(metrics_dir, "eval_metrics.jsonl")
    summary_json_path = os.path.join(metrics_dir, "eval_summary.json")
    run_info_json_path = os.path.join(metrics_dir, "run_info.json")

    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    split_rule = infer_split_rule(dataset.source_path, bool(dataset.eval))
    scene_id = os.path.basename(os.path.normpath(dataset.source_path))
    model_id = os.path.basename(os.path.normpath(dataset.model_path))
    run_info = {
        "model_id": model_id,
        "iteration": int(scene.loaded_iter),
        "scene_id": scene_id,
        "dataset_eval_flag": bool(dataset.eval),
        "split_rule": split_rule,
        "num_train_views": int(len(train_cameras)),
        "num_test_views": int(len(test_cameras)),
        "num_all_views": int(len(train_cameras) + len(test_cameras)),
        "eval_scales": [scale_json_value(s) for s in eval_scales],
        "lpips_available": bool(LPIPS_AVAILABLE),
        "enable_frequency_gate_render": bool(pipeline.enable_frequency_gate_render),
        "scale_coordinate": "log2_normalized",
        "lr_scale": int(dataset.lr_scale),
        "sr_scale": int(target_scale),
        "base_images_subdir_tpl": dataset.base_images_subdir_tpl,
        "eval_images_subdir_tpl": dataset.eval_images_subdir_tpl,
    }
    with open(run_info_json_path, "w", encoding="utf-8") as fp:
        json.dump(run_info, fp, indent=2, ensure_ascii=False)

    records = []
    with torch.no_grad():
        if args.split in ("test", "all"):
            records.extend(
                evaluate_split(
                    "test",
                    test_cameras,
                    scene,
                    pipeline,
                    background,
                    dataset.source_path,
                    dataset.lr_scale,
                    int(target_scale),
                    dataset.eval_images_subdir_tpl,
                    eval_scales,
                    dataset.train_test_exp,
                    visuals_dir,
                )
            )
        if args.split in ("train", "all"):
            records.extend(
                evaluate_split(
                    "train",
                    train_cameras,
                    scene,
                    pipeline,
                    background,
                    dataset.source_path,
                    dataset.lr_scale,
                    int(target_scale),
                    dataset.eval_images_subdir_tpl,
                    eval_scales,
                    dataset.train_test_exp,
                    visuals_dir,
                )
            )

    with open(eval_jsonl_path, "w", encoding="utf-8") as fp:
        for row in records:
            row_with_iter = {"iter": int(scene.loaded_iter), **row}
            fp.write(json.dumps(row_with_iter, ensure_ascii=False) + "\n")

    summary = {
        "model_id": model_id,
        "iteration": int(scene.loaded_iter),
        "scene_id": scene_id,
        "split_rule": split_rule,
        "num_train_views": int(len(train_cameras)),
        "num_test_views": int(len(test_cameras)),
        "num_all_views": int(len(train_cameras) + len(test_cameras)),
        "lr_scale": int(dataset.lr_scale),
        "sr_scale": int(target_scale),
        "base_images_subdir_tpl": dataset.base_images_subdir_tpl,
        "eval_images_subdir_tpl": dataset.eval_images_subdir_tpl,
        "eval_scales": [scale_json_value(s) for s in eval_scales],
        "lpips_available": bool(LPIPS_AVAILABLE),
        "enable_frequency_gate_render": bool(pipeline.enable_frequency_gate_render),
        "rows": records,
        "run_info_json": os.path.relpath(run_info_json_path, dataset.model_path),
        "eval_metrics_jsonl": os.path.relpath(eval_jsonl_path, dataset.model_path),
        "visuals_dir": os.path.relpath(visuals_dir, dataset.model_path),
    }
    with open(summary_json_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f"[Done] metrics saved to {metrics_dir}")


if __name__ == "__main__":
    main()
