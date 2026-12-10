import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

def normalize_camera_name(name):
    return Path(name).stem


def build_file_index(directory, suffix_filter=None):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    file_paths = []
    for entry in os.listdir(directory):
        full_path = os.path.join(directory, entry)
        if os.path.isfile(full_path):
            if suffix_filter is None or entry.lower().endswith(suffix_filter):
                file_paths.append(full_path)
    if len(file_paths) == 0:
        raise FileNotFoundError(f"No files found in {directory}")
    file_index = {}
    for path in file_paths:
        stem = Path(path).stem
        if stem in file_index:
            raise ValueError(f"Duplicated stem {stem} in {directory}")
        file_index[stem] = path
    return file_index


def resolve_training_assets(train_cameras, options):
    if options.pseudo_directory == "":
        raise ValueError("A pseudo-SR directory is required")
    scales = list(options.pseudo_scales)
    camera_keys = [normalize_camera_name(cam.image_name) for cam in train_cameras]
    pseudo_paths = {}
    uncertainty_paths = {}
    coverage = {}
    reliability_scales = set(options.reliability_scales or scales)
    for scale in scales:
        pseudo_subdir = options.pseudo_image_template.format(scale=scale)
        pseudo_dir = os.path.join(options.pseudo_directory, pseudo_subdir)
        pseudo_index = build_file_index(pseudo_dir)
        pseudo_paths[scale] = {}
        missing = []
        for key in camera_keys:
            if key not in pseudo_index:
                missing.append(key)
            else:
                pseudo_paths[scale][key] = pseudo_index[key]
        if len(missing) > 0:
            raise FileNotFoundError(f"Missing pseudo files in {pseudo_dir} for {len(missing)} cameras")
        if options.reliability_enabled and scale in reliability_scales:
            uncertainty_subdir = options.reliability_map_template.format(scale=scale)
            uncertainty_dir = os.path.join(options.pseudo_directory, uncertainty_subdir)
            uncertainty_index = build_file_index(
                uncertainty_dir,
                options.reliability_file_extension.lower(),
            )
            uncertainty_paths[scale] = {}
            missing_uncertainty = []
            for key in camera_keys:
                if key not in uncertainty_index:
                    missing_uncertainty.append(key)
                else:
                    uncertainty_paths[scale][key] = uncertainty_index[key]
            if len(missing_uncertainty) > 0:
                raise FileNotFoundError(f"Missing uncertainty files in {uncertainty_dir} for {len(missing_uncertainty)} cameras")
        coverage[scale] = {"pseudo_count": len(pseudo_paths[scale]), "camera_count": len(camera_keys)}
    return {"scales": scales, "pseudo_paths": pseudo_paths, "uncertainty_paths": uncertainty_paths, "coverage": coverage}


def load_rgb_tensor(path):
    image = Image.open(path).convert("RGB")
    array = np.array(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().cuda()
    return tensor


def load_uncertainty_tensor(path):
    if path.lower().endswith(".npy"):
        array = np.load(path).astype(np.float32)
    else:
        image = Image.open(path).convert("L")
        array = np.array(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        tensor = torch.from_numpy(array).unsqueeze(0).contiguous().cuda()
    elif array.ndim == 3:
        tensor = torch.from_numpy(array[..., 0]).unsqueeze(0).contiguous().cuda()
    else:
        raise ValueError(f"Unsupported uncertainty shape for {path}: {array.shape}")
    return tensor


def expected_hw_from_base(base_hw, render_scale):
    base_h, base_w = base_hw
    return int(base_h * render_scale), int(base_w * render_scale)


def create_scaled_camera(base_camera, render_scale):
    if render_scale == 1:
        return base_camera
    target_h, target_w = expected_hw_from_base((base_camera.image_height, base_camera.image_width), render_scale)
    scaled_camera = Namespace()
    scaled_camera.FoVx = base_camera.FoVx
    scaled_camera.FoVy = base_camera.FoVy
    scaled_camera.image_height = target_h
    scaled_camera.image_width = target_w
    scaled_camera.world_view_transform = base_camera.world_view_transform
    scaled_camera.full_proj_transform = base_camera.full_proj_transform
    scaled_camera.camera_center = base_camera.camera_center
    scaled_camera.image_name = base_camera.image_name
    scaled_camera.alpha_mask = None
    return scaled_camera


def resolve_image_path_for_eval(directory, image_name):
    exact_path = os.path.join(directory, image_name)
    if os.path.isfile(exact_path):
        return exact_path
    stem = Path(image_name).stem
    candidates = [f"{stem}.png", f"{stem}.jpg", f"{stem}.jpeg", f"{stem}.PNG", f"{stem}.JPG", f"{stem}.JPEG"]
    for candidate in candidates:
        candidate_path = os.path.join(directory, candidate)
        if os.path.isfile(candidate_path):
            return candidate_path
    raise FileNotFoundError(f"Eval GT image not found for {image_name} in {directory}")


def format_eval_images_subdir(template, lr_scale, render_scale, remain):
    subdir = template.format(
        scale=remain,
        remain=remain,
        render_scale=render_scale,
        lr_scale=lr_scale
    )
    if remain == 1:
        for suffix in ["_1x", "-1x"]:
            if subdir.endswith(suffix):
                subdir = subdir[:-len(suffix)]
                break
    return subdir


def get_eval_gt_directory(source_path, lr_scale, render_scale, eval_images_subdir_tpl=""):
    if lr_scale % render_scale != 0:
        raise ValueError(f"lr_scale {lr_scale} not divisible by render_scale {render_scale}")
    remain = lr_scale // render_scale
    if eval_images_subdir_tpl not in [None, ""]:
        return os.path.join(source_path, format_eval_images_subdir(eval_images_subdir_tpl, lr_scale, render_scale, remain))
    if remain == 1:
        return os.path.join(source_path, "images")
    return os.path.join(source_path, f"images_{remain}x")


def load_eval_gt_tensor(source_path, lr_scale, render_scale, image_name, eval_images_subdir_tpl=""):
    gt_dir = get_eval_gt_directory(source_path, lr_scale, render_scale, eval_images_subdir_tpl)
    gt_path = resolve_image_path_for_eval(gt_dir, image_name)
    gt_tensor = load_rgb_tensor(gt_path)
    return gt_tensor, gt_path
