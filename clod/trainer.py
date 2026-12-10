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

import os
from random import randint

import torch
from tqdm import tqdm

from clod.hierarchy import level_regularization, route_pseudo_hr_sh_gradients
from clod.evaluation import report_training
from clod.scheduler import regularization_weight, sample_supervision_anchor
from gaussian_renderer import render
from scene import Scene, GaussianModel
from clod.data import (
    normalize_camera_name,
    resolve_training_assets,
    expected_hw_from_base,
    create_scaled_camera,
    load_rgb_tensor,
    load_uncertainty_tensor,
)
from clod.logging import (
    write_jsonl,
    prepare_log_paths,
    save_runtime_snapshot,
    prepare_output_directory,
)
from clod.losses import (
    downsample_to_size,
    reconstruction_loss,
    structural_similarity,
    uncertainty_weighted_l1,
)

def train(config):
    dataset = config.dataset
    options = config.options
    pipeline = config.pipeline
    testing_iterations = config.runtime.test_iterations
    saving_iterations = config.runtime.save_iterations
    checkpoint_iterations = config.runtime.checkpoint_iterations
    resume_checkpoint = config.runtime.resume_checkpoint

    if dataset.lr_scale <= 0:
        raise ValueError("lr_scale must be positive")
    base_images_subdir = dataset.base_images_subdir_tpl.format(scale=dataset.lr_scale)
    dataset.images = base_images_subdir
    source_image_dir = os.path.join(dataset.source_path, dataset.images)
    if not os.path.isdir(source_image_dir):
        raise FileNotFoundError(f"Base LR image directory not found: {source_image_dir}")
    first_iter = 0
    prepare_output_directory(dataset)
    log_paths = prepare_log_paths(dataset.model_path, options)
    save_runtime_snapshot(dataset, options, pipeline, log_paths)
    eval_metrics_path = os.path.join(log_paths["log_dir"], "eval_metrics.jsonl")

    gaussians = GaussianModel(
        dataset.sh_degree,
        level_initial_value=options.level_initial_value,
    )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(options)
    if resume_checkpoint:
        model_params, first_iter = torch.load(resume_checkpoint)
        gaussians.restore(model_params, options)

    train_cameras = scene.getTrainCameras(1.0)
    assets = resolve_training_assets(train_cameras, options)
    with open(log_paths["data_coverage"], "w", encoding="utf-8") as fp:
        import json
        json.dump(assets["coverage"], fp, indent=2, ensure_ascii=False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    viewpoint_stack = train_cameras.copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, options.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, options.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        if not viewpoint_stack:
            viewpoint_stack = train_cameras.copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        viewpoint_indices.pop(rand_idx)

        stage_name, pseudo_schedule = sample_supervision_anchor(iteration, options, assets["scales"])
        camera_key = normalize_camera_name(viewpoint_cam.image_name)
        total_loss = torch.tensor(0.0, device="cuda")
        pseudo_loss_total = 0.0
        pseudo_loss_weighted_total = 0.0
        pseudo_item_count = 0
        uncertainty_loss_total = 0.0
        lr_consistency_loss_total = 0.0
        lr_consistency_loss_weighted_total = 0.0
        base_hw = (int(viewpoint_cam.image_height), int(viewpoint_cam.image_width))
        last_pseudo_viewspace_point_tensor = None
        last_pseudo_visibility_filter = None
        last_pseudo_visibility_filter_M = None
        last_pseudo_radii = None
        routing_triggered = 0
        routing_gamma_threshold = float("nan")
        routing_recipient_fraction = 0.0
        routing_recipient_alpha_fraction = 0.0

        base_render = render(
            viewpoint_cam,
            gaussians,
            pipeline,
            background,
            use_trained_exp=dataset.train_test_exp,
            separate_sh=False,
            render_scale=1.0
        )
        base_image = base_render["render"]
        viewspace_point_tensor = base_render["viewspace_points"]
        visibility_filter = base_render["visibility_filter"]
        visibility_filter_M = base_render["visibility_filter_M"]
        radii = base_render["radii"]
        alpha_mask = getattr(viewpoint_cam, "alpha_mask", None)
        if alpha_mask is not None:
            alpha_mask = alpha_mask.cuda()
            base_image = base_image * alpha_mask
        gt_image = viewpoint_cam.original_image.cuda()
        base_loss, _ = reconstruction_loss(base_image, gt_image, options.ssim_weight)
        total_loss = total_loss + base_loss

        for item in pseudo_schedule:
            pseudo_scale = int(item[0])
            render_scale = float(pseudo_scale)
            scale_weight = float(item[1])

            pseudo_camera = create_scaled_camera(viewpoint_cam, render_scale)
            cam_h = int(pseudo_camera.image_height)
            cam_w = int(pseudo_camera.image_width)
            cam_h = max(1, cam_h); cam_w = max(1, cam_w)

            pseudo_path = assets["pseudo_paths"][pseudo_scale][camera_key]
            pseudo_target = load_rgb_tensor(pseudo_path)
            if pseudo_target.shape[-2] != cam_h or pseudo_target.shape[-1] != cam_w:
                raise ValueError(
                    f"Pseudo image size mismatch for {camera_key} at x{pseudo_scale}: "
                    f"expected {cam_h}x{cam_w}, got {pseudo_target.shape[-2]}x{pseudo_target.shape[-1]}"
                )

            expected_h, expected_w = expected_hw_from_base(base_hw, render_scale)
            if cam_h != expected_h or cam_w != expected_w:
                raise ValueError(
                    f"Render resolution mismatch at x{render_scale} for {camera_key}: "
                    f"expected {expected_h}x{expected_w}, got {cam_h}x{cam_w}"
                )

            with route_pseudo_hr_sh_gradients(
                gaussians, pseudo_scale, assets["scales"], options
            ) as routing_stats:
                pseudo_render = render(
                    pseudo_camera,
                    gaussians,
                    pipeline,
                    background,
                    use_trained_exp=dataset.train_test_exp,
                    separate_sh=False,
                    render_scale=float(render_scale)
                )
            if routing_stats.active:
                routing_triggered = 1
                routing_gamma_threshold = routing_stats.threshold
                routing_recipient_fraction = routing_stats.recipient_fraction
                routing_recipient_alpha_fraction = routing_stats.recipient_opacity_fraction

            pseudo_image = pseudo_render["render"]
            if pseudo_image.shape[-2:] != (cam_h, cam_w):
                raise RuntimeError(
                    f"Render size mismatch: "
                    f"camera_hw=({cam_h},{cam_w}), render_hw={tuple(pseudo_image.shape[-2:])}, "
                    f"render_scale={render_scale}, pseudo_scale={pseudo_scale}, camera_key={camera_key}"
                )
            if pseudo_target.shape[-2:] != pseudo_image.shape[-2:]:
                raise RuntimeError(
                    f"Pseudo/render size mismatch after resize: "
                    f"pseudo_hw={tuple(pseudo_target.shape[-2:])}, render_hw={tuple(pseudo_image.shape[-2:])}, "
                    f"render_scale={render_scale}, pseudo_scale={pseudo_scale}, pseudo_path={pseudo_path}"
                )
            pseudo_viewspace_point_tensor = pseudo_render["viewspace_points"]
            pseudo_visibility_filter = pseudo_render["visibility_filter"]
            pseudo_visibility_filter_M = pseudo_render["visibility_filter_M"]
            pseudo_radii = pseudo_render["radii"]
            last_pseudo_viewspace_point_tensor = pseudo_viewspace_point_tensor
            last_pseudo_visibility_filter = pseudo_visibility_filter
            last_pseudo_visibility_filter_M = pseudo_visibility_filter_M
            last_pseudo_radii = pseudo_radii
            alpha_mask = getattr(pseudo_camera, "alpha_mask", None)
            if alpha_mask is not None:
                alpha_mask = alpha_mask.cuda()
                pseudo_image = pseudo_image * alpha_mask
            use_uncertainty_for_scale = bool(options.reliability_enabled) and (
                pseudo_scale in assets.get("uncertainty_paths", {})
            )
            if use_uncertainty_for_scale:
                uncertainty_path = assets["uncertainty_paths"][pseudo_scale][camera_key]
                uncertainty_map = load_uncertainty_tensor(uncertainty_path)
                weighted_l1 = uncertainty_weighted_l1(
                    pseudo_image,
                    pseudo_target,
                    uncertainty_map,
                    options.reliability_minimum_weight,
                    options.reliability_power,
                    options.reliability_invert,
                )
                pseudo_ssim = structural_similarity(pseudo_image, pseudo_target)
                pseudo_loss = (1.0 - options.ssim_weight) * weighted_l1 + options.ssim_weight * (1.0 - pseudo_ssim)
                uncertainty_loss_total = uncertainty_loss_total + weighted_l1.item()
            else:
                pseudo_loss, _ = reconstruction_loss(pseudo_image, pseudo_target, options.ssim_weight)
            scaled_pseudo_loss = scale_weight * pseudo_loss
            scaled_consistency_loss = torch.tensor(0.0, device="cuda")
            if options.lr_consistency_weight > 0.0:
                pseudo_to_base = downsample_to_size(pseudo_image, base_hw)
                consistency_loss, _ = reconstruction_loss(
                    pseudo_to_base, gt_image, options.ssim_weight
                )
                scaled_consistency_loss = (
                    options.lr_consistency_weight * scale_weight * consistency_loss
                )
                lr_consistency_loss_total += float(consistency_loss.item())
                lr_consistency_loss_weighted_total += float(
                    scaled_consistency_loss.item()
                )
            total_loss = total_loss + scaled_pseudo_loss + scaled_consistency_loss
            pseudo_loss_total = pseudo_loss_total + pseudo_loss.item()
            pseudo_loss_weighted_total = pseudo_loss_weighted_total + float(scale_weight) * float(pseudo_loss.item())
            pseudo_item_count += 1

        current_regularization_weight = regularization_weight(iteration, options)
        level_loss = level_regularization(gaussians)
        weighted_level_loss = current_regularization_weight * level_loss
        total_loss = total_loss + weighted_level_loss
        has_differentiable_loss = bool(torch.is_tensor(total_loss) and total_loss.requires_grad)
        if has_differentiable_loss:
            total_loss.backward()
        with torch.no_grad():
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "Stage": stage_name,
                })
                progress_bar.update(10)
            if iteration == options.iterations:
                progress_bar.close()

            report_training(
                iteration, testing_iterations, scene, render,
                (pipeline, background, 1.0, False, None, dataset.train_test_exp),
                dataset.train_test_exp, dataset.source_path, dataset.lr_scale, eval_metrics_path,
                getattr(dataset, "eval_images_subdir_tpl", ""),
                [1, *options.pseudo_scales],
            )
            weighted_level_value = float(weighted_level_loss.item())

            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            if has_differentiable_loss and iteration < options.densification_end_iteration:
                if pseudo_item_count == 0:
                    selected_viewspace_point_tensor = viewspace_point_tensor
                    selected_visibility_filter = visibility_filter
                    selected_visibility_filter_M = visibility_filter_M
                    selected_radii = radii
                    selected_source = "base"
                else:
                    selected_viewspace_point_tensor = last_pseudo_viewspace_point_tensor
                    selected_visibility_filter = last_pseudo_visibility_filter
                    selected_visibility_filter_M = last_pseudo_visibility_filter_M
                    selected_radii = last_pseudo_radii
                    selected_source = "pseudo"
                if selected_viewspace_point_tensor.grad is None:
                    raise RuntimeError(
                        f"Densification source {selected_source} has no gradient at "
                        f"iteration {iteration} ({stage_name})"
                    )
                gaussians.max_radii2D[selected_visibility_filter] = torch.max(gaussians.max_radii2D[selected_visibility_filter], selected_radii[selected_visibility_filter_M])
                gaussians.add_densification_stats(selected_viewspace_point_tensor, selected_visibility_filter)
                if iteration > options.densification_start_iteration and iteration % options.densification_interval == 0:
                    size_threshold = 20 if iteration > options.opacity_reset_interval else None
                    gaussians.densify_and_prune(options.densification_gradient_threshold, 0.005, scene.cameras_extent, size_threshold, selected_radii)
                if iteration % options.opacity_reset_interval == 0 or (dataset.white_background and iteration == options.densification_start_iteration):
                    gaussians.reset_opacity()
            if has_differentiable_loss and iteration < options.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
            scale_tag = "none"
            if len(pseudo_schedule) == 1:
                scale_tag = f"x{int(pseudo_schedule[0][0])}"
            if iteration % options.log_interval == 0:
                weight_sum = float(sum(float(w[-1]) for w in pseudo_schedule))
                write_jsonl(log_paths["loss_breakdown"], {
                    "iter": iteration,
                    "stage": stage_name,
                    "scale_tag": scale_tag,
                    "weight_sum": weight_sum,
                    "loss_total": float(total_loss.item()),
                    "loss_base": float(base_loss.item()),
                    "loss_pseudo_sum": float(pseudo_loss_total),
                    "loss_pseudo_weighted": float(pseudo_loss_weighted_total),
                    "loss_uncertainty_l1": float(uncertainty_loss_total),
                    "loss_lr_consistency": float(lr_consistency_loss_total),
                    "loss_lr_consistency_weighted": float(
                        lr_consistency_loss_weighted_total
                    ),
                    "loss_level_regularization": float(level_loss.item()),
                    "loss_level_regularization_weighted": float(weighted_level_value),
                    "level_regularization_weight": float(current_regularization_weight),
                    "routing_triggered": int(routing_triggered),
                    "routing_gamma_threshold": float(routing_gamma_threshold),
                    "routing_recipient_fraction": float(routing_recipient_fraction),
                    "routing_recipient_alpha_fraction": float(routing_recipient_alpha_fraction),
                    "skipped_no_loss": int(not has_differentiable_loss)
                })
    print("\nTraining complete.")
