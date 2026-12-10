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

from scene.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal
from PIL import Image
import cv2
import inspect
from utils.general_utils import PILtoTorch

WARNED = False

def _compute_resolution(args, resolution_scale, orig_w, orig_h):
    if args.resolution in [1, 2, 4, 8]:
        return round(orig_w / (resolution_scale * args.resolution)), round(orig_h / (resolution_scale * args.resolution))

    if args.resolution == -1:
        if orig_w > 1600:
            global WARNED
            if not WARNED:
                print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                      "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                WARNED = True
            global_down = orig_w / 1600
        else:
            global_down = 1
    else:
        global_down = orig_w / args.resolution

    scale = float(global_down) * float(resolution_scale)
    return int(orig_w / scale), int(orig_h / scale)


def loadCam(args, id, cam_info, resolution_scale, is_nerf_synthetic=False, is_test_dataset=False):
    image = cam_info.image if hasattr(cam_info, "image") and cam_info.image is not None else Image.open(cam_info.image_path)

    cam_sig = inspect.signature(Camera.__init__)
    is_modern_camera_api = "resolution" in cam_sig.parameters

    orig_w, orig_h = image.size
    resolution = _compute_resolution(args, resolution_scale, orig_w, orig_h)

    if not is_modern_camera_api:
        resized_image_rgb = PILtoTorch(image, resolution)
        gt_image = resized_image_rgb[:3, ...]
        gt_alpha_mask = resized_image_rgb[3:4, ...] if resized_image_rgb.shape[0] == 4 else None

        return Camera(
            colmap_id=cam_info.uid,
            R=cam_info.R,
            T=cam_info.T,
            FoVx=cam_info.FovX,
            FoVy=cam_info.FovY,
            image=gt_image,
            gt_alpha_mask=gt_alpha_mask,
            image_name=cam_info.image_name,
            uid=id,
            data_device=args.data_device,
            cx=getattr(cam_info, "cx", -1.0),
            cy=getattr(cam_info, "cy", -1.0),
            fl_x=getattr(cam_info, "fl_x", -1.0),
            fl_y=getattr(cam_info, "fl_y", -1.0),
        )

    depth_path = getattr(cam_info, "depth_path", "")
    if depth_path != "":
        try:
            if is_nerf_synthetic:
                invdepthmap = cv2.imread(depth_path, -1).astype(np.float32) / 512
            else:
                invdepthmap = cv2.imread(depth_path, -1).astype(np.float32) / float(2**16)

        except FileNotFoundError:
            print(f"Error: The depth file at path '{depth_path}' was not found.")
            raise
        except IOError:
            print(f"Error: Unable to open the image file '{depth_path}'. It may be corrupted or an unsupported format.")
            raise
        except Exception as e:
            print(f"An unexpected error occurred when trying to read depth at {depth_path}: {e}")
            raise
    else:
        invdepthmap = None

    depth_params = getattr(cam_info, "depth_params", None)
    is_test_view = getattr(cam_info, "is_test", False)
    train_test_exp = getattr(args, "train_test_exp", False)

    return Camera(resolution, colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, depth_params=depth_params,
                  image=image, invdepthmap=invdepthmap,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,
                  train_test_exp=train_test_exp, is_test_dataset=is_test_dataset, is_test_view=is_test_view)

def cameraList_from_camInfos(cam_infos, resolution_scale, args, is_nerf_synthetic=False, is_test_dataset=False):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale, is_nerf_synthetic, is_test_dataset))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    width = camera.width if hasattr(camera, "width") else camera.image_width
    height = camera.height if hasattr(camera, "height") else camera.image_height
    fov_y = camera.FovY if hasattr(camera, "FovY") else camera.FoVy
    fov_x = camera.FovX if hasattr(camera, "FovX") else camera.FoVx

    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : width,
        'height' : height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(fov_y, height),
        'fx' : fov2focal(fov_x, width)
    }
    return camera_entry