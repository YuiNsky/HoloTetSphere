"""Input: RGBA views in the NeRF-synthetic layout (transforms_train.json, img_rgba_<k>.png, normals/img_rgba_<k>.png
with the monocular normal prior, optional points3d.ply). Only transforms_train.json is read."""
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

from utils import SH2RGB, focal2fov, fov2focal, getProjectionMatrix, getWorld2View2


def pil_to_torch(pil_image, resolution):
    image = torch.from_numpy(np.array(pil_image.resize(resolution))) / 255.0
    return image.permute(2, 0, 1) if image.dim() == 3 else image.unsqueeze(-1).permute(2, 0, 1)


class Camera:
    def __init__(self, R, T, FoVx, FoVy, image, image_path):
        self.R, self.T, self.FoVx, self.FoVy = R, T, FoVx, FoVy
        w, h = image.size
        scale = w / 1600 if w > 1600 else 1  # 3DGS: images wider than 1.6K are downscaled
        resolution = (int(w / scale), int(h / scale))
        channels = image.split()
        self.original_image = torch.cat([pil_to_torch(c, resolution) for c in channels[:3]], dim=0).clamp(0.0, 1.0)
        self.gt_alpha_mask = pil_to_torch(channels[3], resolution).to("cuda")
        self.image_height, self.image_width = self.original_image.shape[1:]

        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        projection = getProjectionMatrix(znear=0.1, zfar=10.0, fovX=FoVx, fovY=FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

        # monocular normal prior, rotated from camera to world space
        normal_path = os.path.join(os.path.dirname(image_path), "normals", os.path.basename(image_path))
        normal = torch.from_numpy(np.array(Image.open(normal_path).resize(resolution))) / 255.0
        normal = -(normal.permute(2, 0, 1) * 2 - 1)
        normal = (normal.permute(1, 2, 0) @ torch.tensor(np.linalg.inv(R)).float()).permute(2, 0, 1)
        normal = normal.to("cuda").float()
        norm = torch.norm(normal, dim=0, keepdim=True)
        self.normal_mask = ~((norm > 1.1) | (norm < 0.9))
        self.normal_prior = normal / norm


def read_cameras(path):
    """transforms_train.json -> [(R, T, FoVx, FoVy, RGBA image premultiplied on black, image path)]"""
    meta = json.load(open(os.path.join(path, "transforms_train.json")))
    fovx = meta["camera_angle_x"]
    cams = []
    for frame in meta["frames"]:
        image_path = os.path.join(path, frame["file_path"].replace(".png", "") + ".png")
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1  # OpenGL/Blender camera axes -> COLMAP
        w2c = np.linalg.inv(c2w)
        R, T = np.transpose(w2c[:3, :3]), w2c[:3, 3]
        rgba = np.array(Image.open(image_path).convert("RGBA")) / 255.0
        rgb = rgba[:, :, :3] * rgba[:, :, 3:4] + np.array([0, 0, 0]) * (1 - rgba[:, :, 3:4])
        if rgb.max() == 0:
            rgb += 0.5
            rgb *= rgba[:, :, 3:4]
        # back to 8 bits (truncating), as in 3DGS
        image = Image.fromarray(np.array(np.concatenate([rgb, rgba[:, :, 3:4]], axis=-1) * 255.0, dtype=np.byte), "RGBA")
        fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
        cams.append((R, T, fovx, fovy, image, image_path))
    return cams


def camera_extent(cams):
    centers = np.hstack([np.linalg.inv(getWorld2View2(R, T))[:3, 3:4] for R, T, *_ in cams])
    return np.max(np.linalg.norm(centers - np.mean(centers, axis=1, keepdims=True), axis=0, keepdims=True)) * 1.1


def initial_points(path, work_dir):
    """points3d.ply of the input, or 100k random points in [-0.5, 0.5]^3 (saved to work_dir)."""
    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        ply_path = os.path.join(work_dir, "points3d_random.ply")
        xyz = np.random.random((100_000, 3)) - 0.5
        rgb = SH2RGB(np.random.random((100_000, 3)) / 255.0) * 255
        dtype = [(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")] + [(k, "u1") for k in ("red", "green", "blue")]
        elements = np.empty(xyz.shape[0], dtype=dtype)
        elements[:] = list(map(tuple, np.concatenate((xyz, np.zeros_like(xyz), rgb), axis=1)))
        PlyData([PlyElement.describe(elements, "vertex")]).write(ply_path)
    v = PlyData.read(ply_path)["vertex"]
    points = np.vstack([v["x"], v["y"], v["z"]]).T
    colors = np.vstack([v["red"], v["green"], v["blue"]]).T / 255.0
    return points, colors


class Scene:
    """Training cameras (shuffled once, as in 3DGS) + initialisation of the Gaussians."""

    def __init__(self, path, gaussians, work_dir, init_geo=None):
        cams = read_cameras(path)
        self.cameras_extent = camera_extent(cams)
        points, colors = initial_points(path, work_dir) if init_geo is None else (None, None)
        random.shuffle(cams)
        self.train_cameras = [Camera(*c) for c in cams]
        if init_geo is None:
            gaussians.create_from_pcd(points, colors, self.cameras_extent)
        else:
            gaussians.create_from_geo(init_geo)
