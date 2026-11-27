"""2DGS surfel rasterisation of a Gaussian model (D2GaussianModel or TetGaussians)."""
import math

import torch
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from utils import depth_to_normal


def render(cam, pc, bg_color):
    # zero tensor whose gradient gives the 2D (screen-space) mean gradients used by densification
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points.retain_grad()
    settings = GaussianRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5), bg=bg_color, scale_modifier=1.0,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform, sh_degree=pc.active_sh_degree,
        campos=cam.camera_center, prefiltered=False, debug=False)
    image, radii, allmap = GaussianRasterizer(raster_settings=settings)(
        means3D=pc.get_xyz, means2D=screenspace_points, shs=pc.get_features, colors_precomp=None,
        opacities=pc.get_opacity, scales=pc.get_scaling, rotations=pc.get_rotation, cov3D_precomp=None)

    alpha = allmap[1:2]
    normal = (allmap[2:5].permute(1, 2, 0) @ (cam.world_view_transform[:3, :3].T)).permute(2, 0, 1)  # world space
    depth_median = torch.nan_to_num(allmap[5:6], 0, 0)
    depth_expected = torch.nan_to_num(allmap[0:1] / alpha, 0, 0)
    return {
        "render": image, "viewspace_points": screenspace_points, "visibility_filter": radii > 0, "radii": radii,
        "rend_alpha": alpha, "rend_normal": normal,
        # normals of the median / expected depth surface, weighted by alpha
        "surf_normal": depth_to_normal(cam, depth_median).permute(2, 0, 1) * alpha.detach(),
        "surf_normal_expected": depth_to_normal(cam, depth_expected).permute(2, 0, 1) * alpha.detach(),
    }
