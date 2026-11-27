"""HoloTetSphere (ECCV 2026) reconstruction: multi-view RGBA images -> one connected tetrahedral mesh with bound
2D Gaussians.

  stage 0  2DGS warm-up, 10k iterations                                   -> convex hull x1.1 -> remesh -> TetWild
  stage 1  one Gaussian per tet, opacity from a vertex SDF, iterations 0-15k (RGB, mask, SDF and normal losses)
           pruning of the tets with opacity < 0.1 at 15k, then 4 free Gaussians per tet until 30k (RGB loss)
  stage 2  at 20k and 25k: 5000 tet-vertex iterations each (silhouette, normal prior, barrier/smoothness/HC
           regulariser weighted by (1 - t/10000)^2 over the 10000 tet iterations)

Usage: python train.py --config config.yaml [key=value ...]    e.g. expr_name=BALANCING_CACTUS tetwild_exec=/path/TetWild
Output (<output_path>): final/final_{surface_mesh.obj,vtx.npy,elem.npy}, gs/point_cloud/iteration_30000/
"""
import pypgo  # noqa: F401  must be imported before open3d (TBB symbol clash)
import argparse
import os
from random import randint

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm, trange

from gaussians import D2GaussianModel, TetGaussians
from render import render
from scene import Scene
from tetmesh import MeshRasterizer, TetMesh, tetwild_from_hull, write_hull
from utils import AdamUniform, l1_loss, ssim

OPT = dict(position_lr=0.000016, feature_lr=0.0025, opacity_lr=0.05, scaling_lr=0.005, rotation_lr=0.001,
           percent_dense=0.01, lambda_dssim=0.2)
LAMBDA_IMG, LAMBDA_NORMAL, LAMBDA_NORMAL_PRIOR, LAMBDA_NORMAL_GRADIENT = 20, 0.05, 0.25, 0.1


def normal_gradient_loss(rend_normal, gt_normal):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().unsqueeze(0).unsqueeze(0).to(rend_normal.device) / 4
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().unsqueeze(0).unsqueeze(0).to(rend_normal.device) / 4
    grad = lambda img, k: F.conv2d(img, k.repeat(3, 1, 1, 1), padding=1, groups=3)
    return F.mse_loss(grad(rend_normal, sobel_x), grad(gt_normal, sobel_x)) + \
        F.mse_loss(grad(rend_normal, sobel_y), grad(gt_normal, sobel_y))


def image_loss(image, gt):
    return (1.0 - OPT["lambda_dssim"]) * l1_loss(image, gt) + OPT["lambda_dssim"] * (1.0 - ssim(image, gt)) * 0.01


def next_camera(scene, stack):
    if not stack:
        stack.extend(scene.train_cameras)
    return stack.pop(randint(0, len(stack) - 1))


def warm_up(cfg, background):
    """2DGS with 3DGS densification; returns the Gaussian centres."""
    gaussians = D2GaussianModel(sh_degree=3)
    scene = Scene(cfg.image_root, gaussians, cfg.output_path)
    gaussians.training_setup(OPT)
    stack = []
    for iteration in trange(1, 10002, desc="warm-up"):
        cam = next_camera(scene, stack)
        pkg = render(cam, gaussians, background)
        image_loss(pkg["render"], cam.original_image.cuda()).backward()
        with torch.no_grad():
            visible = pkg["visibility_filter"]
            gaussians.max_radii2D[visible] = torch.max(gaussians.max_radii2D[visible], pkg["radii"][visible])
            gaussians.add_densification_stats(pkg["viewspace_points"], visible)
            if iteration > 500 and iteration % 100 == 0:
                gaussians.densify_and_prune(0.0002, 0.05, scene.cameras_extent, 20 if iteration > 3000 else None)
            if iteration % 3000 == 0:
                gaussians.reset_opacity()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
    return gaussians.get_xyz.detach().cpu().numpy()


def gaussian_step_losses(pkg, cam, gaussians, iteration):
    """Losses of the tet-bound Gaussians before pruning (iterations <= 15000)."""
    loss = image_loss(pkg["render"], cam.original_image.cuda())
    rend_normal, surf_normal, surf_normal_expected = pkg["rend_normal"], pkg["surf_normal"], pkg["surf_normal_expected"]
    mask = cam.gt_alpha_mask.mean(dim=0)
    total = loss * 10 + (gaussians.compute_total_loss() + l1_loss(pkg["rend_alpha"], cam.gt_alpha_mask)) * 3

    normal_error = 0.6 * (1 - F.cosine_similarity(rend_normal, surf_normal, dim=0)) + \
        0.4 * (1 - F.cosine_similarity(rend_normal, surf_normal_expected, dim=0))
    normal_loss = LAMBDA_NORMAL * (normal_error * mask).mean()

    prior = cam.normal_prior * pkg["rend_alpha"][0].detach()
    prior_error = (1 - F.cosine_similarity(prior, rend_normal, dim=0)) + \
        (1 - F.cosine_similarity(prior, surf_normal_expected, dim=0))
    prior_loss = LAMBDA_NORMAL_PRIOR * (prior_error * mask)[cam.normal_mask[0]].mean()
    prior_loss += LAMBDA_NORMAL_GRADIENT * normal_gradient_loss(surf_normal, prior)
    total += (normal_loss + prior_loss) * 0.1 if iteration > 7000 else 0
    return total, loss


def tet_vertex_block(cfg, scene, stack, mesh, start):
    """5000 iterations on the tet vertices: silhouette MSE x20 + regulariser x (1 - t/10000)^2 + normal prior,
    t = tet iteration over both blocks (0..9999)."""
    optimizer = AdamUniform([mesh.tet_v], lr=cfg.tet_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 5000, eta_min=1e-4)
    rasterizer = MeshRasterizer(mesh)
    for it in trange(start, start + 5000, desc="tet vertices"):
        cam = next_camera(scene, stack)
        alpha, normal, reg = rasterizer(cam.full_proj_transform.T.unsqueeze(0), it,
                                        [cam.gt_alpha_mask.shape[1], cam.gt_alpha_mask.shape[2]])
        silhouette = F.mse_loss(alpha[..., -1], cam.gt_alpha_mask)
        tet_normal = normal[0].permute(2, 0, 1)
        prior = cam.normal_prior * alpha[..., -1].detach()
        prior_error = (1 - F.cosine_similarity(prior, tet_normal, dim=0)) * cam.gt_alpha_mask.mean(dim=0)
        prior_loss = LAMBDA_NORMAL_PRIOR * prior_error[cam.normal_mask[0]].mean()
        prior_loss += LAMBDA_NORMAL_GRADIENT * normal_gradient_loss(tet_normal, prior)
        loss = silhouette * LAMBDA_IMG + reg * (1 - (it / 10000)) ** 2 + prior_loss
        if it % 100 == 0:
            tqdm.write(f"tet_iter={it:5d} silhouette={silhouette.item() * LAMBDA_IMG:.4f} reg={reg.item():.4f} "
                       f"normal_prior={prior_loss.item():.4f}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()


def train(cfg):
    os.makedirs(cfg.output_path, exist_ok=True)
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    points = warm_up(cfg, background)
    hull = os.path.join(cfg.output_path, "hull.obj")
    write_hull(points, hull)
    torch.cuda.empty_cache()
    mesh = TetMesh(*tetwild_from_hull(hull, cfg.output_path, cfg.tetwild_exec, cfg.final_edge_length))

    gaussians = TetGaussians(sh_degree=3)
    scene = Scene(cfg.image_root, gaussians, cfg.output_path, init_geo=mesh)
    gaussians.training_setup(OPT)
    stack, tet_it = [], 0
    for iteration in trange(30001, desc="gaussians"):
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        cam = next_camera(scene, stack)
        pkg = render(cam, gaussians, background)
        if iteration <= 15000:
            total, loss = gaussian_step_losses(pkg, cam, gaussians, iteration)
        else:
            loss = image_loss(pkg["render"], cam.original_image.cuda())
            total = loss * 10
        total.backward()
        if iteration % 100 == 0:
            tqdm.write(f"iteration={iteration:5d} img_loss={loss.item():.4f} tets={gaussians.tet_elems.shape[0]}")
        with torch.no_grad():
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if iteration == 15000:
                gaussians.prune_low_opacity_gaussians(0.1)
                torch.cuda.empty_cache()
                mesh = TetMesh(gaussians.tet_vets.cpu().numpy(), gaussians.tet_elems.cpu().numpy(),
                               gaussians.surface_vertices.cpu().numpy(), gaussians.surface_triangles.cpu().numpy(),
                               smooth_barrier=OmegaConf.to_container(cfg.smooth_barrier))
        if iteration == 30000:
            gaussians.save_ply(os.path.join(cfg.output_path, "gs/point_cloud/iteration_30000/point_cloud.ply"))
        if iteration in (20000, 25000):
            tet_vertex_block(cfg, scene, stack, mesh, tet_it)
            tet_it += 5000
            gaussians.tet_vets = mesh.tet_v.clone().detach()  # the Gaussians follow the tets
    mesh.export(os.path.join(cfg.output_path, "final"), "final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args, extras = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(extras))
    OmegaConf.resolve(cfg)
    train(cfg)
