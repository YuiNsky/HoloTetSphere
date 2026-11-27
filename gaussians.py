"""The two Gaussian models.

D2GaussianModel   free 2D Gaussians (2DGS) for the warm-up; only their centres are used (convex hull).
TetGaussians      Gaussians bound to the tetrahedra by barycentric coordinates. Before pruning, the opacity
                  of a tet is sigmoid(-mean vertex SDF * kappa) and its scale is fixed by the tet size; at pruning
                  the low-opacity tets are removed, every tet gets 4 Gaussians, and scale and opacity become free.
"""
import os

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from utils import RGB2SH, build_rotation, inverse_sigmoid


def _replace_in_optimizer(optimizer, tensor, name):
    """Swap the parameter of group `name` for `tensor`; its Adam moments restart from zero."""
    for group in optimizer.param_groups:
        if group["name"] == name:
            state = optimizer.state.get(group["params"][0], None)
            if state is not None:
                state["exp_avg"] = torch.zeros_like(tensor)
                state["exp_avg_sq"] = torch.zeros_like(tensor)
                del optimizer.state[group["params"][0]]
            group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            if state is not None:
                optimizer.state[group["params"][0]] = state
            return group["params"][0]


def _mask_in_optimizer(optimizer, mask, names):
    """Keep the rows `mask` of the parameters (and Adam moments) of the groups in `names`."""
    out = {}
    for group in optimizer.param_groups:
        if group["name"] not in names:
            continue
        state = optimizer.state.get(group["params"][0], None)
        if state is not None:
            state["exp_avg"] = state["exp_avg"][mask]
            state["exp_avg_sq"] = state["exp_avg_sq"][mask]
            del optimizer.state[group["params"][0]]
            group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
            optimizer.state[group["params"][0]] = state
        else:
            group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
        out[group["name"]] = group["params"][0]
    return out


class D2GaussianModel:
    """2DGS with its densification (warm-up stage)."""

    def __init__(self, sh_degree=3):
        self.active_sh_degree = sh_degree

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    def create_from_pcd(self, points, colors, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        xyz = torch.tensor(np.asarray(points)).float().cuda()
        features = torch.zeros((xyz.shape[0], 3, 16)).float().cuda()
        features[:, :3, 0] = RGB2SH(torch.tensor(np.asarray(colors)).float().cuda())
        print("Number of points at initialisation : ", xyz.shape[0])
        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 2)
        rots = torch.rand((xyz.shape[0], 4), device="cuda")
        opacities = inverse_sigmoid(0.1 * torch.ones((xyz.shape[0], 1), dtype=torch.float, device="cuda"))
        self._xyz = nn.Parameter(xyz.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((xyz.shape[0]), device="cuda")

    def training_setup(self, opt):
        self.percent_dense = opt["percent_dense"]
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        groups = [
            {"params": [self._xyz], "lr": opt["position_lr"] * self.spatial_lr_scale, "name": "xyz"},
            {"params": [self._features_dc], "lr": opt["feature_lr"], "name": "f_dc"},
            {"params": [self._features_rest], "lr": opt["feature_lr"] / 20.0, "name": "f_rest"},
            {"params": [self._opacity], "lr": opt["opacity_lr"], "name": "opacity"},
            {"params": [self._scaling], "lr": opt["scaling_lr"], "name": "scaling"},
            {"params": [self._rotation], "lr": opt["rotation_lr"], "name": "rotation"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    def _set(self, t):
        self._xyz, self._features_dc, self._features_rest = t["xyz"], t["f_dc"], t["f_rest"]
        self._opacity, self._scaling, self._rotation = t["opacity"], t["scaling"], t["rotation"]

    def reset_opacity(self):
        opacities = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        self._opacity = _replace_in_optimizer(self.optimizer, opacities, "opacity")

    def prune_points(self, mask):
        keep = ~mask
        self._set(_mask_in_optimizer(self.optimizer, keep, ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")))
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

    def densification_postfix(self, new):
        out = {}
        for group in self.optimizer.param_groups:
            ext = new[group["name"]]
            state = self.optimizer.state.get(group["params"][0], None)
            if state is not None:
                state["exp_avg"] = torch.cat((state["exp_avg"], torch.zeros_like(ext)), dim=0)
                state["exp_avg_sq"] = torch.cat((state["exp_avg_sq"], torch.zeros_like(ext)), dim=0)
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext), dim=0).requires_grad_(True))
                self.optimizer.state[group["params"][0]] = state
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], ext), dim=0).requires_grad_(True))
            out[group["name"]] = group["params"][0]
        self._set(out)
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")

    def _subset(self, mask, repeat=1):
        return {k: getattr(self, a)[mask].repeat(repeat, *([1] * (getattr(self, a).dim() - 1)))
                for k, a in (("xyz", "_xyz"), ("f_dc", "_features_dc"), ("f_rest", "_features_rest"),
                             ("opacity", "_opacity"), ("scaling", "_scaling"), ("rotation", "_rotation"))}

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        padded_grad = torch.zeros((self._xyz.shape[0]), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected = torch.where(padded_grad >= grad_threshold, True, False)
        selected = torch.logical_and(selected, torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)
        stds = self.get_scaling[selected].repeat(N, 1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation(self._rotation[selected]).repeat(N, 1, 1)
        new = self._subset(selected, N)
        new["xyz"] = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected].repeat(N, 1)
        new["scaling"] = torch.log(self.get_scaling[selected].repeat(N, 1) / (0.8 * N))
        self.densification_postfix(new)
        self.prune_points(torch.cat((selected, torch.zeros(N * selected.sum(), device="cuda", dtype=bool))))

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected = torch.logical_and(selected, torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)
        self.densification_postfix(self._subset(selected))

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True)
        self.denom[update_filter] += 1


def surface_of_tets(tets):
    """Boundary triangles of a tet mesh: (surface vertex ids, triangles in local ids), orientation kept."""
    tris = np.vstack([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    _, first, counts = np.unique(np.sort(tris, axis=1), axis=0, return_index=True, return_counts=True)
    once = first[counts == 1]
    surface_vertices = np.unique(tris[once])
    return surface_vertices, np.searchsorted(surface_vertices, tris[once])


class TetGaussians:
    def __init__(self, sh_degree=3, target_gaussians_after_prune=4):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self.n_gaussians_per_tet = 1
        self.target_gaussians_after_prune = target_gaussians_after_prune
        self.sdf_scale = 1.0
        self.opacity_steepness = nn.Parameter(torch.tensor(10.0))  # kappa
        self.scale_is_learnable = False
        self.opacity_is_learnable = False
        self._cached_edges = None
        self._cached_edge_lengths = None

    # ---- Gaussian attributes -----------------------------------------------------------------
    @property
    def get_scaling(self):
        if self.scale_is_learnable:
            return torch.exp(self._scaling)
        return torch.exp(torch.log(torch.stack([self.scale_factor, self.scale_factor], dim=-1) + 1e-6))

    @property
    def get_rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def get_xyz(self):
        n = len(self.tet_elems)
        bary = torch.softmax(self._barycentric_coords, dim=-1).view(n, self.n_gaussians_per_tet, 4, 1)
        corners = self.tet_vets[self.tet_elems].unsqueeze(1).expand(-1, self.n_gaussians_per_tet, -1, -1)
        return (corners * bary).sum(dim=2).view(-1, 3)

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        if self.opacity_is_learnable:
            return torch.sigmoid(self._opacity)
        sdf = self._vertex_sdf[self.tet_elems].mean(dim=1)
        kappa = torch.clamp(self.sdf_scale * self.opacity_steepness, 1.0, 50.0)  # kappa' = s * kappa in [1, 50]
        opacity = torch.sigmoid(-sdf * kappa)
        if self.n_gaussians_per_tet > 1:
            opacity = opacity.unsqueeze(1).expand(-1, self.n_gaussians_per_tet, -1).reshape(-1, 1)
        return opacity

    def compute_tet_gs(self):
        """Fixed scale of every Gaussian: 0.65 x mean corner-to-centroid distance of its tet (/ sqrt(n) if n > 1)."""
        corners = self.tet_vets[self.tet_elems].detach()
        avg_distance = torch.norm(corners - corners.mean(dim=1).unsqueeze(1), dim=-1).mean(dim=1)
        if self.n_gaussians_per_tet > 1:
            scale = avg_distance * 0.65 * (1.0 / np.sqrt(self.n_gaussians_per_tet))
        else:
            scale = avg_distance * 0.65
        self.scale_factor = scale.unsqueeze(1).expand(-1, self.n_gaussians_per_tet).reshape(-1).detach()

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def _set_surface(self):
        vid, fid = surface_of_tets(self.tet_elems.cpu().numpy())
        self.surface_vertices = torch.tensor(vid, device="cuda", dtype=torch.long)
        self.surface_triangles = torch.tensor(fid, device="cuda", dtype=torch.long)

    def create_from_geo(self, geometry):
        self.tet_vets = geometry.tet_v.clone().detach()
        self.tet_elems = geometry.tet_elem.clone().detach()
        self._set_surface()
        n, nv = len(self.tet_elems), len(self.tet_vets)
        print(f"Creating {n} Gaussians for {n} tetrahedra")
        features = torch.zeros((n, 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = torch.tensor(np.random.random((n, 3)) / 255.0).float().cuda()
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._vertex_sdf = nn.Parameter((torch.ones((nv, 1), dtype=torch.float, device="cuda") * 0.3).requires_grad_(True))
        self._rotation = nn.Parameter(torch.rand((n, 4), device="cuda").requires_grad_(True))
        bary = torch.zeros((n, 4), device="cuda")
        bary += torch.randn_like(bary) * 0.2  # near the tet centroid
        self._barycentric_coords = nn.Parameter(bary.requires_grad_(True))
        self.compute_tet_gs()

    def training_setup(self, opt):
        groups = [
            {"params": [self._features_dc], "lr": opt["feature_lr"], "name": "f_dc"},
            {"params": [self._features_rest], "lr": opt["feature_lr"] / 20.0, "name": "f_rest"},
            {"params": [self._vertex_sdf], "lr": 0.01, "name": "vertex_sdf"},
            {"params": [self._barycentric_coords], "lr": 0.001, "name": "barycentric"},
            {"params": [self._rotation], "lr": opt["rotation_lr"], "name": "rotation"},
            {"params": [self.opacity_steepness], "lr": 0.01, "name": "opacity_steepness"},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)

    # ---- SDF regularisers (before pruning) ---------------------------------------------------
    def compute_total_loss(self, eikonal_weight=0.01, smooth_weight=0.001):
        """Eikonal + smoothness of the vertex SDF over the unique tet edges."""
        if self._cached_edges is None:
            pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], device=self.tet_elems.device)
            self._cached_edges = torch.unique(torch.sort(self.tet_elems[:, pairs].reshape(-1, 2), dim=1)[0], dim=0)
        e = self._cached_edges
        if self._cached_edge_lengths is None:
            self._cached_edge_lengths = torch.norm(self.tet_vets[e[:, 1]] - self.tet_vets[e[:, 0]], dim=1, keepdim=True) + 1e-8
        sdf_diff = self._vertex_sdf[e[:, 1]] - self._vertex_sdf[e[:, 0]]
        eikonal = ((torch.abs(sdf_diff / self._cached_edge_lengths) - 1.0).pow(2)).mean() * eikonal_weight
        smooth = (self._vertex_sdf[e[:, 0]] - self._vertex_sdf[e[:, 1]]).pow(2).mean() * smooth_weight
        return eikonal + smooth

    # ---- pruning (iteration 15000) -----------------------------------------------------------
    def prune_low_opacity_gaussians(self, threshold):
        """Remove the tets whose opacity is below `threshold`, put 4 Gaussians in every remaining tet, then make
        scale and opacity free parameters."""
        with torch.no_grad():
            valid = self.get_opacity.squeeze().view(-1, self.n_gaussians_per_tet).mean(dim=1) >= threshold
        print(f"Pruning {(~valid).sum().item()} of {len(valid)} tetrahedra (opacity < {threshold})")
        if valid.sum().item() == 0:
            print("All tetrahedra would be pruned; skipping prune to keep the mesh valid.")
            return
        if valid.sum() < len(valid):
            kept = self.tet_elems[valid]
            used = torch.unique(kept)
            vertex_map = torch.full((len(self.tet_vets),), -1, dtype=torch.long, device="cuda")
            vertex_map[used] = torch.arange(len(used), device="cuda")
            self.tet_vets = self.tet_vets[used]
            for group in self.optimizer.param_groups:
                if group["name"] == "vertex_sdf":
                    state = self.optimizer.state.get(group["params"][0], None)
                    if state is not None:
                        state["exp_avg"] = state["exp_avg"][used]
                        state["exp_avg_sq"] = state["exp_avg_sq"][used]
                        del self.optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(self._vertex_sdf[used].requires_grad_(True))
                    if state is not None:
                        self.optimizer.state[group["params"][0]] = state
                    self._vertex_sdf = group["params"][0]
            self.tet_elems = vertex_map[kept]
            per_gaussian = valid.unsqueeze(1).expand(-1, self.n_gaussians_per_tet).reshape(-1)
            t = _mask_in_optimizer(self.optimizer, per_gaussian, ("f_dc", "f_rest", "barycentric", "rotation"))
            self._features_dc, self._features_rest = t["f_dc"], t["f_rest"]
            self._barycentric_coords, self._rotation = t["barycentric"], t["rotation"]
            self.compute_tet_gs()
            self._cached_edges = self._cached_edge_lengths = None
            self._set_surface()
            print(f"Remaining: {len(self.tet_elems)} tetrahedra, {len(self.tet_vets)} vertices")
            torch.cuda.empty_cache()
        if self.n_gaussians_per_tet < self.target_gaussians_after_prune:
            self._densify_gaussians_per_tet()
        self._make_scale_and_opacity_learnable()

    def _densify_gaussians_per_tet(self):
        """1 -> target_gaussians_after_prune Gaussians per tet; the new ones copy the first one (colour, rotation)
        and sit near the centroid."""
        n, cur = len(self.tet_elems), self.n_gaussians_per_tet
        add = self.target_gaussians_after_prune - cur
        new_bary = torch.ones((n, add, 4), device="cuda") * 0.25
        new_bary += torch.randn_like(new_bary) * 0.1

        def grow(p, extra=None):
            p = p.view(n, cur, *p.shape[1:])
            extra = p[:, 0:1].expand(-1, add, *([-1] * (p.dim() - 2))) if extra is None else extra
            return torch.cat([p, extra], dim=1).reshape(-1, *p.shape[2:])

        self._features_dc = _replace_in_optimizer(self.optimizer, grow(self._features_dc), "f_dc")
        self._features_rest = _replace_in_optimizer(self.optimizer, grow(self._features_rest), "f_rest")
        self._rotation = _replace_in_optimizer(self.optimizer, grow(self._rotation), "rotation")
        self._barycentric_coords = _replace_in_optimizer(self.optimizer, grow(self._barycentric_coords, new_bary),
                                                         "barycentric")
        self.n_gaussians_per_tet = self.target_gaussians_after_prune
        self.compute_tet_gs()
        print(f"Densified to {len(self._features_dc)} Gaussians ({self.n_gaussians_per_tet} per tet)")
        torch.cuda.empty_cache()

    def _make_scale_and_opacity_learnable(self):
        with torch.no_grad():
            log_scales = torch.log(self.get_scaling)
        self._scaling = nn.Parameter(log_scales.clone().requires_grad_(True))
        self.optimizer.add_param_group({"params": [self._scaling], "lr": 0.005, "name": "scaling"})
        self.scale_is_learnable = True
        self.scale_factor = None
        with torch.no_grad():
            logit_opacities = inverse_sigmoid(self.get_opacity)
        self._opacity = nn.Parameter(logit_opacities.clone().requires_grad_(True))
        self.optimizer.add_param_group({"params": [self._opacity], "lr": 0.05, "name": "opacity"})
        self.opacity_is_learnable = True

    # ---- output ------------------------------------------------------------------------------
    def save_ply(self, path):
        """point_cloud.ply (3DGS layout, 2 scales) + the tet binding needed to reload the model."""
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        xyz = self.get_xyz.detach().cpu().numpy()
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        with torch.no_grad():
            opacities = self.get_opacity.cpu().numpy()
            scale = self.get_scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
                 + [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity", "scale_0", "scale_1"]
                 + [f"rot_{i}" for i in range(4)])
        elements = np.empty(xyz.shape[0], dtype=[(n, "f4") for n in names])
        elements[:] = list(map(tuple, np.concatenate((xyz, np.zeros_like(xyz), f_dc, f_rest, opacities, scale, rotation), axis=1)))
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)
        for name, value in (("tet_vertices", self.tet_vets), ("tet_elements", self.tet_elems),
                            ("vertex_sdf", self._vertex_sdf), ("barycentric_coords", self._barycentric_coords),
                            ("scaling", self._scaling), ("opacity", self._opacity)):
            np.save(f"{d}/{name}.npy", value.detach().cpu().numpy())
        for name, value in (("n_gaussians_per_tet", self.n_gaussians_per_tet),
                            ("target_gaussians_after_prune", self.target_gaussians_after_prune),
                            ("scale_is_learnable", self.scale_is_learnable),
                            ("opacity_is_learnable", self.opacity_is_learnable)):
            np.save(f"{d}/{name}.npy", np.array([value]))
