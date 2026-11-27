"""Geometric regulariser of the tet-vertex stage:
barrier (non-inversion) + bi-harmonic smoothness (tet_spheres native extension of TetSphere Splatting, the smoothness
gradient on surface vertices scaled by 0.01) + two-stage HC-Laplacian smoothing of the surface (stage 1 keeps only
the outward normal displacement, stage 2 keeps all) + normal consistency x10 + mean curvature x10."""
import math

import numpy as np
import torch
from tet_spheres import tet_spheres_ext

STAGE1_ITERATIONS = 5000   # HC stage 1 for tet iterations [0, 5000), stage 2 afterwards
SURFACE_SMOOTH_SCALE = 0.01
HC_BETA = 0.5
HC_ITERATIONS = 3


class SmoothnessBarrierFunc(torch.autograd.Function):
    @staticmethod
    def forward(x, tet_sp, c1, c2, order):
        return tet_spheres_ext.forward(x, tet_sp, c1, c2, order)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, tet_sp, c1, c2, order = inputs
        ctx.save_for_backward(x)
        ctx.constants = (tet_sp, c1, c2, order)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None, None
        (x,) = ctx.saved_tensors
        tet_sp, c1, c2, order = ctx.constants
        return tet_spheres_ext.backward(grad_output, x, tet_sp, c1, c2, int(order)), None, None, None, None


def surface_vertex_normals(v, faces, surface_vertices):
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    face_normals = torch.nn.functional.normalize(torch.cross(v1 - v0, v2 - v0, dim=1), dim=1)
    normals = torch.zeros(v.shape[0], 3, device=v.device)
    for k in range(3):
        normals.scatter_add_(0, faces[:, k].unsqueeze(1).expand(-1, 3), face_normals)
    return torch.nn.functional.normalize(normals[surface_vertices], dim=1)


def filter_displacement(displacement, normals, stage):
    normal_component = (displacement * normals).sum(dim=1, keepdim=True)
    normal_disp = normal_component * normals
    tangent_disp = displacement - normal_disp
    if stage == 1:
        normal_disp = normal_disp * (normal_component > 0).float()  # only push outward (fill dents)
    return tangent_disp + normal_disp


class SimpleHCFunc(torch.autograd.Function):
    """HC-Laplacian smoothing (with the squared uniform Laplacian L2) of the surface; energy = 0.5 |P_k - P_0|^2.
    The backward differentiates the linear part only (the normal filter is treated as the identity)."""

    @staticmethod
    def _iterate(P, normals, L2, stage):
        history = [P.clone()]
        for _ in range(HC_ITERATIONS):
            s = torch.stack([torch.sparse.mm(L2, P[:, d].unsqueeze(-1)).squeeze(-1) for d in range(3)], dim=1)
            delta = s - P
            dif = torch.stack([torch.sparse.mm(L2, delta[:, d].unsqueeze(-1)).squeeze(-1) for d in range(3)], dim=1)
            P = P + filter_displacement(s - (HC_BETA * delta - (1 - HC_BETA) * dif) - P, normals, stage)
            history.append(P.clone())
        return P, history

    @staticmethod
    def forward(ctx, x, energy, stage):
        ctx.save_for_backward(x)
        ctx.energy, ctx.stage = energy, stage
        P0 = x[energy.surface_vertices].clone()
        normals = surface_vertex_normals(x, energy.surface_faces, energy.surface_vertices)
        P, _ = SimpleHCFunc._iterate(P0.clone(), normals, energy.L2, stage)
        return 0.5 * torch.sum((P - P0) ** 2)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        e, stage = ctx.energy, ctx.stage
        P0 = x[e.surface_vertices].clone()
        normals = surface_vertex_normals(x, e.surface_faces, e.surface_vertices)
        P, _ = SimpleHCFunc._iterate(P0.clone(), normals, e.L2, stage)
        displacement = P - P0
        grad_P = (grad_output * displacement).clone()
        for _ in range(HC_ITERATIONS):
            grad_P = torch.stack([HC_BETA * grad_P[:, d]
                                  - (1 - HC_BETA) * torch.sparse.mm(e.L2.t(), grad_P[:, d].unsqueeze(-1)).squeeze(-1)
                                  + (1 - HC_BETA) * torch.sparse.mm(e.L4, grad_P[:, d].unsqueeze(-1)).squeeze(-1)
                                  for d in range(3)], dim=1)
        grad = torch.zeros(x.shape[0], 3, device=x.device)
        grad[e.surface_vertices] = grad_P + (-grad_output * displacement)
        return grad, None, None


class SmoothnessBarrierEnergy(torch.nn.Module):
    def __init__(self, tet_v, tet_f, smooth_eng_coeff, barrier_coeff, increase_order_iter):
        super().__init__()
        self.smooth_eng_coeff, self.barrier_coeff, self.increase_order_iter = smooth_eng_coeff, barrier_coeff, increase_order_iter
        self.tet_sp = tet_spheres_ext.TetSpheres(tet_v.flatten().astype(np.float32), tet_f.flatten().astype(np.int32))
        nv = tet_v.shape[0]
        faces = torch.from_numpy(tet_f).long().cuda()

        # boundary triangles of the tet mesh (orientation kept) and their vertices
        all_faces = faces[:, torch.tensor([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], device="cuda")].view(-1, 3)
        s = torch.sort(all_faces, dim=1)[0]
        _, inverse, counts = torch.unique(s[:, 0] * (nv ** 2) + s[:, 1] * nv + s[:, 2], return_inverse=True,
                                          return_counts=True)
        self.surface_faces = all_faces[counts[inverse] == 1]
        self.surface_vertices = torch.unique(self.surface_faces.flatten())
        ns = self.surface_vertices.shape[0]

        # uniform Laplacian of the surface (row-normalised adjacency), its square and fourth power
        local = torch.zeros(nv, dtype=torch.long, device="cuda")
        local[self.surface_vertices] = torch.arange(ns, device="cuda")
        lf = local[self.surface_faces]
        edges = torch.cat([lf[:, [0, 1]], lf[:, [1, 2]], lf[:, [2, 0]]], dim=0)
        edges = torch.cat([edges, edges.flip(1)], dim=0)
        degree = torch.zeros(ns, device="cuda", dtype=torch.float32)
        degree.scatter_add_(0, edges[:, 0], torch.ones(edges.shape[0], device="cuda"))
        indices = torch.cat([edges.t(), torch.arange(ns, device="cuda").repeat(2, 1)], dim=1)
        values = torch.cat([torch.ones(edges.shape[0], device="cuda") / degree[edges[:, 0]], torch.zeros(ns, device="cuda")])
        self.L = torch.sparse_coo_tensor(indices, values, (ns, ns), device="cuda").coalesce()
        self.L2 = torch.sparse.mm(self.L, self.L)
        self.L4 = torch.sparse.mm(self.L2, self.L2)

        flags = torch.zeros(nv, device="cuda")
        flags[self.surface_vertices] = 1.0
        self.smooth_grad_scale = (1.0 - flags + flags * SURFACE_SMOOTH_SCALE).view(-1, 1)

        # pairs of surface triangles sharing an edge (normal consistency)
        f = self.surface_faces
        e = torch.cat([torch.stack([f[:, 0], f[:, 1]], dim=1), torch.stack([f[:, 1], f[:, 2]], dim=1),
                       torch.stack([f[:, 2], f[:, 0]], dim=1)], dim=0)
        keys = torch.min(e, dim=1)[0] * (f.max().item() + 1) + torch.max(e, dim=1)[0]
        sorted_keys, order = torch.sort(keys)
        face_ids = torch.arange(f.shape[0], device="cuda").repeat(3)[order]
        dup = sorted_keys[:-1] == sorted_keys[1:]
        self.adjacent_pairs = torch.stack([face_ids[:-1][dup], face_ids[1:][dup]], dim=1).unique(dim=0)

    def coeff_scheduler(self, it):
        m = math.pow(2, abs(math.sin(min(it / 300.0 / 4 * 0.5 * math.pi, 0.5 * math.pi))) * 4)  # 1 -> 16 by it 600
        return self.smooth_eng_coeff * m, self.barrier_coeff * m

    def forward(self, x, it):
        c1, c2 = self.coeff_scheduler(it)
        order = 4 if it > self.increase_order_iter else 2
        eng_barr = SmoothnessBarrierFunc.apply(x, self.tet_sp, 0, c2, order)
        x_smooth = x.clone().requires_grad_(True)
        x_smooth.register_hook(lambda grad: grad * self.smooth_grad_scale)
        eng_smoo = SmoothnessBarrierFunc.apply(x_smooth, self.tet_sp, c1, 0, order)
        stage = 1 if it < STAGE1_ITERATIONS else 2
        hc = SimpleHCFunc.apply(x, self, stage)

        v = x[self.surface_faces]
        n = torch.nn.functional.normalize(torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1), dim=1, eps=1e-8)
        cos = (n[self.adjacent_pairs[:, 0]] * n[self.adjacent_pairs[:, 1]]).sum(dim=1).clamp(-1.0, 1.0)
        normal_energy = (1.0 - cos).mean() * 10

        P = x[self.surface_vertices]
        lap = torch.zeros_like(P)
        for d in range(3):
            lap[:, d] = torch.sparse.mm(self.L, P[:, d].unsqueeze(-1)).squeeze(-1)
        curvature_energy = (lap ** 2).sum(dim=1).mean() * 10

        return eng_barr + eng_smoo + (hc + normal_energy + curvature_energy)
