"""Tetrahedral mesh: initialisation (convex hull -> isotropic remesh -> TetWild), the optimised vertex positions with
their regulariser, the silhouette/normal rasteriser of its boundary, and export."""
import glob
import os
import subprocess

import pypgo  # before open3d (TBB symbol clash)
import numpy as np
import nvdiffrast.torch as dr
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh

from energies import SmoothnessBarrierEnergy


def write_hull(points, path):
    """Convex hull of the warm-up Gaussian centres, scaled by 1.1 about its centre, as an ASCII obj."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    hull, _ = pcd.compute_convex_hull()
    hull.scale(1.1, center=hull.get_center())
    o3d.io.write_triangle_mesh(path, hull, write_ascii=True)


def tetwild_from_hull(hull_path, work_dir, tetwild_exec, final_edge_length):
    """Isotropic remesh of the hull (edge length final_edge_length * sqrt(area / 10)), then TetWild (epsilon 0.001)
    with as many target vertices as the remeshed surface has. Returns (vertices float32, tets int32)."""
    hull = trimesh.load(hull_path)
    edge = final_edge_length * np.sqrt(hull.area / 10)
    print(f"edge length: {final_edge_length} (adaptive {edge:.5f})")
    tri = pypgo.create_trimeshgeo(np.copy(hull.vertices).astype(np.float32).flatten(),
                                  np.copy(hull.faces).astype(np.int32).flatten())
    tri = pypgo.mesh_isotropic_remeshing(tri, edge, 5, 180)
    tri_v = pypgo.trimeshgeo_get_vertices(tri).reshape(-1, 3)
    surface = os.path.join(work_dir, "hull_remeshed.obj")
    trimesh.Trimesh(vertices=tri_v, faces=pypgo.trimeshgeo_get_triangles(tri).reshape(-1, 3)).export(surface)
    out = os.path.join(work_dir, "tetwild.msh")
    for stale in glob.glob(out + "*"):
        os.remove(stale)
    subprocess.run([tetwild_exec, "--input", surface, "--output", out, "--targeted-num-v", str(tri_v.shape[0]),
                    "--epsilon", "0.001", "--is-quiet"], check=True)
    v, t = np.load(out + "_VO.npy").astype(np.float32), np.load(out + "_TO.npy").astype(np.int32)
    print(f"TetWild: {v.shape[0]} vertices, {t.shape[0]} tets")
    return v, t


class TetMesh(torch.nn.Module):
    """Tet vertices (the optimised parameter), tets, boundary triangles and, once the surface is fixed, the
    smoothness/barrier regulariser."""

    def __init__(self, v, t, surface_vid=None, surface_fid=None, smooth_barrier=None):
        super().__init__()
        self.tet_v = torch.nn.Parameter(torch.from_numpy(v).to(torch.float32).cuda(), requires_grad=True)
        self.tet_elem = torch.from_numpy(t).to(torch.int32).cuda()
        self.elem_np = t
        self.energy = None
        if surface_vid is not None:
            self.surface_vid = torch.from_numpy(surface_vid).to(torch.int32).cuda()
            self.surface_fid = torch.from_numpy(surface_fid).to(torch.int32).cuda()
            self.surface_fid_np = surface_fid
            self.surface_vid_np = surface_vid
            self.energy = SmoothnessBarrierEnergy(v, t, **smooth_barrier)

    def vertex_normals(self, v_pos):
        i0, i1, i2 = (self.surface_fid[:, k].long() for k in range(3))
        face_normals = torch.cross(v_pos[i1] - v_pos[i0], v_pos[i2] - v_pos[i0], dim=1)
        n = torch.zeros_like(v_pos)
        for i in (i0, i1, i2):
            n.scatter_add_(0, i[:, None].repeat(1, 3), face_normals)
        n = torch.where(torch.sum(n * n, -1, keepdim=True) > 1e-20, n, torch.as_tensor([0.0, 0.0, 1.0]).to(n))
        return F.normalize(n, dim=1)

    def export(self, path, name):
        """<name>_surface_mesh.obj, <name>_vtx.npy, <name>_elem.npy"""
        os.makedirs(path, exist_ok=True)
        v = self.tet_v.clone().detach().cpu().numpy()
        trimesh.Trimesh(vertices=v[self.surface_vid_np].copy(), faces=self.surface_fid_np.copy()).export(
            os.path.join(path, f"{name}_surface_mesh.obj"))
        np.save(os.path.join(path, f"{name}_vtx.npy"), v)
        np.save(os.path.join(path, f"{name}_elem.npy"), self.elem_np)


class MeshRasterizer:
    """Antialiased silhouette and interpolated vertex normals of the boundary of a TetMesh (nvdiffrast)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.glctx = dr.RasterizeCudaContext()
        self.ones = torch.ones([mesh.surface_vid.shape[0], 1]).cuda()

    def __call__(self, mvp, iter_num, resolution):
        m = self.mesh
        reg = m.energy(m.tet_v, iter_num)
        v_pos, tri = m.tet_v[m.surface_vid], m.surface_fid
        pos_clip = torch.matmul(torch.cat([v_pos, self.ones], axis=1), mvp.transpose(1, 2))
        rast, _ = dr.rasterize(self.glctx, pos_clip, tri, resolution=resolution, grad_db=False)
        alpha = torch.clamp(rast[..., -1:], 0, 1)
        alpha = dr.antialias(alpha.contiguous(), rast, pos_clip, tri, topology_hash=None, pos_gradient_boost=1.0)
        normal, _ = dr.interpolate(m.vertex_normals(v_pos)[None, ...], rast, tri)
        return alpha, normal, reg
