# HoloTetSphere: Unified TetSphere Mesh Reconstruction for Physical Simulations

[![arXiv](https://img.shields.io/badge/arXiv-2607.08398-b31b1b.svg)](https://arxiv.org/abs/2607.08398)
![ECCV 2026 Spotlight](https://img.shields.io/badge/ECCV%202026-Spotlight-blue.svg)
[![Project page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://yuinsky.github.io/HoloTetSphere/)

![teaser](assets/teaser.png)

HoloTetSphere reconstructs a single connected, watertight tetrahedral mesh from multi-view images, with 2D Gaussians bound
to its tetrahedra. Instead of many separate spheres (TetSphere), it starts from one tetrahedralised convex hull and carves
the topology during optimisation, so the result can be used directly in physical simulation.

The [project page](https://yuinsky.github.io/HoloTetSphere/) shows simulation videos and our extended version, which
also estimates the material of the object from images.

## Method

![pipeline](assets/pipeline.png)

1. **Initialization**: 2D Gaussian Splatting warm-up on the views; the convex hull of the Gaussian centres, scaled by 1.1,
   is remeshed and tetrahedralised with TetWild. One Gaussian is coupled to every tetrahedron.
2. **Differentiable topology optimization**: a vertex SDF gives every tetrahedron an opacity σ(−κ · mean SDF); RGB, mask,
   SDF and normal losses supervise it from the views. Tetrahedra with opacity < 0.1 are then removed, every remaining
   tetrahedron gets 4 Gaussians, and the Gaussians keep being optimized.
3. **Coupled geometry optimization**: the tet vertices are optimized against the silhouettes and the normal prior, with a
   barrier against inverted elements, weighted bi-harmonic and HC-Laplacian smoothing, and normal-consistency and
   curvature terms. The Gaussians follow the vertices through their barycentric coordinates.

## Physical simulation

![simulation](assets/simulation.png)

The reconstructed meshes are single connected tetrahedral meshes and can be simulated as they are; TetSphere's
reconstructions are collections of spheres that fall apart.

## Installation

Tested on Ubuntu 22.04, CUDA 11.8, Python 3.10, PyTorch 2.1.0 and an RTX 4090.

```bash
sudo apt install build-essential libgmp-dev libmpfr-dev libboost-dev libcgal-dev
conda create -n holotet python=3.10 && conda activate holotet
conda install -c conda-forge "cmake>=3.28" ninja pybind11 tbb tbb-devel mkl mkl-devel mkl-include
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install numpy==1.26.4 pillow plyfile trimesh==4.2.0 open3d==0.19.0 omegaconf tqdm scikit-build
pip install git+https://github.com/NVlabs/nvdiffrast.git
pip install submodules/diff-surfel-rasterization submodules/simple-knn
git clone --recursive https://github.com/bohanwang/libpgo && pip install ./libpgo
pip install -e tssplat_ext
git clone --recursive https://github.com/gmh14/TetWild
cmake -S TetWild -B TetWild/build -DCMAKE_BUILD_TYPE=Release && cmake --build TetWild/build -j
```
TetWild has to be the [TetSphere Splatting fork](https://github.com/gmh14/TetWild), which writes the `*_VO.npy` / `*_TO.npy`
files read by `tetmesh.py`.

## Usage

```bash
python train.py --config config.yaml tetwild_exec=TetWild/build/TetWild
python train.py --config config.yaml expr_name=<name> image_root=<input folder> output_path=<output folder> tetwild_exec=...
```

Input folder: `transforms_train.json` (camera-to-world matrices and `camera_angle_x`, NeRF-synthetic convention),
`img_rgba_<k>.png` (RGBA views), `normals/img_rgba_<k>.png` (monocular normal maps, e.g. from
[StableNormal](https://github.com/Stable-X/StableNormal)) and, optionally, `points3d.ply` (initial points of the warm-up).

Output:
- `final/final_surface_mesh.obj`, `final/final_vtx.npy`, `final/final_elem.npy`: the tetrahedral mesh and its boundary;
- `gs/point_cloud/iteration_30000/`: the Gaussians (`point_cloud.ply`) and their binding to the tetrahedra.

The example (`test_data/BALANCING_CACTUS`, 108 views) takes about 20 minutes on an RTX 4090 and about 6 GB of GPU memory.

| file | content |
|---|---|
| `train.py` | the pipeline and its losses |
| `scene.py` | input views, cameras, normal prior |
| `gaussians.py` | 2DGS warm-up model; tet-bound Gaussians (SDF opacity, pruning) |
| `render.py` | 2DGS surfel rasterisation |
| `tetmesh.py` | convex hull → remesh → TetWild; tet vertices; silhouette/normal rasteriser; export |
| `energies.py` | barrier + smoothness, two-stage HC-Laplacian, normal consistency, mean curvature |
| `utils.py` | camera matrices, L1/SSIM, AdamUniform |
| `config.yaml` | paths and settings |
| `submodules/`, `tssplat_ext/` | CUDA extensions: 2DGS rasteriser, simple-knn, `tet_spheres` |

## Example data

`test_data/BALANCING_CACTUS/` contains views rendered from *Balancing Cactus* of
[Google Scanned Objects](https://goo.gle/scanned-objects) (CC BY 4.0) and their predicted normal maps.

## Citation

```bibtex
@article{dai2026holotetsphere,
  title   = {HoloTetSphere: Unified TetSphere Mesh Reconstruction for Physical Simulations},
  author  = {Dai, YaQiao and Yi, Renjiao and Gao, Zhirui and Chen, Wei and Xu, Kai and Zhu, Chenyang},
  journal = {arXiv preprint arXiv:2607.08398},
  year    = {2026}
}
```

## Acknowledgements

The tetrahedral geometry, its barrier and smoothness energies and the `tet_spheres` extension are from
[TetSphere Splatting](https://github.com/gmh14/tssplat). The Gaussian rasteriser and parts of the Gaussian code are from
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). Remeshing uses
[libpgo](https://github.com/bohanwang/libpgo), tetrahedralisation [TetWild](https://github.com/Yixin-Hu/TetWild) and
mesh rasterisation [nvdiffrast](https://github.com/NVlabs/nvdiffrast).

## License

Non-commercial use only; see [LICENSE](LICENSE). The Gaussian rasteriser and simple-knn keep their own license.
