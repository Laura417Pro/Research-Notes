import argparse
import csv
from pathlib import Path


def evaluate(cli):
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree
    import torch
    from eval_epufm import pcd_upsample
    from models.rin import Denoiser_backbone
    from models.utils import normalize_point_cloud, set_seed

    set_seed(cli.seed)
    model = Denoiser_backbone(num_x=1024, z_dim=512, k=16).cuda().eval().requires_grad_(False)
    checkpoint = torch.load(str(cli.checkpoint), map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict({name.removeprefix('model.'): value for name, value in state.items()})
    saved = torch.load(str(cli.cdf), map_location='cpu')
    cdf = np.asarray(saved['cdf'], dtype=np.float64)
    if cdf.ndim != 1 or len(cdf) < 2 or not np.isfinite(cdf).all() or np.any(np.diff(cdf) < 0):
        raise ValueError('Expected a finite, monotonically increasing schedule CDF')
    if not np.allclose([cdf[0], cdf[-1]], [0, 1]):
        raise ValueError('Expected a schedule CDF spanning 0 to 1')
    times = np.interp(np.linspace(0, 1, 7), cdf, np.linspace(0, 1, len(cdf)))
    settings = argparse.Namespace(up_rate=4, num_points=256, patch_rate=3, step=6, bd=False,
                                  bp=cli.manifold, mid_ode=False, truncate_distance=True)

    test = cli.project / 'data' / ('PU-GAN' if cli.dataset == 'pugan' else 'PU1K') / 'test'
    mesh_dir = cli.mesh_dir or (test if cli.dataset == 'pugan' else test / 'original_meshes')
    meshes = sorted(mesh_dir.glob('*.off'))
    expected = 27 if cli.dataset == 'pugan' else 127
    if len(meshes) != expected:
        raise ValueError(f'Expected {expected} OFF test meshes in {mesh_dir}, found {len(meshes)}')
    default_input = test / 'input_2048' / 'input_2048'
    default_gt = test / 'input_2048' / 'gt_8192'
    input_dir = cli.input_dir or (default_input if cli.dataset == 'pu1k' and default_input.is_dir() else None)
    gt_dir = cli.gt_dir or (default_gt if cli.dataset == 'pu1k' and cli.rate == 4 and default_gt.is_dir() else None)
    print(f'{cli.dataset} {cli.rate}x benchmark: input={input_dir or "mesh sampling"}; gt={gt_dir or "mesh sampling"}')
    output = cli.out / 'predictions'
    output.mkdir()
    rows = []

    def points(path, mesh, count, seed):
        if path is None:
            o3d.utility.random.seed(seed)
            cloud = np.asarray(mesh.sample_points_poisson_disk(count).points)
        else:
            cloud = np.loadtxt(path, ndmin=2)[:, :3]
        if cloud.shape != (count, 3) or not np.isfinite(cloud).all():
            raise ValueError(f'Expected {count} finite XYZ rows from {path or "mesh"}, got {cloud.shape}')
        return cloud

    for index, path in enumerate(meshes):
        name = path.with_suffix('.xyz').name
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not mesh.has_triangles():
            raise ValueError(f'Unable to read triangular mesh {path}')
        sparse = points(input_dir / name if input_dir else None, mesh, 2048, cli.seed + index)
        truth = points(gt_dir / name if gt_dir else None, mesh, 2048 * cli.rate, cli.seed + expected + index)
        pred = torch.from_numpy(sparse.copy()).to(device='cuda', dtype=torch.float32).T[None].contiguous()
        for _ in range(2 if cli.rate == 16 else 1):
            norm, center, radius = normalize_point_cloud(pred)
            pred = center + pcd_upsample(settings, model, norm, times) * radius
        pred = pred.detach().cpu()[0].T.contiguous().numpy()
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f'Invalid model output for {name}: {pred.shape}')
        np.savetxt(output / name, pred, fmt='%.9g')

        forward = cKDTree(truth).query(pred)[0] ** 2
        backward = cKDTree(pred).query(truth)[0] ** 2
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        p2f = scene.compute_distance(o3d.core.Tensor(pred, dtype=o3d.core.Dtype.Float32)).numpy()
        row = dict(name=name, CD=float(0.5 * (forward.mean() + backward.mean())),
                   HD=float(max(forward.max(), backward.max())), P2F=float(p2f.mean()))
        rows.append(row)
        print(f'[{index + 1}/{expected}] {row}', flush=True)

    aggregate = dict(name='mean')
    for key in ('CD', 'HD', 'P2F'):
        aggregate[key] = sum(row[key] for row in rows) / len(rows)
    results = cli.out / 'metrics.csv'
    with results.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', 'CD', 'HD', 'P2F'])
        writer.writeheader()
        writer.writerows([*rows, aggregate])
    print(f'CD x1e4={aggregate["CD"] * 1e4:.6f}; HD x1e3={aggregate["HD"] * 1e3:.6f}; P2F x1e3={aggregate["P2F"] * 1e3:.6f}')
    print(f'Raw metrics and per-shape values: {results}')
