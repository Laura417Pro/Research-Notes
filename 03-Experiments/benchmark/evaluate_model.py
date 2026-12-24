"""Evaluate saved checkpoints on a shared, deterministic 2048-point protocol."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon
import torch
from point_metrics import supervised_scores

root = Path(__file__).resolve().parent
data_root = root.parent / "dataset"
TEST_DATA = {
    "pugan": (data_root / "PU-GAN/test", 27),
    "pu1k": (data_root / "PU1K/test/original_meshes", 127),
}
# 只登记能从作者公开评测入口核实的 HD 聚合口径。
PAPER_HD_FIELDS = {"pdans": "HD_squared_directional_mean"}


def points(path, count):
    result = (np.load(path, allow_pickle=False).astype(np.float32) if path.suffix == ".npy"
              else np.loadtxt(path, dtype=np.float32, ndmin=2))
    if (result.ndim != 2 or result.shape[1] < 3 or len(result) == 0
            or (count is not None and len(result) != count) or not np.isfinite(result[:, :3]).all()):
        raise ValueError(f"{path} expected {count or 'nonempty'} XYZ points, found {result.shape}")
    result = result[:, :3]
    return result


def external_cases(path, rate):
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"name", "input", "truth"}.issubset(reader.fieldnames or ()):
            raise ValueError("External cases require name,input,truth columns and optional mesh")
        for row in reader:
            name = row["name"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in seen:
                raise ValueError(f"Invalid or duplicate case name: {name}")
            seen.add(name)
            sparse = points(path.parent / row["input"], None)
            truth = points(path.parent / row["truth"], len(sparse) * rate)
            mesh = o3d.io.read_triangle_mesh(str(path.parent / row["mesh"])) if row.get("mesh") else None
            if mesh is not None and not mesh.has_triangles():
                raise ValueError(f"Cannot read a mesh for {name}")
            yield name, sparse, truth, mesh


def fixed_benchmark_cases(options):
    directory, count = TEST_DATA[options.dataset]
    expected = {path.stem for path in directory.glob("*.off")}
    protocol = json.loads(options.cases.with_name("protocol.json").read_text())
    sampling = {"paper-random": "random", "author-poisson": "released", "released-pu1k": "released"}
    if (protocol["dataset"] != options.dataset or protocol["rate"] != options.rate
            or protocol["count"] != count or protocol["validation_for"] is not None
            or sampling.get(protocol["method"]) != options.sampling):
        raise ValueError(f"Test manifest does not match the requested dataset, rate and sampling: {options.cases}")
    with options.cases.open(newline="") as stream:
        names = [row["name"] for row in csv.DictReader(stream)]
    if len(names) != count or set(names) != expected:
        raise ValueError(f"Test manifest must contain all {count} benchmark shapes: {options.cases}")
    for name, sparse, truth, mesh in external_cases(options.cases, options.rate):
        if len(sparse) != 2048 or mesh is None:
            raise ValueError(f"{name} requires 2048 input points and a mesh")
        yield name, sparse, truth, mesh


def builtin_cases(options):
    directory, expected = TEST_DATA[options.dataset]
    paths = sorted(directory.glob("*.off"))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} test meshes in {directory}, got {len(paths)}")
    for index, path in enumerate(paths):
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not mesh.has_triangles():
            raise ValueError(f"Cannot read a mesh from {path}")
        sparse, truth = test_pair(mesh, path, options, index)
        yield path.stem, sparse, truth, mesh


def test_pair(mesh, mesh_path, options, index):
    existing = data_root / "PU1K/test/input_2048"
    name = mesh_path.with_suffix(".xyz").name
    use_existing = options.dataset == "pu1k" and options.sampling == "released"
    target_count = 2048 * options.rate
    o3d.utility.random.seed(options.seed + index)
    if use_existing:
        sparse = points(existing / "input_2048" / name, 2048)
    elif options.sampling == "released":
        sparse = np.asarray(mesh.sample_points_poisson_disk(2048).points, dtype=np.float32)
    o3d.utility.random.seed(options.seed + 1000 + index)
    if use_existing and options.rate == 4:
        dense = points(existing / "gt_8192" / name, target_count)
    else:
        dense = np.asarray(mesh.sample_points_poisson_disk(target_count).points, dtype=np.float32)
    if options.sampling == "random":
        rng = np.random.default_rng(options.seed + index)
        sparse = dense[rng.choice(target_count, 2048, replace=False)]
    if options.noise != "none":
        rng = np.random.default_rng(options.seed + 2000 + index)
        center = sparse.mean(axis=0)
        radius = np.linalg.norm(sparse - center, axis=1).max()
        shape = sparse.shape
        generate = {
            "gaussian": lambda: rng.normal(0, options.noise_scale, shape),
            "uniform": lambda: rng.uniform(0, options.noise_scale, shape),
            "laplace": lambda: rng.laplace(0, options.noise_scale, shape),
        }
        jitter = np.clip(generate[options.noise](), -options.noise_clamp, options.noise_clamp)
        sparse = (sparse + radius * jitter).astype(np.float32)
    return sparse, dense


def load_predictor(options):
    model_name = options.model
    repo = root / "src" / model_name
    sys.path[:0] = [str(repo), str(root / "native" / model_name)]
    os.chdir(repo)
    settings = SimpleNamespace(up_rate=4, num_points=256, patch_rate=3,
                               truncate_distance=True, step=6, bd=False,
                               bp="bp", mid_ode=False)
    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    if model_name == "pufm":
        from eval_pufm import pcd_upsample
        from models.diffusion import PUFM_w_attn

        model = PUFM_w_attn(settings)
        model.load_state_dict(checkpoint)
        predict = lambda sparse: pcd_upsample(settings, model, sparse)
    elif model_name == "pufmpp":
        from reproduce import prepare_sources
        import tempfile

        overlay = tempfile.TemporaryDirectory(prefix="pufmpp-eval-")
        prepare_sources(repo, Path(overlay.name))
        sys.path.insert(0, overlay.name)
        from eval_epufm import pcd_upsample
        from models.rin import Denoiser_backbone

        model = Denoiser_backbone(num_x=1024, z_dim=512, k=16)
        state = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict({key.removeprefix("model."): value for key, value in state.items()})
        saved = torch.load(options.cdf, map_location="cpu", weights_only=True)
        cdf = np.asarray(saved["cdf"], dtype=np.float64)
        if cdf.ndim != 1 or not np.isfinite(cdf).all() or np.any(np.diff(cdf) < 0):
            raise ValueError("Invalid adaptive schedule")
        times = np.interp(np.linspace(0, 1, settings.step + 1), cdf, np.linspace(0, 1, len(cdf)))
        predict = lambda sparse, source=overlay: pcd_upsample(settings, model, sparse, times)
    else:
        sys.path.insert(0, str(repo / "pointnet2"))
        from json_reader import restore_string_to_list_in_a_dict
        from models.pointnet2_with_pcld_condition import PointNet2CloudCondition
        from util import calc_diffusion_hyperparams, sampling_ddim

        config = restore_string_to_list_in_a_dict(json.loads(options.config.read_text()))
        model = PointNet2CloudCondition(config["pointnet_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        hyper = calc_diffusion_hyperparams(**config["diffusion_config"])
        hyper = {k: v if k == "T" else v.cuda() for k, v in hyper.items()}

        def predict(sparse):
            condition = sparse.transpose(1, 2).contiguous()
            generated, _, _ = sampling_ddim(
                model, (1, len(condition[0]) * options.rate, 3), hyper,
                label=options.rate - 1, condition=condition, R=options.rate,
                gamma=0.5, step=30,
            )
            return generated.transpose(1, 2).contiguous()
    model.cuda().eval().requires_grad_(False)
    return model, predict


def geometric_metrics(predicted, truth, mesh, model=None):
    # predicted 是模型生成的点，truth 是正确点云，mesh 是可选的真实三角网格。
    # forward 是每个预测点到最近真值点的距离，backward 反过来。cKDTree 帮忙快速查最近点。
    # query 会给距离和编号，[0] 取距离，workers=2 是查询时可用的工作线程数。
    forward = cKDTree(truth).query(predicted, workers=2)[0]
    backward = cKDTree(predicted).query(truth, workers=2)[0]
    # 先把 surface 设为空。有 mesh 时，把它的三角形放入查询场景，
    # 再让 Open3D 逐个算预测点离真实表面的无符号距离，结果存进 surface。
    surface = None
    if mesh is not None:
        scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        surface = scene.compute_distance(o3d.core.Tensor(predicted)).numpy()
    # combined 把两套点竖着合并，bounds 按 x、y、z 记下共同的最小和最大范围。
    # 如果某个方向的宽度太小，至少扩到 1e-6，随后用同一个范围统计两边各网格有多少点。
    combined = np.concatenate([predicted, truth])
    bounds = np.stack([combined.min(axis=0), combined.max(axis=0)], axis=1)
    bounds[:, 1] = np.maximum(bounds[:, 1], bounds[:, 0] + 1e-6)
    hist_pred = np.histogramdd(predicted, bins=28, range=bounds)[0]
    hist_truth = np.histogramdd(truth, bins=28, range=bounds)[0]
    # forward_max 和 backward_max 分别是两个查询方向里最大的距离。
    # 例如两边最大的距离分别是 2 和 3，HD_L2 是 3，HD_squared 则是 3 的平方，也就是 9。
    forward_max, backward_max = forward.max(), backward.max()
    # 下面返回一张指标表。CD 先把每段距离平方，对两边分别求均值，再取这两个均值的平均。
    # 例如两边平方后的均值是 1 和 4，CD 就是 (1+4)/2=2.5。
    # P2F 是 surface 里的距离取平均，SD_std 看这些距离有多分散。没有网格时两项留空。
    # JSD 比较两张网格点数表。ravel 把网格展开，base=2 使用以 2 为底的定义，最后把返回值平方。
    values = {
        "CD_squared_mean": float(((forward ** 2).mean() + (backward ** 2).mean()) * 0.5),
        "HD_squared": float(max(forward_max, backward_max) ** 2),
        "HD_squared_directional_mean": float((forward_max ** 2 + backward_max ** 2) * 0.5),
        "HD_L2": float(max(forward_max, backward_max)),
        "P2F": None if surface is None else float(surface.mean()),
        "SD_std": None if surface is None else float(surface.std()),
        "JSD_grid28_base2": float(jensenshannon(hist_pred.ravel(), hist_truth.ravel(), base=2) ** 2),
    }
    # 三个公开仓库都给出两个方向的最大平方距离。按 PDANS 作者评测的方式取均值，供统一对照。
    values["HD_reference"] = values["HD_squared_directional_mean"]
    values["HD_paper"] = values.get(PAPER_HD_FIELDS.get(model))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("pufm", "pufmpp", "pdans"))
    parser.add_argument("dataset", choices=(*TEST_DATA, "external"))
    parser.add_argument("rate", type=int, choices=(4, 16))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cdf", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sampling", choices=("released", "random"), default="released")
    parser.add_argument("--noise", choices=("none", "gaussian", "uniform", "laplace"), default="none")
    parser.add_argument("--noise-scale", type=float, default=0)
    parser.add_argument("--noise-clamp", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cases", type=Path, help="CSV of fixed test pairs or matched external cases")
    options = parser.parse_args()
    if options.model == "pufmpp" and not options.cdf or options.model == "pdans" and not options.config:
        parser.error("PUFM++ requires --cdf and PDANS requires --config")
    if options.dataset == "external" and not options.cases:
        parser.error("The external dataset requires --cases")
    if options.cases and options.dataset != "external" and options.noise != "none":
        parser.error("Fixed benchmark manifests are for clean inputs")
    if options.cases:
        options.cases = options.cases.resolve(strict=True)
    from itertools import islice
    options.output = options.output.resolve()
    options.checkpoint = options.checkpoint.resolve(strict=True)
    for key in ("config", "cdf"):
        value = getattr(options, key)
        if value is not None:
            setattr(options, key, value.resolve(strict=True))
    predictions = options.output / "predictions"
    predictions.mkdir(parents=True, exist_ok=False)
    (options.output / "settings.json").write_text(json.dumps(vars(options), default=str, indent=2) + "\n")
    torch.manual_seed(options.seed)
    model, predict = load_predictor(options)
    print("Model parameters:", sum(parameter.numel() for parameter in model.parameters()), flush=True)
    if options.dataset == "external":
        cases = external_cases(options.cases, options.rate)
    elif options.cases:
        cases = fixed_benchmark_cases(options)
    else:
        cases = builtin_cases(options)
    rows = []
    for name, sparse, truth, mesh in islice(cases, options.limit):
        result = torch.as_tensor(sparse, dtype=torch.float32, device="cuda").T[None].contiguous()
        torch.cuda.synchronize()
        start = perf_counter()
        if options.model == "pdans":
            result = predict(result)
        else:
            for _ in range(1 if options.rate == 4 else 2):
                center = result.mean(dim=2, keepdim=True)
                radius = (result - center).norm(dim=1).amax(dim=1)[:, None, None]
                result = center + predict((result - center) / radius) * radius
        torch.cuda.synchronize()
        duration = perf_counter() - start
        pred = result.detach()[0].T.contiguous().cpu().numpy()
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction for {name}: {pred.shape}")
        np.savetxt(predictions / f"{name}.xyz", pred, fmt="%.9g")
        # row 是这一件形状的成绩单。** 把函数返回的各项指标展开到这张表，同时记下推理耗时。
        row = {"name": name, **geometric_metrics(pred, truth, mesh, options.model),
               **supervised_scores(pred, truth), "inference_s": duration}
        rows.append(row)
        print(row, flush=True)
    if not rows:
        raise ValueError("Empty evaluation split")
    # summary 是最后那一行总成绩。对每个指标收集各形状的数值，跳过为空的项，
    # 再取平均，每件形状占一样的份量。最后在 metrics.csv 里按顺序写明细和 mean 这一行。
    summary = {"name": "mean"}
    for key in rows[0]:
        if key != "name":
            values = [row[key] for row in rows if row[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
    with (options.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([*rows, summary])
    print(summary, flush=True)


if __name__ == "__main__":
    main()
