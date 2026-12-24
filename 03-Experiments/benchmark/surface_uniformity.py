"""Read CGAL geodesic disk memberships using PU-Net and PU-GAN definitions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

P = np.array([0.001, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012])
DISK_CENTERS = 1000
REPAIRED_MESHES = Path(__file__).with_name("surface_mesh_repairs")
LARGE_MESH_BYTES = 20 * 1024 * 1024


def verified_mesh(mesh):
    candidate = REPAIRED_MESHES / mesh.name
    if not candidate.is_file():
        return mesh
    report = json.loads(candidate.with_suffix(".json").read_text())
    if (hashlib.sha256(mesh.read_bytes()).hexdigest() != report["source_sha256"]
            or hashlib.sha256(candidate.read_bytes()).hexdigest() != report["repair_sha256"]):
        raise ValueError(f"Mesh repair provenance does not match {mesh}")
    print(f"Using verified surface mesh repair for {mesh.stem}", flush=True)
    return candidate.resolve()


def assess(binary, mesh, cloud, work, *, progress=False):
    np_cloud = np.loadtxt(cloud, ndmin=2)[:, :3]
    dest = work / cloud.name
    np.savetxt(dest, np_cloud, fmt="%.9g")
    subprocess.run([str(binary), str(mesh), str(dest)], check=True,
                   stdout=None if progress else subprocess.DEVNULL, cwd=work)
    return summarize(mesh.stem, dest)


def cached_assessment(binary, binary_digest, mesh, cloud, cache, bounded=None):
    # Read existing entries with the original fingerprint before selecting a
    # different native executable. Store raw values for retry-safe pooling.
    inputs = [hashlib.sha256(source.read_bytes()).digest() for source in (mesh, cloud)]

    def cache_path(digest):
        key = hashlib.sha256(b"surface-v2" + digest + P.tobytes() + b"".join(inputs)).hexdigest()
        return cache / f"{cloud.stem}-{key}.npz"

    saved = cache_path(binary_digest)
    progress = False
    if not saved.exists() and mesh.stat().st_size >= LARGE_MESH_BYTES:
        if bounded is None:
            raise ValueError(f"Bounded geodesic evaluator is required for large mesh {mesh.name}")
        binary, bounded_digest = bounded
        saved = cache_path(bounded_digest)
        progress = True
    if saved.exists():
        with np.load(saved, allow_pickle=False) as data:
            return json.loads(data["row"].item()), data["surface"], data["density"]
    if progress:
        print(f"Using radius-bounded geodesic search for {mesh.stem}", flush=True)
    with tempfile.TemporaryDirectory(prefix="surface-uniformity-") as work:
        row, surface, density = assess(binary, mesh, cloud, Path(work), progress=progress)
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temp:
        path = Path(temp.name)
        try:
            np.savez_compressed(temp, row=json.dumps(row), surface=surface, density=density)
        except Exception:
            temp.close()
            path.unlink()
            raise
    os.replace(path, saved)
    return row, surface, density


def summarize(name, dest):
    np_cloud = np.loadtxt(dest, ndmin=2)[:, :3]
    prefix = dest.with_suffix("")
    mapped = np.loadtxt(f"{prefix}_point2mesh_distance.txt", ndmin=2)
    radii = np.loadtxt(f"{prefix}_radius.txt", ndmin=1)
    if len(radii) != len(P) or mapped.shape != (len(np_cloud), 7):
        raise ValueError(f"Incomplete CGAL surface output for {name}")
    as_counts = []
    disks = [[] for _ in P]
    with open(f"{prefix}_disk_idx.txt") as membership:
        for index, line in enumerate(membership):
            band = index % len(P)
            try:
                count, members = line.split(":", 1)
                # CGAL writes "0:\n" for an empty disk. NumPy fromstring treats
                # whitespace-only input as a single value with this separator.
                ids = np.asarray(members.split(), dtype=np.intp)
                if len(ids) != int(count) or np.any(ids < 0) or np.any(ids >= len(np_cloud)):
                    raise ValueError("inconsistent count or invalid point index")
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Malformed disk membership for {name}, line {index + 1}: {exc}") from exc
            as_counts.append(len(ids))
            if len(ids) < 2:
                continue
            area_per_point = np.pi * radii[band] ** 2 / len(ids)
            target = np.sqrt(2 * area_per_point / 1.732)
            xyz = mapped[ids, 4:]
            nearest = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
            uniformity = ((nearest - target) ** 2 / target).mean()
            coverage = (len(ids) - len(np_cloud) * P[band]) ** 2 / (len(np_cloud) * P[band])
            disks[band].append(coverage * uniformity)
    if len(as_counts) != DISK_CENTERS * len(P):
        raise ValueError(f"Expected {DISK_CENTERS * len(P)} disk rows for {name}, got {len(as_counts)}")
    density = np.asarray(as_counts).reshape(DISK_CENTERS, len(P)) / (len(np_cloud) * P)
    surface = mapped[:, 3].copy()
    row = {"mesh": name, "SD_mean": float(surface.mean()), "SD_std": float(surface.std())}
    for index, p in enumerate(P):
        row[f"NUC_p={p:.3f}"] = float(density[:, index].std())
        row[f"Uniformity_p={p:.3f}"] = float(np.mean(disks[index])) if disks[index] else ""
        row[f"valid_disks_p={p:.3f}"] = len(disks[index])
    return row, surface, density


def main():
    parser = argparse.ArgumentParser()
    for name in ("binary", "meshes", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--from-existing", action="store_true")
    parser.add_argument("--start-at", metavar="MESH", help="process this mesh first, then wrap around")
    args = parser.parse_args()
    files = sorted(args.predictions.resolve().glob("*.xyz"))
    if not files:
        raise ValueError(f"No predictions in {args.predictions}")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.start_at:
        try:
            start = [cloud.stem for cloud in files].index(args.start_at)
        except ValueError:
            parser.error(f"No prediction named {args.start_at!r}")
        files = files[start:] + files[:start]
    if not args.from_existing:
        binary = args.binary.resolve(strict=True)
        binary_digest = hashlib.sha256(binary.read_bytes()).digest()
        alternative = binary.with_name("evaluation_bounded")
        bounded = ((alternative, hashlib.sha256(alternative.read_bytes()).digest())
                   if alternative.is_file() else None)
        cache = output.with_suffix(".cache")
        cache.mkdir(exist_ok=True)
    results = []
    failures = {}
    for index, cloud in enumerate(files, 1):
        mesh = (args.meshes / f"{cloud.stem}.off").resolve(strict=True)
        print(f"[{index}/{len(files)}] {mesh.stem}", flush=True)
        try:
            if args.from_existing:
                result = summarize(mesh.stem, cloud)
            else:
                result = cached_assessment(binary, binary_digest, verified_mesh(mesh), cloud, cache, bounded)
        except (subprocess.CalledProcessError, ValueError) as exc:
            failures[mesh.stem] = str(exc)
            print(f"Surface assessment failed for {mesh.stem}: {exc}", flush=True)
            continue
        results.append(result)
        print(result[0], flush=True)
    if failures:
        raise RuntimeError(f"Surface results incomplete ({len(results)}/{len(files)}): {failures}")
    rows, surfaces, densities = zip(*sorted(results, key=lambda result: result[0]["mesh"]))
    summary = {"mesh": "mean"}
    for key in rows[0]:
        if key != "mesh":
            values = [row[key] for row in rows if row[key] != ""]
            summary[key] = float(np.mean(values)) if values else ""
    surface = np.concatenate(surfaces)
    summary["SD_mean"], summary["SD_std"] = float(surface.mean()), float(surface.std())
    for index, p in enumerate(P):
        summary[f"NUC_p={p:.3f}"] = float(np.concatenate([d[:, index] for d in densities]).std())
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([*rows, summary])
        except Exception:
            stream.close()
            staged.unlink()
            raise
    try:
        os.link(staged, output)
    finally:
        staged.unlink()


if __name__ == "__main__":
    main()
