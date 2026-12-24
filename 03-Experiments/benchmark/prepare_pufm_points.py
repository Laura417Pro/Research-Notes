"""Save reproducible test and full-cloud validation pairs for PUFM."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from evaluate_model import TEST_DATA, test_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TEST_DATA, help="dataset of the source meshes")
    parser.add_argument("rate", type=int, choices=(4, 16))
    parser.add_argument("method", choices=("paper-random", "author-poisson", "released-pu1k"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--validation-for", choices=TEST_DATA, help="prepare independent validation for this training dataset")
    parser.add_argument("--validation-count", type=int, default=12)
    parser.add_argument("--from-cases", type=Path, help="reuse completed point pairs for the independent validation split")
    args = parser.parse_args()
    if args.validation_for and (args.validation_for == args.dataset or args.rate != 4):
        parser.error("Use the other dataset and 4x for independent full-cloud validation.")
    if args.from_cases and not args.validation_for:
        parser.error("--from-cases is for validation.")
    if args.method == "released-pu1k" and (args.dataset != "pu1k" or args.rate != 4):
        parser.error("Released XYZ pairs are available on this server for PU1K 4x benchmark only.")
    directory, expected = TEST_DATA[args.dataset]
    paths = sorted(directory.glob("*.off"))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} meshes in {directory}, got {len(paths)}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    base_manifest = args.from_cases.resolve(strict=True) if args.from_cases else None
    base = {}
    if base_manifest:
        metadata = json.loads(base_manifest.with_name("protocol.json").read_text())
        if (metadata["dataset"], metadata["rate"], metadata["method"], metadata["validation_for"]) != (
                args.dataset, args.rate, args.method, None):
            raise ValueError(f"Source manifest protocol does not match: {base_manifest}")
        with base_manifest.open(newline="") as stream:
            base = {row["name"]: row for row in csv.DictReader(stream)}
        if base.keys() != {path.stem for path in paths}:
            raise ValueError(f"Source manifest is missing shapes: {base_manifest}")
    indexed = list(enumerate(paths))
    if args.validation_for:
        heldout, _ = TEST_DATA[args.validation_for]
        excluded = {mesh.stem for mesh in heldout.glob("*.off")}
        if args.validation_for == "pugan":
            # PU-GAN publishes its original meshes in these three training folders.
            for name in ("simple", "medium", "complex"):
                excluded.update(mesh.stem for mesh in (heldout.parent / name).glob("*.off"))
        candidates = [(index, path) for index, path in indexed if path.stem not in excluded]
        if not 1 <= args.validation_count <= len(candidates):
            parser.error(f"Only {len(candidates)} shapes are available after excluding overlap.")
        split_rng = np.random.default_rng(args.seed)
        selection = sorted(split_rng.choice(len(candidates), args.validation_count, replace=False))
        indexed = [candidates[index] for index in selection]

    with TemporaryDirectory(dir=output.parent, prefix=".points-") as temporary:
        staging = Path(temporary) / "pairs"
        staging.mkdir()
        (staging / "input").mkdir()
        (staging / "truth").mkdir()
        with (staging / "cases.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("name", "input", "truth", "mesh", "source_mesh"))
            for index, path in indexed:
                if base_manifest:
                    source = base[path.stem]
                    pair = [(base_manifest.parent / source[key]).resolve(strict=True) for key in ("input", "truth")]
                    writer.writerow((path.stem, *(os.path.relpath(file, output) for file in pair), "", path))
                    continue
                mesh = o3d.io.read_triangle_mesh(str(path))
                if not mesh.has_triangles():
                    raise ValueError(f"Cannot read {path}")
                if args.method != "author-poisson":
                    sampling = "random" if args.method == "paper-random" else "released"
                    options = SimpleNamespace(rate=args.rate, seed=args.seed, dataset=args.dataset,
                                              sampling=sampling, noise="none")
                    sparse, dense = test_pair(mesh, path, options, index)
                else:
                    # The public preparation script samples the two clouds separately.
                    o3d.utility.random.seed(args.seed + index)
                    sparse = np.asarray(mesh.sample_points_poisson_disk(2048).points, dtype=np.float32)
                    dense = np.asarray(mesh.sample_points_poisson_disk(2048 * args.rate).points, dtype=np.float32)
                if (sparse.shape != (2048, 3) or dense.shape != (2048 * args.rate, 3)
                        or not np.isfinite(sparse).all() or not np.isfinite(dense).all()):
                    raise ValueError(f"Unexpected coordinates in {path}")
                if args.method == "author-poisson":
                    # Store the same six-decimal XYZ representation as the public script.
                    input_file, truth_file = (Path(kind) / f"{path.stem}.xyz" for kind in ("input", "truth"))
                    for filename, values in ((input_file, sparse), (truth_file, dense)):
                        np.savetxt(staging / filename, values, fmt="%.6f")
                else:
                    input_file, truth_file = (Path(kind) / f"{path.stem}.npy" for kind in ("input", "truth"))
                    for filename, values in ((input_file, sparse), (truth_file, dense)):
                        np.save(staging / filename, values, allow_pickle=False)
                writer.writerow((path.stem, input_file, truth_file,
                                 "" if args.validation_for else path, path))
                print(f"{path.stem}  {len(sparse)} -> {len(dense)}", flush=True)

        point_source = ("existing PU1K input_2048 and gt_8192 XYZ pairs"
                        if args.method == "released-pu1k" else "locally regenerated from public meshes")
        metadata = dict(dataset=args.dataset, rate=args.rate, method=args.method, seed=args.seed,
                        count=len(indexed), validation_for=args.validation_for,
                        source=point_source, source_manifest=str(base_manifest) if base_manifest else None,
                        open3d=o3d.__version__,
                        numpy=np.__version__)
        (staging / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"{output / 'cases.csv'} ({len(indexed)} cases)")


if __name__ == "__main__":
    main()
