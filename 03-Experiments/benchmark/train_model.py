"""Launch PUFM or PDANS with explicit data and paper-aligned hyperparameters."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
original_data = root.parent / "dataset"
data_files = {
    "pugan": original_data / "PUGAN_poisson_256_poisson_1024.h5",
    "pu1k": original_data / "PU1K/train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5",
}


def pufm_validation_clouds(path, dataset):
    from evaluate_model import TEST_DATA, points

    protocol = json.loads(path.with_name("protocol.json").read_text())
    if (protocol["validation_for"] != dataset or protocol["rate"] != 4
            or protocol["method"] not in ("author-poisson", "released-pu1k")):
        raise ValueError(f"Full-cloud validation manifest does not match PUFM training on {dataset}: {path}")
    test_directory, _ = TEST_DATA[dataset]
    test_names = {mesh.stem for mesh in test_directory.glob("*.off")}
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {row["name"] for row in rows}
    if not rows or len(names) != len(rows) or len(rows) != protocol["count"] or names & test_names:
        raise ValueError(f"Validation shapes must be unique and separate from the {dataset} benchmark: {path}")
    return [(points(path.parent / row["input"], 2048), points(path.parent / row["truth"], 8192))
            for row in rows]


def train_pufm(options):
    from args.pufm_args import parse_pc_args
    import h5py
    import numpy as np
    import train_pufm as upstream

    original_train = upstream.PUDataset

    validation_clouds = (pufm_validation_clouds(options.validation_cases, options.dataset)
                         if options.validation_cases else None)

    class TrainingPatches(original_train):
        def __len__(self):
            return self.train_len

        def __init__(self, model_args):
            super().__init__(model_args)
            holdout = 0 if validation_clouds is not None else min(128, max(1, len(self.input_data) // 100))
            self.train_len = model_args.batch_size if options.smoke else len(self.input_data) - holdout

    class ValidationPatches:
        def __init__(self, model_args):
            with h5py.File(model_args.h5_file_path, "r") as data:
                holdout = 1 if options.smoke else min(128, max(1, len(data["poisson_256"]) // 100))
                self.sparse = data["poisson_256"][-holdout:].astype(np.float32)
                self.dense = data["poisson_1024"][-holdout:].astype(np.float32)
            center = self.sparse.mean(axis=1, keepdims=True)
            radius = np.linalg.norm(self.sparse - center, axis=2).max(axis=1)[:, None, None]
            self.sparse = (self.sparse - center) / radius
            self.dense = (self.dense - center) / radius

        def __len__(self):
            return len(self.sparse)

        def __getitem__(self, index):
            return self.sparse[index], self.dense[index]

    upstream.PUDataset = TrainingPatches
    upstream.PUDataset_test = (lambda _: validation_clouds) if validation_clouds is not None else ValidationPatches
    sys.argv = [sys.argv[0]]
    args = parse_pc_args()
    args.dataset = options.dataset
    args.h5_file_path = str(data_files[options.dataset])
    args.batch_size, args.num_workers = 32, 0 if options.smoke else 2
    args.epochs, args.print_rate, args.save_rate = (1, 1, 1) if options.smoke else (100, 50, 1)
    args.out_path = str(options.output)
    args.pretrained_path = None
    args.up_rate, args.truncate_distance = 4, True
    if options.validation_cases:
        args.validation_cases = str(options.validation_cases)
    upstream.train(args)


def pdans_config(dataset, output, smoke):
    stem = dataset.upper()
    source = root / "src/pdans/pointnet2/exp_configs" / f"{stem}.json"
    config = json.loads(source.read_text())
    data = output / "data"
    relative_train = data / "train" / data_files[dataset].name
    relative_train.parent.mkdir(parents=True)
    relative_train.symlink_to(data_files[dataset])
    cfg = config[f"{dataset}_dataset_config"]
    cfg.update(data_dir=str(data), R=4, batch_size=12, num_workers=0 if smoke else 2)
    config["train_config"].update(root_directory=str(output), n_epochs=1 if smoke else 350,
                                  epochs_per_ckpt=1 if smoke else 10,
                                  iters_per_logging=1 if smoke else 100)
    path = output / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path, config


def train_pdans(options):
    from torch.utils.data import DataLoader, Subset
    import train as upstream
    from json_reader import restore_string_to_list_in_a_dict

    path, config = pdans_config(options.dataset, options.output, options.smoke)
    config = restore_string_to_list_in_a_dict(config)
    upstream.pointnet_config = config["pointnet_config"]
    upstream.trainset_config = config[f"{options.dataset}_dataset_config"]
    upstream.diffusion_hyperparams = upstream.calc_diffusion_hyperparams(**config["diffusion_config"])
    upstream.set_seed(42)
    if options.smoke:
        get_loader = upstream.get_dataloader

        def get_one_batch(data_config):
            loader = get_loader(data_config)
            count = data_config["batch_size"]
            return DataLoader(Subset(loader.dataset, range(count)), batch_size=count)

        upstream.get_dataloader = get_one_batch
    upstream.train(str(path), str(options.output / "no-resume.pkl"), **config["train_config"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("pufm", "pdans"))
    parser.add_argument("dataset", choices=tuple(data_files))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validation-cases", type=Path, help="PUFM full-cloud validation manifest")
    options = parser.parse_args()
    if options.validation_cases:
        if options.model != "pufm":
            parser.error("--validation-cases applies to PUFM training.")
        options.validation_cases = options.validation_cases.resolve(strict=True)
    options.output = options.output.resolve()
    options.output.mkdir(parents=True, exist_ok=False)
    repo = root / "src" / options.model
    os.chdir(repo)
    sys.path[:0] = [str(repo), str(root / "native" / options.model)]
    if options.model == "pdans":
        sys.path.insert(0, str(repo / "pointnet2"))
        train_pdans(options)
    else:
        train_pufm(options)


if __name__ == "__main__":
    main()
