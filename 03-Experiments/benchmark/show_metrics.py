"""Print the latest saved scores for the three formal point-cloud runs."""
import argparse
import csv
import json
from pathlib import Path

RUNS = {
    "pufm": ("PUFM", "pufm-S0jStOrc"),
    "pufmpp": ("PUFM++", "pufmpp-Jvt2o8So"),
    "pdans": ("PDANS", "pdans-xfk1KhMY"),
}
DATASETS = {"pugan": "PU-GAN", "pu1k": "PU1K"}
CASE_COUNTS = {"PU-GAN": 27, "PU1K": 127}
PAPER_KEYS = ("CD_squared_mean", "HD_reference", "P2F", "JSD_grid28_base2")
MISSING = "—"

# CD x1e4, HD and P2F x1e3, JSD unscaled. Preserve published precision.
# PUFM Table 1: https://arxiv.org/html/2501.15286#S4.T1
# PUFM++ Table 1: https://arxiv.org/html/2512.20988#S4.T1
# PDANS original Tables 1–2: https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Point_Cloud_Upsampling_Using_Conditional_Diffusion_Module_with_Adaptive_Noise_CVPR_2025_paper.html
# PDANS CD is converted from its published x1e3 scale to x1e4 here.
PAPER_SCORES = {
    ("PUFM", "PU-GAN", "4x"): ("1.049", "0.876", "1.864"),
    ("PUFM", "PU-GAN", "16x"): ("0.353", "0.844", "2.103"),
    ("PUFM", "PU1K", "4x"): ("0.545", "0.556", "1.770"),
    ("PUFM", "PU1K", "16x"): ("0.220", "0.578", "1.983"),
    ("PUFM++", "PU-GAN", "4x"): ("0.980", "0.747", "1.301", "0.098"),
    ("PUFM++", "PU-GAN", "16x"): ("0.286", "0.687", "1.412", "0.040"),
    ("PUFM++", "PU1K", "4x"): ("0.491", "0.432", "1.243", "0.256"),
    ("PUFM++", "PU1K", "16x"): ("0.176", "0.429", "1.375", "0.135"),
    ("PDANS", "PU-GAN", "4x"): ("1.190", "1.2065", "1.897"),
    ("PDANS", "PU-GAN", "16x"): ("0.780", "1.046", "2.028"),
    ("PDANS", "PU1K", "4x"): ("1.550", "1.588", "1.354"),
}
CORE = (
    ("CD x1e4", "CD_squared_mean", 1e4),
    ("HD-avg x1e3", "HD_reference", 1e3),
    ("P2F x1e3", "P2F", 1e3),
)
EXTRA = (
    ("HD-paper x1e3", "HD_paper", 1e3),
    ("SD x1e3", "SD_std", 1e3),
    ("JSD", "JSD_grid28_base2", 1),
    ("DCD", "DCD_unit_radius_alpha1000", 1),
    ("F1", "F1_unit_radius_at_0.01", 1),
    ("EMD approx.", "EMD_L2_unit_radius_upper_bound_blocks256", 1),
    ("Infer s", "inference_s", 1),
)

def read_result(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or rows[-1].get("name") != "mean":
        raise ValueError(f"Missing completed mean row: {path}")
    values = rows[-1]
    values["HD_reference"] = (
        values.get("HD_reference") or values.get("HD_squared_directional_mean")
    )
    return len(rows) - 1, values

def find_scores(root, args):
    for model, (label, run) in RUNS.items():
        if args.model and model != args.model:
            continue
        for dataset, dataset_label in DATASETS.items():
            if args.dataset and dataset != args.dataset:
                continue
            for rate in (4, 16):
                if args.rate and rate != args.rate:
                    continue
                directory = root / "runs" / run / dataset
                for path in sorted(directory.glob(f"eval-{rate}x-*/metrics.csv")):
                    sampling = path.parent.name.removeprefix(f"eval-{rate}x-")
                    if args.sampling in ("all", sampling):
                        clean = sampling in ("random", "released")
                        yield label, dataset_label, f"{rate}x", sampling, path, clean

def single_score(path):
    model = dataset = rate = "-"
    clean = False
    settings = path.parent / "settings.json"
    if settings.is_file():
        info = json.loads(settings.read_text())
        name = info.get("model", "-")
        model = RUNS.get(name, (name, ""))[0]
        name = info.get("dataset", "-")
        dataset = DATASETS.get(name, name)
        if info.get("rate"):
            rate = f'{info["rate"]}x'
        clean = info.get("sampling") in ("random", "released") and info.get("noise", "none") == "none"
    return model, dataset, rate, path.parent.name, path, clean

def display_score(values, paper, key, scale):
    raw = values.get(key)
    local = f"{float(raw) * scale:.3f}" if raw else MISSING
    return f"{local} / {paper.get(key, MISSING)}" if key in PAPER_KEYS else local

def print_table(rows, columns):
    heading = ["Model", "Data", "Rate", "Input", "Cases", *(title for title, _, _ in columns)]
    sizes = [max(len(cell) for cell in col) for col in zip(heading, *rows)]
    for i, row in enumerate([heading, *rows]):
        print("  ".join(
            cell.ljust(width) if j < 4 else cell.rjust(width)
            for j, (cell, width) in enumerate(zip(row, sizes))
        ))
        if i == 0:
            print("  ".join("-" * width for width in sizes))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RUNS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--rate", type=int, choices=(4, 16))
    parser.add_argument("--sampling", choices=("random", "released", "all"), default="random")
    parser.add_argument("--full", action="store_true", help="also show supplemental metrics")
    parser.add_argument("--file", type=Path, help="read the metrics.csv from a separate evaluation")
    args = parser.parse_args()
    columns = CORE + EXTRA if args.full else CORE
    root = Path(__file__).resolve().parent
    rows = []
    try:
        results = [single_score(args.file)] if args.file else find_scores(root, args)
        for model, dataset, rate, sampling, path, clean in results:
            count, values = read_result(path)
            baselines = PAPER_SCORES.get((model, dataset, rate), ())
            paper = dict(zip(PAPER_KEYS, baselines)) if clean and count == CASE_COUNTS.get(dataset) else {}
            metrics = [display_score(values, paper, key, scale) for _, key, scale in columns]
            rows.append([model, dataset, rate, sampling, str(count), *metrics])
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not rows:
        parser.error("No matching completed evaluation.")
    print_table(rows, columns)
    print()
    print("Slash values: local / published paper value; — marks an unavailable comparison.")
    print("Sources: PUFM Table 1, PUFM++ Table 1, PDANS original Tables 1–2.")
    print("Paper rows match the dataset and rate; input files and protocols may differ.")
    print("Local HD-avg follows the PDANS evaluator; the PUFM papers do not specify the reduction.")
    if args.full:
        print("Local HD-paper is verified for PDANS. Local and paper JSD use different voxelization.")
        print("EMD is a blockwise approximation.")

if __name__ == "__main__":
    main()
