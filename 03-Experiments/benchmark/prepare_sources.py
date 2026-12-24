"""Apply reproducibility changes only to the private copies under src/."""
from pathlib import Path

root = Path(__file__).resolve().parent


def replace(path, old, new):
    path = root / "src" / path
    code = path.read_text()
    if new in code:
        return
    if old not in code:
        raise ValueError(f"{path}: expected upstream code missing: {old!r}")
    path.write_text(code.replace(old, new, 1))


def main():
    wrong = root / "src/pufmpp/models/pointsops/src/grouping_init"
    right = wrong.with_name("grouping_int")
    if not right.exists():
        wrong.rename(right)
    for model in ("pufm", "pufmpp"):
        # Match the public CUDA module's actual name and preserve the auction kernel.
        setup = f"{model}/emd_assignment/setup.py"
        replace(setup, 'CUDAExtension(\n            "emd_assignment",', 'CUDAExtension(\n            "emd",')
    replace("pufm/train_pufm.py", "logger.info(repr(model))", "logger.debug(repr(model))")
    replace(
        "pdans/pointnet2/train.py",
        "while(n_iter < n_iters + 1):",
        "while epoch < n_epochs:",
    )
    replace(
        "pdans/pointnet2/train.py",
        "condition=condition,",
        "condition=condition,\n                alpha=0.5,",
    )
    replace(
        "pdans/pointnet2/train.py",
        "reduced_loss = loss.item()",
        "reduced_loss = loss.item()\n            if not np.isfinite(reduced_loss):\n                raise FloatingPointError(f'Nonfinite loss at iteration {n_iter}')",
    )
    replace(
        "pdans/pointnet2/train.py",
        "net = PointNet2CloudCondition(pointnet_config).cuda()",
        "net = PointNet2CloudCondition(pointnet_config).cuda()\n"
        "    print('Model parameters:', sum(p.numel() for p in net.parameters()), flush=True)",
    )
    replace(
        "pdans/pointnet2_ops_lib/setup.py",
        'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"',
        'os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")',
    )
    print("Source compatibility patches applied to", root / "src")


if __name__ == "__main__":
    main()
