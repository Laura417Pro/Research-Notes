import argparse
import ast
import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import tempfile


BUNDLE = Path(__file__).resolve().parent
DATASETS = {
    'pu1k': 'PU1K/train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5',
    'pugan': 'PU-GAN/train/PUGAN_poisson_256_poisson_1024.h5',
}


def patch_rin_fps(overlay):
    utils = overlay / 'models' / 'utils.py'
    code = utils.read_text(encoding='utf-8')
    fps = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == 'FPS')
    args = [arg.arg for arg in (*fps.args.posonlyargs, *fps.args.args, *fps.args.kwonlyargs)]
    if 'return_idx' not in args:
        original = ast.get_source_segment(code, fps)
        if not original.startswith('def FPS(pts, fps_pts_num):') or not original.endswith('return sample_pts'):
            raise RuntimeError('The PUFM++ FPS implementation differs from the version supported by this patch')
        updated = original.replace('def FPS(pts, fps_pts_num):', 'def FPS(pts, fps_pts_num, return_idx=False):', 1)
        updated = updated.removesuffix('return sample_pts') + 'return (sample_pts, sample_idx) if return_idx else sample_pts'
        utils.write_text(code.replace(original, updated, 1), encoding='utf-8')

    rin = overlay / 'models' / 'rin.py'
    code = rin.read_text(encoding='utf-8')
    # GlobalNet takes (batch, points, xyz). FPS takes (batch, xyz, points).
    rin.write_text(code.replace('FPS(x, self.k, return_idx=True)', 'FPS(x.transpose(1, 2), self.k, return_idx=True)'), encoding='utf-8')


def prepare_sources(project, overlay):
    for directory in ('models', 'args', 'dataset', 'Chamfer3D', 'emd_assignment'):
        for file in (project / directory).rglob('*.py'):
            rel = file.relative_to(project)
            if not {'build', '__pycache__'}.intersection(rel.parts):
                dest = overlay / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        (overlay / directory / '__init__.py').touch(exist_ok=True)

    shutil.copyfile(BUNDLE / 'patch_dataset.py', overlay / 'dataset' / 'dataset.py')
    has_pointsops = (overlay / 'models' / 'pointsops' / 'functions' / 'pointops.py').is_file()
    has_pointops = (overlay / 'models' / 'pointops' / 'functions' / 'pointops.py').is_file()
    if not has_pointsops and not has_pointops:
        raise FileNotFoundError('Could not locate the PUFM++ PointOps Python wrapper')
    for filename in ('models/utils.py', 'models/pointnet2_util.py'):
        path = overlay / filename
        code = path.read_text(encoding='utf-8').replace('from models.Chamfer3D.', 'from Chamfer3D.')
        if not has_pointops:
            code = code.replace('from models.pointops.functions', 'from models.pointsops.functions')
        path.write_text(code, encoding='utf-8')
    patch_rin_fps(overlay)
    # The RIN trainers use EMA from diffusion.py. Its mesh reconstruction imports are unavailable.
    diffusion = (overlay / 'models' / 'diffusion.py').read_text(encoding='utf-8')
    ema = next(node for node in ast.parse(diffusion).body if isinstance(node, ast.ClassDef) and node.name == 'EMA')
    (overlay / 'pufmpp_ema.py').write_text(ast.get_source_segment(diffusion, ema) + '\n', encoding='utf-8')
    for stage in (1, 2, 3):
        filename = f'train_pufm_s{stage}.py'
        code = (project / filename).read_text(encoding='utf-8')
        code = code.replace('from models.diffusion import *', 'from pufmpp_ema import EMA\nfrom torch.nn import functional as F')
        code = code.replace('logger.info(repr(model))', 'logger.debug(repr(model))')
        code = code.replace("state_dict = ckpt['state_dict']", "state_dict = ckpt.get('state_dict', ckpt)")
        if stage == 3:
            code = code.replace("torch.save(save_dict, 't_sched_cdf.pt')", 'torch.save(save_dict, args.schedule_path)')
        (overlay / filename).write_text(code, encoding='utf-8')
    code = (project / 'eval_epufm.py').read_text(encoding='utf-8')
    code = code.replace('from models.utils_ed import Batched_ED\n', '').replace('batched_ed = Batched_ED.apply\n', '')
    if any(isinstance(node, ast.Name) and node.id in {'batched_ed', 'Batched_ED'} for node in ast.walk(ast.parse(code))):
        raise RuntimeError('The inference source actively uses the unavailable utils_ed module')
    (overlay / 'eval_epufm.py').write_text(code, encoding='utf-8')


def alias_emd():
    if importlib.util.find_spec('emd') is not None:
        return
    spec = importlib.machinery.PathFinder.find_spec('emd_assignment', [sysconfig.get_path('platlib')])
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ImportError('Could not find the pufm39 native emd_assignment extension')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'forward', None)) or not callable(getattr(module, 'backward', None)):
        raise ImportError(f'Unexpected EMD extension API at {spec.origin}')
    sys.modules['emd'] = module
    if sys.modules.get('emd_assignment') is module:
        del sys.modules['emd_assignment']
    print(f'EMD native extension: {spec.origin}', flush=True)


def parse_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('mode', choices=('smoke', 'stage1', 'stage2', 'schedule', 'eval'))
    parser.add_argument('--dataset', default='pugan', choices=DATASETS)
    parser.add_argument('--h5', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--cdf', type=Path)
    parser.add_argument('--rate', type=int, choices=(4, 16), default=4)
    parser.add_argument('--manifold', choices=('bp', 'curvature', 'none'), default='bp')
    parser.add_argument('--mesh-dir', type=Path)
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--gt-dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--sample-limit', type=int)
    parser.add_argument('--val-limit', type=int)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=21)
    cli = parser.parse_args()
    if cli.mode in ('stage2', 'schedule', 'eval') and cli.checkpoint is None:
        parser.error(f'{cli.mode} requires --checkpoint')
    if cli.mode == 'eval' and cli.cdf is None:
        parser.error('eval requires --cdf')
    for name in ('batch_size', 'epochs', 'sample_limit', 'val_limit'):
        if getattr(cli, name) is not None and getattr(cli, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if cli.num_workers < 0:
        parser.error('--num-workers cannot be negative')
    return cli


def train_stage(cli, stage, output, checkpoint=None):
    from dataset.dataset import PUDataset_self, PUDataset_test

    smoke = cli.mode == 'smoke'
    args = argparse.Namespace(
        dataset=cli.dataset, h5_file_path=str(cli.h5), seed=cli.seed,
        num_points=256, up_rate=4, patch_rate=3, truncate_distance=True,
        batch_size=1 if smoke else (cli.batch_size or 32),
        num_workers=0 if smoke else cli.num_workers,
        sample_limit=1 if smoke else cli.sample_limit, val_limit=1 if smoke else cli.val_limit,
        epochs=1 if smoke else (cli.epochs or (100 if stage == 1 else 50)),
        lr=1e-4 if stage == 1 else 1e-5,
        print_rate=1 if smoke else 50, save_rate=1, out_path=str(output),
        pretrained_path=str(checkpoint) if checkpoint else None,
        schedule_path=str(output / 't_sched_cdf.pt'),
    )
    output.mkdir(parents=True, exist_ok=False)
    train_set, val_set = PUDataset_self(args), PUDataset_test(args)
    print(f'{cli.dataset} stage {stage}: {len(train_set)} training patches, {len(val_set)} held-out patches')
    print(f'Inputs: {cli.h5}; outputs: {output}', flush=True)
    importlib.import_module(f'train_pufm_s{stage}').train(args)
    if stage == 3:
        print(f'Schedule written to {args.schedule_path}', flush=True)
        return None
    checkpoints = list(output.glob('*/ckpt/ckpt-epoch-*.pth'))
    if not checkpoints:
        raise RuntimeError(f'No Stage {stage} checkpoint written under {output}; inspect the validation log')
    best = max(checkpoints, key=lambda path: int(path.stem.rsplit('-', 1)[-1]))
    print(f'Stage {stage} checkpoint: {best}', flush=True)
    return best


def main():
    cli = parse_cli()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    cli.project = cli.project.resolve(strict=True)
    if cli.mode != 'eval':
        cli.h5 = (cli.h5 or cli.project / 'data' / DATASETS[cli.dataset]).resolve(strict=True)
    if cli.checkpoint is not None:
        cli.checkpoint = cli.checkpoint.resolve(strict=True)
    for name in ('cdf', 'mesh_dir', 'input_dir', 'gt_dir'):
        path = getattr(cli, name)
        if path is not None:
            setattr(cli, name, path.resolve(strict=True))
    if cli.out is None:
        outputs = cli.project / 'repro_outputs'
        outputs.mkdir(exist_ok=True)
        cli.out = Path(tempfile.mkdtemp(prefix=f'{cli.dataset}-{cli.mode}-', dir=outputs))
    else:
        cli.out = cli.out.resolve()
        cli.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='pufmpp-src-') as source:
        overlay = Path(source)
        prepare_sources(cli.project, overlay)
        alias_emd()
        sys.path.insert(0, source)
        os.chdir(source)
        if cli.mode == 'smoke':
            stage1 = train_stage(cli, 1, cli.out / 's1')
            train_stage(cli, 2, cli.out / 's2', stage1)
            print('SMOKE PASS: one training batch and held-out patch in each stage')
        elif cli.mode == 'eval':
            from benchmark import evaluate
            evaluate(cli)
        else:
            stage = {'stage1': 1, 'stage2': 2, 'schedule': 3}[cli.mode]
            train_stage(cli, stage, cli.out / f's{stage}', cli.checkpoint)


if __name__ == '__main__':
    main()
