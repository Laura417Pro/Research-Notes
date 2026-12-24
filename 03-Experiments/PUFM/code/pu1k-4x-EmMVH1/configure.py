from pathlib import Path
import h5py
data=Path.home()/'Project/dataset'
h5=data/'PU1K/train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5'
test=data/'PU-GAN/test_pointcloud/input_2048_4X'
names=lambda folder: sorted(p.name for p in (test/folder).glob('*.xyz'))
assert names('input_2048')==names('gt_8192') and len(names('gt_8192'))==27
with h5py.File(h5) as f:
    for n in (256,1024):
        print(n,f[f'poisson_{n}'].shape)
        assert f[f'poisson_{n}'].shape==(69000,n,3)
Path('../validation.txt').write_text('\n'.join(names('gt_8192')))
p=Path('dataset/dataset.py')
s=p.read_text().replace('/data/point_cloud/PUGAN/test_pc_v2/input_2048_4X',str(test))
s=''.join(line.replace('glob.glob','sorted(glob.glob').rstrip()+')\n' if 'plys = glob.glob' in line else line for line in s.splitlines(True))
compile(s,str(p),'exec')
p.write_text(s)
p=Path('train_pufm.py')
s=p.read_text().replace('    train(model_args)',f'''    model_args.up_rate = 4
    model_args.h5_file_path = "{h5}"
    model_args.out_path = os.path.abspath("../output")
    assert model_args.pretrained_path is None and model_args.epochs == 500 and model_args.batch_size == 128
    train(model_args)''')
s=s.replace('        interval = time.time() - start','''        if epoch+1 == args.epochs:
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "final-epoch-500.pth"))
        interval = time.time() - start''').replace('if (i+1) % args.print_rate == 0:', 'if (epoch == 0 and i == 0) or (i+1) % args.print_rate == 0:')
compile(s,str(p),'exec')
p.write_text(s)
