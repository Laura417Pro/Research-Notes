from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, subprocess, sys, numpy as np
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parent
data=root.parents[1]/'dataset'
def norm(x):
    x=x-x.mean(axis=0)
    return x/np.linalg.norm(x,axis=1).max()
def score(f):
    gt=truth/f.name
    mesh=meshes/(f.stem+'.off')
    pred,ref=np.loadtxt(f),np.loadtxt(gt)
    assert pred.shape==ref.shape==(8192,3) and np.isfinite(pred).all()
    x,y=norm(pred),norm(ref)
    a=cKDTree(y).query(x)[0]**2
    b=cKDTree(x).query(y)[0]**2
    dest=surface/f.name
    if not dest.exists(): dest.symlink_to(f)
    dist=surface/(f.stem+'_point2mesh_distance.xyz')
    if not dist.exists():
        with dest.with_suffix('.log').open('w') as log:
            subprocess.run([root/'evaluation',mesh,dest],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=150)
    z=np.loadtxt(dist)
    assert z.shape==(8192,4) and not np.isinf(z).any() and np.isfinite(z[:,3]).any()
    return [f.name,(a.mean()+b.mean())*1e4,max(a.max(),b.max())*1e3,np.nanmean(z[:,3])*1e3,(a.max()+b.max())*1e3]
for ds in sys.argv[1:]:
    folder=root/ds
    meshes=data/('PU1K/test/original_meshes' if ds=='pu1k' else 'PU-GAN/test')
    truth=folder/'truth' if ds!='poisson' else data/'PU-GAN/test_pointcloud/input_2048_4X/gt_8192'
    surface=folder/'surface'
    surface.mkdir(exist_ok=True)
    files=sorted((folder/'pcd').glob('*.xyz'))
    assert {p.name for p in files}=={p.name for p in truth.glob('*.xyz')} and len(files)==(127 if ds=='pu1k' else 27)
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(score,files))
    avg=np.mean([row[1:] for row in rows],axis=0)
    distances=np.concatenate([np.loadtxt(surface/(p.stem+"_point2mesh_distance.xyz"),usecols=3) for p in files])
    avg[2]=np.nanmean(distances)*1e3
    print(ds,"NaN",np.isnan(distances).sum(),"total",distances.size,flush=True)
    with (folder/'metrics.csv').open('w') as out:
        w=csv.writer(out)
        w.writerow(['file','CD_x1e4','HD_max_x1e3','P2F_x1e3','HD_sum_x1e3'])
        w.writerows(rows)
        w.writerow(['mean',*avg])
    print(ds,len(rows),avg,flush=True)
