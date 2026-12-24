import numpy as np, re
from pathlib import Path
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parent
for ds in ('poisson','pugan','pu1k'):
    gt=root/ds/'truth' if ds!='poisson' else root.parents[1]/'dataset/PU-GAN/test_pointcloud/input_2048_4X/gt_8192'
    values=[]
    for f in sorted((root/ds/'pcd').glob('*.xyz')):
        x,y=np.loadtxt(f),np.loadtxt(gt/f.name)
        a,b=cKDTree(y).query(x)[0]**2,cKDTree(x).query(y)[0]**2
        values.append([(a.mean()+b.mean())/2,max(a.max(),b.max())])
    cd,hd=np.mean(values,axis=0)
    logged=float(re.search(r'Average chamfer dis: ([0-9.e+-]+)',(root/(ds+'.log')).read_text()).group(1))
    print(ds,len(values),cd*1e4,hd*1e3,abs(logged-cd),flush=True)
    assert np.isclose(cd,logged,rtol=1e-5,atol=1e-10)
