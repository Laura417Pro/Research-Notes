from pathlib import Path
import numpy as np,re,os
from scipy.spatial import cKDTree
D=Path(__file__).parent
for ds,n in [('pugan',27),('pu1k',127)]:
 p,q=Path(os.environ['R'])/ds,D/ds/'pcd'
 names=lambda d:{f.name for f in d.glob('*.xyz')}
 assert names(p/'input')==names(p/'truth')==names(q) and len(names(q))==n
 scores=[]
 for name in sorted(names(q)):
  a,x,y=[np.loadtxt(d/name) for d in (p/'input',q,p/'truth')]
  assert a.shape==(2048,3) and x.shape==y.shape==(8192,3) and np.isfinite(a).all()
  scores.append(sum(np.mean(cKDTree(u).query(v)[0]**2) for u,v in [(x,y),(y,x)])/2)
 logged=float(re.search('Average chamfer dis: ([0-9.e+-]+)',(D/(ds+'.log')).read_text()).group(1))
 print(ds,n,np.mean(scores),logged,flush=True)
 assert np.isclose(logged,np.mean(scores),rtol=1e-5,atol=1e-10)
