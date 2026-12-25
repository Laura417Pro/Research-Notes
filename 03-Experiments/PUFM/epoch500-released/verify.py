"""Run from pointcloud-repro with its own Python runtime. Argument is the new run folder."""
from pathlib import Path
import numpy as np, csv, sys, json
from evaluate_model import geometric_metrics, builtin_cases
from types import SimpleNamespace
root=Path(sys.argv[1])
for ds,count in [('pugan',27),('pu1k',127)]:
    old=Path('runs/pufm-S0jStOrc')/ds/'eval-4x-released'
    new=root/ds
    fields=['CD_squared_mean','HD_reference','P2F','JSD_grid28_base2']

    tables=[]
    for base in (old,new):
        config=json.loads((base/'settings.json').read_text())
        assert config['sampling']=='released' and config['seed']==21 and config['rate']==4 and config['noise']=='none'
        rows=list(csv.DictReader((base/'metrics.csv').open()))
        assert len(rows)==count+1 and rows[-1]['name']=='mean'
        table={r['name']:np.array([float(r[k]) for k in fields]) for r in rows}
        assert len(table)==count+1
        np.testing.assert_allclose(np.mean([table[r['name']] for r in rows[:-1]],axis=0),table['mean'],rtol=1e-10)
        tables.append(table)
    delta=[]
    for name,sparse,truth,mesh in builtin_cases(SimpleNamespace(dataset=ds,rate=4,seed=21,sampling='released',noise='none')):
        assert sparse.shape==(2048,3) and truth.shape==(8192,3)
        diffs=[]
        for folder,table in zip((old,new),tables):
            pts=np.loadtxt(folder/'predictions'/(name+'.xyz'),dtype=np.float32)
            assert pts.shape==truth.shape and np.isfinite(pts).all()
            scores=geometric_metrics(pts,truth,mesh,'pufm')
            diffs.append(np.array([scores[k] for k in fields])-table[name])
        delta.append(diffs)
    assert len(delta)==count
    np.testing.assert_array_equal(delta,np.zeros_like(delta))
    print(ds,count,'max absolute error per metric',np.abs(delta).max(axis=0),flush=True)
    print('mean difference',np.mean(delta,axis=0),flush=True)
    print('old/new',np.array([t['mean'] for t in tables])*[1e4,1e3,1e3,1],flush=True)
    print('change %',(tables[1]['mean']/tables[0]['mean']-1)*100,flush=True)
