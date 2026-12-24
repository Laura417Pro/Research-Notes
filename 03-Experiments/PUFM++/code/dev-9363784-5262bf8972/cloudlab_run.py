"""One JSONL stream per invocation, outside the synchronized source tree."""
import os, difflib, shutil
import json
import time
from pathlib import Path


def archive(root,folder,run):
    target=folder.parent/'snapshots'/run
    original=root.parent/'Enhanced_PUFM-main'
    if not original.is_dir(): return '未找到原版，未生成对比'
    target.mkdir(parents=True,exist_ok=False)
    def sources(tree):
        return {p.relative_to(tree):p for p in tree.rglob('*')
                if p.suffix in {'.py','.cu','.h','.cpp','.sh','.yaml','.yml','.cuh'}
                and p.is_file() and not p.is_symlink()
                and not any(k.startswith('.') or k in ('build','output','logs','data','runs','weights','venv')
                            for k in p.relative_to(tree).parts)}
    before,after=sources(original),sources(root)
    changes=[]
    patch=[]
    for rel in sorted(set(before)|set(after)):
        if rel in after:
            dest=target/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(after[rel],dest)
        a=before[rel].read_bytes() if rel in before else b''
        b=(target/rel).read_bytes() if rel in after else b''
        if a==b: continue
        lines=list(difflib.unified_diff(a.decode(errors='replace').splitlines(True),
                   b.decode(errors='replace').splitlines(True),'original/'+str(rel),'snapshot/'+str(rel)))
        patch.extend(lines)
        plus=sum(l.startswith('+') for l in lines[2:])
        minus=sum(l.startswith('-') for l in lines[2:])
        changes.append(f'{rel} +{plus}/−{minus}')
    (target/'changes.diff').write_text(''.join(patch),encoding='utf8')
    return '相对原版 · '+('，'.join(changes) or '代码无变化')

class Run:
    def __init__(self,stage,args):
        root=Path(__file__).resolve().parent
        version=root/'.cloudlab-version'
        folder=Path(os.environ.get('CLOUDLAB_RUNS',root.parent/'runs'))
        self.path=folder/f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl"
        self.row=dict(version=version.read_text().strip() if version.exists() else 'local',
                      config={k:getattr(args,k,None) for k in ('dataset','lr','batch_size','epochs','optim')},
                      epoch=0,total=51 if stage=='S3' else args.epochs,
                      unit='采样步' if stage=='S3' else 'Epoch',metrics={})
        try:
            self.row['changes']=archive(root,folder,self.path.stem)
        except OSError as exc:
            self.row['changes']='快照保存失败'
            print('CloudLab:',exc)
        self.write('running')

    def update(self,step,**metrics):
        self.row.update(epoch=step,metrics=metrics)
        self.write('running')

    def write(self,status):
        try:
            self.path.parent.mkdir(exist_ok=True,parents=True)
            with self.path.open('a',encoding='utf8') as stream:
                stream.write(json.dumps(dict(self.row,status=status,time=int(time.time())),allow_nan=False)+'\n')
        except (OSError,ValueError,TypeError) as err:
            print('CloudLab unavailable:',err)

    def __enter__(self):
        return self

    def __exit__(self,exc,*rest):
        self.write('failed' if exc else 'completed')
