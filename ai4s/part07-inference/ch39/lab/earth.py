"""Optional upstream lab. Run the fixed leaf module and selected caller methods."""
from __future__ import annotations
import sys,ast,os,importlib.util,hashlib,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import xarray as xr
manifest={
 'work.py':'42a7fdcced7392b235a0c4cac52842dcb5d59a2fbca0d3980530d523b09996ab',
 'runner.py':'d57e325ac74668daa08c7cd344dc2320e92381b8dcb01306fbf150198f6d021a',
 'pipeline.py':'b30f9a3b8d9e4a64605650ac4fee57ccaf942121921935ab5b34ab611b8b582e'}
def load(root):
    raw={name:(root/'earth2studio/run'/name).read_bytes()for name in manifest}
    if {k:hashlib.sha256(v).hexdigest()for k,v in raw.items()}!=manifest:raise ValueError('check upstream version')
    w=importlib.util.module_from_spec(importlib.util.spec_from_loader('original_work',loader=None))
    sys.modules[w.__name__]=w
    exec(compile(raw['work.py'],'work.py','exec'),vars(w))
    env=dict(member_seed=w.member_seed,xr=xr,np=np)
    tree=ast.parse(raw['runner.py'])
    fun=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('_seed_model','_perturb','_perturb_member')]
    tree=ast.parse(raw['pipeline.py'])
    fun+=[a for a in tree.body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')=='MANIFEST_VERSION']
    fun+=[f for a in tree.body if isinstance(a,ast.ClassDef)and a.name=='Pipeline'for f in a.body if getattr(f,'name',None)=='_manifest']
    assert len(fun)==5
    exec(compile(ast.Module(body=fun,type_ignores=[]),'methods','exec'),env)
    return w,NS(**env)
class Spy:
    stochastic=True
    def __init__(self):self.calls=[]
    def set_rng(self,k,reset):
        assert reset
        self.calls.append(k)
    def __call__(self,x):return x
def test(es,d):
    w,p=load(es)
    stamp=np.datetime64('2024-05-01')
    def make(ids,n,h=24):return w.work_items([stamp],np.timedelta64(h,'h'),ids,n)
    def observe(item):
        model=Spy();noise=Spy()
        p._seed_model(391,item.time,item.member_ids[0],model)
        x=xr.DataArray(np.zeros((len(item.member_ids),2)),dims=['ensemble','cell'])
        p._perturb(noise,x,391,item,'cpu')
        assert noise.calls==[w.member_seed(391,stamp,m)for m in item.member_ids]
        return dict(members=list(item.member_ids),model=model.calls,perturbation=noise.calls)
    group=make([0,1],2);reverse=make([1,0],2);single=make([0,1],1)
    spy=[observe(x)for x in group+reverse+single]
    def schema(items):
        # No stores or field declarations in this caller probe. Keep seed and grouping logic.
        return p._manifest(NS(output={},runner=NS(seed=391)),{},items)
    desc=schema(single)
    def new(version='alpha',folder='job'):return w.ProgressStore(d/folder,tags={'model':version})
    store=new()
    attempt=store.setup(desc);store.open(desc,attempt=attempt)
    store.mark_done(single[0]);store.close()
    path=list((d/'job').glob('done-*.log'))[0]
    saved=json.loads(path.read_text())
    # A torn last line in a separate copy must not turn the second member into a success.
    bad=new(folder='torn')
    first=bad.setup(desc)
    (d/'torn'/path.name).write_bytes(path.read_bytes()+json.dumps({**saved,'members':[1]}).encode())
    bad.open(desc,attempt=first)
    dropped=[bad.is_done(q)for q in single];bad.close()
    re=new();attempt=re.setup(desc);re.open(desc,attempt=attempt)
    before=[re.is_done(t)for t in single+group+make([0],1,12)]
    left=[list(i.member_ids)for i in re.remaining(single)]
    re.mark_done(single[1]);both=re.is_done(group[0]);re.close()
    mismatch=[]
    for args,v in [(group,'alpha'),(single,'beta')]:
        q=new(v)
        try:q.open(schema(args))
        except ValueError as e:mismatch.append(str(e).split('differing keys: ')[1].split('.')[0])
        else:raise AssertionError()
    assert mismatch==['member_groups','tags']
    return dict(files=manifest,spy=spy,manifest=desc,record=saved,only0=before,left=left,
                after1=both,torn=dropped,mismatch=mismatch)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    es,d=map(Path,sys.argv[1:])
    d.mkdir()
    out=test(es,d)
    with (d/'upstream.json').open('x')as f:json.dump(out,f,indent=1)
