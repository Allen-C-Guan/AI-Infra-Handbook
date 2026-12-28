"""Run from the installed board environment. Activity only; not part of the timings."""
import os,sys,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import device,torch as t
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    import torch_npu
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    ops,lib,meta=device.imports(sys.argv[2],sys.argv[3])
    folder=Path(sys.argv[1]).resolve();folder.mkdir();os.chdir(folder)
    p=ops.boundaries('skew');b=8
    original=ops.make('skew',b,2)
    x,d,dy=[v.to('npu:0')for v in original]
    full=t.tensor([0]+[i*140+y for i in range(b)for y in p[1:]],device='npu:0')
    truth=ops.reference(original)
    jobs=dict(index=lambda:x.new_zeros((8*b,37)).index_add(0,d,x),
              page=lambda:ops.push(x,list(p),5,-1,False,16),
              split=lambda:ops.push(x,*ops.Plan(p,4).split().config),
              library=lambda:lib.segment_sum_csr(x,full))
    for f in jobs.values():assert t.equal(f().cpu(),truth[0])
    obs=ops.profile(jobs,folder/'windows',3,461)
    with (folder/'profile.json').open('x')as f:
        json.dump(dict(meta=meta,ids=[ops.digest(v)for v in original],events=obs,
           script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f,separators=(',',':'))
    print('profiled',len(obs['windows']),flush=True)
