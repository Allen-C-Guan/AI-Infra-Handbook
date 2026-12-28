"""Private local cache and synthetic geometries. One process per cold test run."""
import os,hashlib,json,pathlib,argparse,sys
root=pathlib.Path(__file__).resolve().parent
def files():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(root.iterdir())if p.suffix in ('.py','.txt','.json')}
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=pathlib.Path);p.add_argument('--npu',action='store_true')
    p.add_argument('--seed',type=int,default=411)
    a=p.parse_args();d=a.out.resolve();d.mkdir()
    os.chdir(d)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    import torch as t
    import cost,identity,races
    t.set_num_threads(1)
    cfg=dict(machine=os.uname().machine,python=sys.version.split()[0],seed=a.seed,
       files=files(),cpus=sorted(os.sched_getaffinity(0)),torch=t.__version__,git=t.version.git_version,device='cpu')
    def save(k,v):
        with (d/(k+'.json')).open('x')as f:json.dump(v,f,allow_nan=False,separators=(',',':'))
    dev='cpu'
    if a.npu:
        import torch_npu as ext
        num=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        if not num.isdigit()or t.npu.device_count()!=1:p.error('assign one idle device')
        dev='npu:0';t.npu.set_device(0);t.npu.matmul.allow_hf32=False
        cfg.update(physical=int(num),device=t.npu.get_device_name(0),revision=ext.version.git_version,ext=ext.__version__,hf32=False)
        if '950DT'not in cfg['device']:p.error('tests target 950DT')
    save('config',cfg)
    if a.npu:save('fft',cost.fourier(a.seed))
    else:
        r=races.all_races()
        for _ in range(7):assert r==races.all_races()
        save('races',r)
    save('identity',identity.semantic(dev))
    save('cost',cost.jobs(dev,a.seed))
    print('validated',dev,a.seed)
if __name__=='__main__':main()
