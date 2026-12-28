"""Disclose the kernel and event evidence behind the storage trade-off."""
from budget import *
from lower import evidence
def main(dest):
    dest=dest.resolve();dest.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(dest/'cache')
    t.set_num_threads(1)
    data=inputs();gold=step(full,data)
    z={}
    for k in ('full','low','small'):
        d=dest/k
        t._dynamo.reset()
        with configure(k),ic.patch({'trace.enabled':True,'trace.debug_dir':str(d),'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
            f=make(k)
            check_num(step(f,data),gold)
            obs,r=profile(f,data);err=check_num(r,gold)
        programs=[evidence(f)for f in sorted(d.rglob('output_code.py'),key=lambda p:int(p.parent.name.split('.')[-1]))]
        print(k,[[a[1][:120]for a in p['calls']]for p in programs],flush=True)
        z[k]=dict(programs=programs,observation=obs,error=err)
    dump(dest/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]))
