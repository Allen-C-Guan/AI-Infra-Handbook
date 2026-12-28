"""Three fresh processes. Disable only AOTAutograd's cache so the Inductor layer is observable."""
from pathlib import Path
import os,json,sys,subprocess
def worker(src,out):
    import torch as t
    from torch._dynamo.utils import counters
    from torch._dynamo.backends.registry import lookup_backend
    from torch._functorch import config as fc
    from torch._inductor import config as ic
    from specimen import inputs,make,compatible,reference,dump
    assert ic.fx_graph_cache and not fc.enable_autograd_cache
    t.set_num_threads(1)
    xs=inputs(src,3)
    result=dict(issued=0,calls=[],sequence=[])
    def backend(gm,args):
        gid=result['issued']
        result['issued']+=1
        f=lookup_backend('inductor')(gm,args)
        def run(*a):
            y=f(*a)
            result['calls'].append(gid)
            return y
        return run
    op=make('static',backend)
    counters.clear()
    for k in (0,1,2,0):
        y=op(*xs[k])
        diff=compatible(y,reference(xs[k])[0])
        result['sequence'].append(dict(index=k,err=diff,issued=result['issued'],
            lookup={k:v for k,v in counters['inductor'].items()if k.startswith('fxgraph_cache_')}))
    dump(out,result)
def main(src,dest):
    dest=dest.resolve();dest.mkdir()
    result={}
    for name,cache in [('cold','same'),('shared','same'),('separate','other')]:
        env=dict(os.environ,TORCHINDUCTOR_FX_GRAPH_CACHE='1',TORCHINDUCTOR_AUTOGRAD_CACHE='0',
            TORCHINDUCTOR_CACHE_DIR=str(dest/cache),TORCHINDUCTOR_COMPILE_THREADS='1')
        path=dest/(name+'.json')
        with path.with_suffix('.log').open('x')as f:
            subprocess.run([sys.executable,__file__,str(src),str(path),'worker'],env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
        result[name]=json.loads(path.read_text())
        print(name,result[name]['sequence'][-1],flush=True)
    with (dest/'result.json').open('x')as f:json.dump(result,f,indent=1)
if __name__=='__main__':
    (worker if len(sys.argv)>3 else main)(*map(Path,sys.argv[1:3]))
