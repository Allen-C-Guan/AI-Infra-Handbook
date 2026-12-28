"""Show cache sharing between wrappers and a minimal admission route with a bounded static branch."""
from specimen import *
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo import config

def frequent(p,i,j):return work(p,i,j)
def other(p,i,j):return work(p,i,j)
def run(src,shared,reverse,full,backend_mode='capture',limit=2):
    # Fresh compiler per test. Recreating a Python wrapper does not create a new code object.
    t._dynamo.reset()
    xs=inputs(src,7)
    gs=[];events=[];route=[]
    def receive(gm,args):
        key=len(gs)
        gs.append(dict(route=route[-1],**graph(gm)))
        if backend_mode=='capture':exe=gm.forward
        else:
            from torch._dynamo.backends.registry import lookup_backend
            exe=lookup_backend('inductor')(gm,args)
        def call(*args):
            y=exe(*args)
            events.append(key)
            return y
        return call
    left,right=(work,work) if shared else (frequent,other)
    with config.patch(recompile_limit=limit):
        static=t.compile(left,backend=receive,fullgraph=full,dynamic=False)
        dynamic=t.compile(right,backend=receive,fullgraph=full,dynamic=True)
        seq=[2,0,1,3,4,5,6,2,0] if reverse else [0,1,2,3,4,5,6,2,0]
        requests=[]
        for k in seq:
            x=xs[k]
            seen=len(gs);hit=len(events)
            shape=(len(x[0]),len(x[1]))
            hot=shape==(1896,10908)
            route.append('fixed'if hot else 'variable')
            y=(static if hot else dynamic)(*x)
            err=compatible(y,reference(x)[0])
            requests.append(dict(sample=k,selected=route[-1],build=len(gs)-seen,returned=events[hit:],diff=err))
    return dict(graphs=gs,calls=events,requests=requests,
        entries=[len(_debug_get_cache_entry_list(f))for f in (left,right)])
def main(src,out,native):
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(out.resolve().with_suffix('.cache'))
    t.set_num_threads(1)
    z={}
    for shared in (True,False):
        for reverse in (False,True):
            name=('shared'if shared else 'split')+('_variable'if reverse else '_fixed')
            r=z[name]=run(src,shared,reverse,True)
            print(name,r['calls'],r['entries'],flush=True)
    for shared in (True,False):
        name='one_budget_'+('shared' if shared else 'split')
        r=z[name]=run(src,shared,False,False,limit=1)
        print(name,r['calls'],r['entries'],flush=True)
    if native:
        z['native']=run(src,False,True,True,'inductor')
        print('inductor',z['native']['calls'],flush=True)
    dump(out,z)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'--lower'in sys.argv)
