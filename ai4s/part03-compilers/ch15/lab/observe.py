"""Record regions, actual successful calls, and guard failures. Never use this wrapper to time production."""
from specimen import *
from torch._dynamo import config
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from contextlib import nullcontext
def toy(n,e):
    if n==0 and e:raise ValueError
    p=t.arange(2*n,dtype=t.float32).view(n,2)*.25
    i=t.arange(e)%max(1,n)
    return p,i,(i+1)%max(1,n)
def examples():
    p,i,j=toy(4,3)
    # Same shape, non-unit feature stride, same dtype.
    wide=p.new_full((4,5),-9);wide[:,1::2]=p
    offset=p.new_full((5,2),-9);offset[1:]=p
    return dict(base=(p,i,j),new_data=(p+2,i.flip(0),j.flip(0)),permute=(p,i.flip(0),j.flip(0)),
        different_i=(p,t.tensor([0,3,2]),j),vertices=(toy(5,3)[0],i,j),edge4=toy(4,4),
        edge5=toy(4,5),edge2=toy(4,2),wide=(wide[:,1::2],i,j),shift=(offset[1:],i,j),
        zero=toy(0,0),isolated=toy(4,0),single=toy(1,1),one=toy(4,1),grad=(p.clone().requires_grad_(),i,j))
def error(e):return dict(kind=type(e).__name__,message=str(e).splitlines()[0])
def probe(items,mode,selected=None,full=True,limit=None,verbose=False):
    t._dynamo.reset()
    graphs=[];calls=[];series=[]
    def receive(gm,args):
        idx=len(graphs)
        graphs.append(graph(gm))
        def run(*args):
            out=gm.forward(*args)
            calls.append(idx)
            return out
        return run
    original=work if selected is None else weighted
    with config.patch(recompile_limit=limit) if limit is not None else nullcontext():
        prepare(mode,[x for _,x in items])
        op=make(mode,receive,full)if selected is None else t.compile(weighted,backend=receive,fullgraph=full,dynamic=False)
        for turn,(name,args)in enumerate(items):
            if verbose:print('REQUEST',name,file=sys.stderr,flush=True)
            f=len(graphs);c=len(calls)
            expected=reference(args)[0]
            r=dict(name=name,layout=list(map(scope,args)))
            try:
                if selected is not None:
                    scale=selected[turn]
                    expected=expected*scale
                    r['argument']=str(scale)if type(scale)is float else 'tensor'
                    y=op(*args,scale)
                else:y=call(op,mode,args)
                r['error_max']=compatible(y,expected)
                r['sum']=y.detach().double().sum().item()
            except Exception as e:
                r['error']=error(e)
                if not (full and type(e).__name__=='FailOnRecompileLimitHit'):raise
            r.update(issued=len(graphs)-f,calls=calls[c:],entries=len(_debug_get_cache_entry_list(original)))
            series.append(r)
            if 'error'in r:break
    return dict(graphs=graphs,calls=calls,series=series)
def probes(root,verbose):
    cases=examples()
    def seq(names):return [(k,cases[k])for k in names.split()]
    def scalar(use):
        return [t.tensor(v)if use else v for v in (1.,2.,1.)]
    z={}
    def once(name,*a,**kw):
        if verbose:print('PROBE',name,file=sys.stderr,flush=True)
        result=z[name]=probe(*a,**kw,verbose=verbose)
        print(name,len(result['graphs']),result['calls'][:14],flush=True)
    once('one_change',seq('base new_data different_i shift wide vertices edge5 grad base'),'static')
    once('float',seq('base base base'),'static',scalar(False))
    once('tensor',seq('base base base'),'static',scalar(True))
    once('auto_late',seq('base vertices edge5 vertices base'),'auto')
    once('duck',seq('edge4 edge5 edge4 edge2 base'),'dynamic')
    once('special',seq('base edge5 one isolated single zero base'),'dynamic')
    once('alias', [('first',toy(4,3)),('same_object',(cases['base'][0],cases['base'][1],cases['base'][1]))],'static')
    for mode in K:
        once('mesh_'+mode,[(str(i),x)for i,x in enumerate(inputs(root))],mode)
    if verbose:return
    for full in (False,True):
        items=inputs(root)
        once('three_'+str(full),[(str(i),items[i])for i in [0,2,3,4,0,2,4,5,6,1]],'static',limit=3,full=full)
    for mode in ('static','auto','dynamic','bucket'):
        items=inputs(root,100)
        once('trace_'+mode,[(str(i),items[i])for i in list(range(100))+[0,1,5,6,96,99]],mode,full=False)
    return dict(source=load(root/'source.json')['source'],torch=t.__version__,rev=t.version.git_version,
        limits=[config.recompile_limit,config.accumulated_recompile_limit],cases=z)
if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[2]=='--log':probes(Path(sys.argv[1]),True)
    else:dump(sys.argv[2],probes(Path(sys.argv[1]),False))
