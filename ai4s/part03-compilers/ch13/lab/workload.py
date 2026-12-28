"""A whole request. Input generation is separate from the controlled validation and time loop."""
from contextlib import nullcontext
from pathlib import Path
import sys,torch as t
from sample import batch,Q,oracle,write,validate_shape,ROWS
from routes import Layout,checked,reduce_rows,pack,finish,ALTERNATIVES
from front import guarded

def build(n):
    if n==4:return [batch('tail'),batch('last')],t.tensor(Q)
    # Each topology has one different empty row. No change in row/edge counts.
    e=3*(n-1)
    x=(t.arange(e*8,dtype=t.long).reshape(e,8)%11-5).float()
    ptr0=t.arange(n+1).clamp(max=n-1)*3
    ptr1=(t.arange(n+1)-1).clamp(min=0)*3
    i=t.arange(n-1).repeat_interleave(3)
    return [(x,i,ptr0),(x,i+1,ptr1)],(t.arange(n*8).view(n,8)%7-3).float()
def series(n,changing,steps):
    data,q=build(n)
    return [(s if changing else 0,data[s%2 if changing else 0])for s in range(steps)],q

def reference(frames,q):
    v=q.tolist()
    for rev,(x,i,p)in frames:
        z=oracle(x,i,p,len(v))
        v=[[b+.5*a for a,b in zip(s,r)]for s,r in zip(v,z)]
    return v

def rollout(frames,q,route,fn,mark=False):
    """Each revision identifies a single, ordered topology. The measured request owns its plan."""
    def scope(name):return t.profiler.record_function('job13/'+name) if mark else nullcontext()
    last=None;ctx=None
    n=len(q)
    for rev,(x,i,p)in frames:
        if route in ('eager','plan','vector','redundant','recheck'):
            if rev!=last or route=='recheck':
                with scope('validate'):ctx=Layout(x,i,p,n,rev,vector=route=='vector')
                last=rev
            with scope('sum'):y=ctx.apply(x,rev,fn)
        else:
            with scope('ingress'):
                validate_shape(x,i,p,n)
                args=pack(x,i,p,n,1<<(i.numel()-1).bit_length()) if route=='bucket' else (x,i,p)
            with scope('check_sum'):pair=fn(*args)
            with scope('status'):y=finish(pair)
        with scope('advance'):q=q*.5+y
    with scope('log'):audit=q[-1,0].item()
    return q,audit

def functions(compiled):
    if not compiled:return dict(eager=reduce_rows,plan=reduce_rows,vector=reduce_rows,redundant=guarded,recheck=reduce_rows,**ALTERNATIVES)
    plain=t.compile(reduce_rows,fullgraph=True,dynamic=False)
    inner={n:t.compile(fn,fullgraph=True,dynamic=False) for n,fn in ALTERNATIVES.items()}
    return dict(eager=reduce_rows,plan=plain,vector=plain,redundant=t.compile(guarded,fullgraph=False,dynamic=False),
                recheck=plain,**inner)
def record(route,changing):
    fn=functions(False)[route]
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True)as p:
        with t.profiler.record_function('job13/read'):
            frames,q=series(4,changing,3)
        value,out=rollout(frames,q,route,fn,True)
    events=[]
    for e in p.events():
        if e.name.startswith('job13/') or e.name in ('aten::max','aten::item','aten::index_add'):
            parent=e.cpu_parent
            while parent and not parent.name.startswith('job13/'):parent=parent.cpu_parent
            events.append([e.name,parent.name if parent else None])
    assert value.tolist()==reference(frames,q)
    return dict(value=value.tolist(),logged=out,events=events)
if __name__=='__main__':
    t.set_num_threads(1)
    write(sys.argv[1],{route+'_'+str(int(change)):record(route,change)for route in ('plan','redundant','recheck')for change in (False,True)})
