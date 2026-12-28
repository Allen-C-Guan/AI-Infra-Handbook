"""A single layer, the graph visible to a caller, and underlying CPU events."""
import torch as t,sys,json
from torch.fx.experimental.proxy_tensor import make_fx
from pathlib import Path
from testing import sample
from compare import make
import rows
from extension import load
from bounds import failure
from plan import Plan

def trace(fn):
    x,p,g,v=sample()
    rows.checked(x,p)
    def layer(q,ptr):return fn(q*2,ptr).relu()
    gm=make_fx(layer)(x,p)
    assert t.equal(gm(x,p),layer(x,p))
    x,p,g,y,dx=make(1,True)
    x.requires_grad_()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
        with t.profiler.record_function('measure/f'):got=fn(x,p)
        with t.profiler.record_function('measure/b'):gx,=t.autograd.grad(got,x,g)
    assert t.equal(got,y) and t.equal(dx,gx)
    record=[]
    for event in prof.events():
        if event.name not in ('aten::copy_','aten::contiguous','aten::clone','aten::segment_reduce',
                              'aten::repeat_interleave','aten::index_select','aten::index_add',
                              'rowbook::reduce','rowcpu::reduce','aten::_segment_reduce_backward'):continue
        hist=[];w=event.cpu_parent
        while w:
            hist.append(w.name);w=w.cpu_parent
        record.append(dict(name=event.name,parent=hist,input=event.input_shapes))
    return dict(ops=[str(n.target)for n in gm.graph.nodes if n.op=='call_function'],code=gm.code,events=record)
def choose(x,p,request,frozen=False):
    if request not in ['values','grad','force_train']:raise ValueError('unknown consumer')
    rows.checked(x,p)
    if frozen:return 'prepared'
    return 'native' if request in ('values','grad') else 'composition'
def guard():
    x,p,g,v=sample()
    info={}
    for request in ('values','grad','force_train'):
        y=choose(x,p,request);fixed=choose(x,p,request,True)
        info[request]=[y,fixed]
        assert t.equal((rows.native if y=='native' else rows.composite)(x,p),Plan(x,p,1).apply(x,1))
    info['rejected']=failure(lambda:choose(x,p+1,'force_train'))
    return info

def main(out,so=None):
    t.set_num_threads(1)
    methods=dict(native=rows.native,composition=rows.composite,wrapped=rows.correct)
    if so:methods['cpp']=load(Path(so))
    data={k:trace(fn)for k,fn in methods.items()}
    for k,d in data.items():print(k,d['ops'],[(q['name'],q['input'][0])for q in d['events']if q['name']=='aten::copy_'])
    with out.open('x')as f:json.dump(dict(cases=data,guard=guard()),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
