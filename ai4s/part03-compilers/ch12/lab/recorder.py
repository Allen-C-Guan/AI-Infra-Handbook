"""Dynamo callback and execution wrapper are intentionally separate."""
import json,re,sys,traceback
from pathlib import Path
import torch as t
from torch.utils._python_dispatch import TorchDispatchMode
from fields import (store,signature,mesh_args,mesh,reference,flat,recap,
                    spectrum_args,spectrum,pin_args,physics,roll,ring_args,adaptive)

def stable(text):
    text=re.sub(r'0x[0-9a-fA-F]{8,}','0xADDR',str(text))
    text=re.sub(r'(?<![a-zA-Z0-9_])/(?:[^/ \n"]+/)+([\w.-]+\.py)',r'\1',text)
    return text
def name(target):
    if isinstance(target,str):return target
    if isinstance(target,t._ops.OpOverload):return str(target)
    return getattr(target,'__name__',stable(target))
def graph(gm):
    listing=[]
    for n in gm.graph.nodes:
        info=n.meta.get('example_value',n.meta.get('val'))
        stack=stable(n.meta.get('stack_trace','')).strip()
        listing.append(dict(name=n.name,op=n.op,target=name(n.target),
            inputs=[v.name for v in n.all_input_nodes],users=[v.name for v in n.users],
            example=signature(info)if info is not None else [],stack=stack))
    return dict(code=stable(gm.code),nodes=listing,
        ops=[n['target']for n in listing if n['op'].startswith('call_')])
class Observe:
    def __init__(self,real=None):
        self.real=real
        self.graphs=[]
        self.calls=[]
        self.request=0
    def __call__(self,gm,examples):
        gid=len(self.graphs)
        self.graphs.append(dict(id=gid,signature=signature(examples),**graph(gm)))
        run=gm.forward if self.real is None else self.real(gm,examples)
        def execute(*args):
            r=run(*args)
            self.calls.append(dict(graph=gid,request=self.request,inputs=signature(args),outputs=signature(r)))
            return r
        return execute

class Trace(TorchDispatchMode):
    def __init__(self):super().__init__();self.events=[]
    def __torch_dispatch__(self,op,kinds,args=(),kwargs=None):
        loci=[[e.name,e.lineno,e.line]for e in traceback.extract_stack() if e.filename.endswith('fields.py')]
        y=op(*args,**(kwargs or {}))
        self.events.append(dict(target=str(op),site=loci,output=signature(y)))
        return y

def captured(fn,groups,full=True,dynamic=False):
    t._dynamo.reset()
    spy=Observe()
    result=t.compile(fn,backend=spy,fullgraph=full,dynamic=dynamic)
    calls=[];args_used=[]
    for i,args in enumerate(groups):
        spy.request=i
        args_used.append(recap(args))
        calls.append(recap(result(*args)))
    return dict(graphs=spy.graphs,executions=spy.calls,inputs=args_used,results=calls)

def main(dest):
    t.set_num_threads(1)
    q={}
    for key,expand,keep in [('mesh',False,False),('explicit',True,False),('deliver',False,True)]:
        args=mesh_args()
        spy=Trace()
        with spy: r=mesh(*args,expand,keep)
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True)as prof:
            mesh(*args,expand,keep)
        events=[dict(op=e.name,parent=e.cpu_parent.name if e.cpu_parent else None,inputs=e.input_shapes)
                for e in prof.events()if e.name.startswith('aten::')]
        data=captured(lambda x,i,j,w:mesh(x,i,j,w,expand,keep),[args])
        q[key]=dict(eager=recap(r),dispatch=spy.events,events=events,**data)
        assert flat(r)==data['results'][0]['values']==(list(reference(args))if keep else reference(args)[0])
    groups=[mesh_args(n) for n in (0,2,3)]
    q['symbolic']=captured(mesh,groups,dynamic=True)
    for z,args in zip(q['symbolic']['results'],groups):assert z['values']==reference(args)[0]
    q['gaps']=captured(mesh,[mesh_args(),mesh_args(gaps=True)])
    q['spectrum']=captured(spectrum,[spectrum_args(n)for n in (8,9)])
    q['physics']=captured(physics,[pin_args()])
    q['last']=captured(roll,[ring_args()])
    q['history']=captured(lambda x,a:roll(x,a,True),[ring_args()])
    inputs=[(*ring_args(),t.tensor(z))for z in (.5,1.5,.5)]
    try:captured(adaptive,inputs[:1])
    except Exception as err:q['reject']=[type(err).__name__,stable(err).splitlines()[0]]
    else:raise AssertionError
    q['dynamic']=captured(adaptive,inputs,full=False)
    for k,v in q.items():
        if 'graphs' in v:print(k,[len(g['ops'])for g in v['graphs']],[p['graph']for p in v['executions']],flush=True)
    store(dest,q)
if __name__=='__main__':main(sys.argv[1])
