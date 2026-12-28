"""One diagnostic at a time. Do not use this recording wrapper for timing."""
import sys,os,re,dis
from pathlib import Path
import torch as t
from torch._dynamo.backends.registry import lookup_backend
from sample import metadata,batch,write,oracle,Q
from front import ROUTES,body,simulate
def canon(s):
    s=re.sub(r'0x[0-9a-fA-F]{6,}','0xADDR',str(s))
    return re.sub(r'(?<!\w)/(?:[^/ \n"]+/)+([\w.-]+\.py)',r'\1',s)
def label(z):
    if isinstance(z,(str,t._ops.OpOverload,t._ops.HigherOrderOperator)):return str(z)
    return getattr(z,'__name__',canon(z))
def view(g):
    nodes=[]
    for n in g.graph.nodes:
        v=n.meta.get('example_value',n.meta.get('val'))
        nodes.append(dict(node=n.name,op=n.op,target=label(n.target),inputs=[u.name for u in n.all_input_nodes],
              consumers=[u.name for u in n.users],args=canon(n.args),kwargs=canon(n.kwargs),
              site=canon(n.meta.get('stack_trace','')).strip(),
              example=[metadata(x)for x in t.utils._pytree.tree_leaves(v)]if v is not None else []))
    return dict(code=canon(g.code),nodes=nodes,ops=[z['target']for z in nodes if z['op'].startswith('call_')])
def describe(exc):
    msg=canon(exc)
    lines=[v.strip()for v in msg.splitlines()if v.strip()]
    return dict(type=type(exc).__name__,reason=lines[0],user=[v for v in lines if 'front.py' in v or 'routes.py' in v],
        text=msg[:2200])
def flat(r):return t.utils._pytree.tree_map(lambda v:v.tolist() if isinstance(v,t.Tensor)else v,r)
class Backend:
    def __init__(self,mode):
        self.graphs=[];self.executions=[]
        self.compiler=lookup_backend('inductor') if mode=='inductor'else None
        self.request=None
    def __call__(self,gm,args):
        gid=len(self.graphs)
        nested={k:view(m)for k,m in gm.named_modules()if k and isinstance(m,t.fx.GraphModule)}
        self.graphs.append(dict(id=gid,request=self.request,inputs=list(map(metadata,args)),children=nested,**view(gm)))
        compiled=gm.forward if self.compiler is None else self.compiler(gm,args)
        def call(*values):
            result=compiled(*values)
            self.executions.append(dict(id=gid,request=self.request,
                inputs=list(map(metadata,values)),outputs=list(map(metadata,t.utils._pytree.tree_leaves(result)))))
            return result
        return call
def record(fn,keys,mode='capture',full=False,dynamic=False,gaps=True):
    t._dynamo.reset()
    backend=Backend(mode)
    op=fn if mode=='eager'else t.compile(fn,backend=backend,dynamic=dynamic,fullgraph=full)
    result=[]
    for key in keys:
        args=batch(key,gaps)
        expected=oracle(*args)
        backend.request=len(result)
        try:
            value=flat(op(*args))
            if fn.__name__=='compact':
                keep=sorted(set(args[1].tolist()))
                match=value==(keep,[expected[i] for i in keep])
            elif fn.__name__ in ('scalar_only','checked_size'):
                match=value==max(args[1].tolist())+1
            else:match=value==expected
            z=dict(key=key,values=value,matched=match)
        except Exception as exc:
            z=dict(key=key,error=describe(exc))
        result.append(z)
        if 'error' in z:break
    return dict(backend=mode,full=full,dynamic=dynamic,gaps=gaps,results=result,
        graphs=backend.graphs,calls=backend.executions)
def matrix(mode):
    data={}
    for name,fn in ROUTES.items():
        out={}
        for full in ([False]if mode=='eager'else [False,True]):
            trial=record(fn,['tail','last','tail','one'],mode,full)
            out[str(full)]=trial
            print(mode,name,full,len(trial['graphs']),[x['id']for x in trial['calls']],
                trial['results'][0].get('error',{}).get('reason','success')[:160],flush=True)
        data[name]=out
    return data

def extra():
    data={}
    from front import inferred,declared,guarded,tensor_if
    for fn in [guarded,tensor_if,declared,inferred]:
        data[fn.__name__]=dict(bytecode=[[v.opname,v.argrepr,v.positions.lineno]for v in dis.get_instructions(fn)],
            dynamic=record(fn,['tail','last'],'capture',True,True),
            contiguous=record(fn,['tail'],'capture',True,False,False))
    with t._dynamo.config.patch(capture_scalar_outputs=True):
        for fn in (inferred,guarded):data['opt_'+fn.__name__]=record(fn,['tail','last'])
    for name,fn in [('body',body),('loop',simulate)]:
        by={}
        for full in [False,True]:
            t._dynamo.reset();spy=Backend('capture')
            run=t.compile(fn,backend=spy,dynamic=False,fullgraph=full)
            x,i,p=batch();q=t.tensor(Q);spy.request=0
            try:
                if name=='body':
                    for _ in range(3):q=run(x,i,p,q)
                else:q=run(x,i,p,q,3)
                r=dict(values=q.tolist())
            except Exception as e:r=dict(error=describe(e))
            by[str(full)]=dict(graphs=spy.graphs,calls=spy.executions,**r)
        data[name]=by
    return data
def main(dest,mode):
    t.set_num_threads(1)
    dest=dest.resolve()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(dest.parent/('cache-'+dest.stem))
    data={'torch':t.__version__,'revision':t.version.git_version,
        'config':[t._dynamo.config.capture_scalar_outputs,t._dynamo.config.capture_dynamic_output_shape_ops]}
    if mode=='extra':data.update(extra())
    else:data['runs']=matrix(mode)
    write(dest,data)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
