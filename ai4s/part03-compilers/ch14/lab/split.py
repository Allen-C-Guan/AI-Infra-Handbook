"""Instrument only the diagnostic job. Observe the actual flow network constructed by this build."""
from subject import *
import math,networkx as nx
from unittest.mock import patch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition as cut, default_partition as plain
from torch._functorch import config as conf

def flow_recorder(dst):
    original=nx.minimum_cut
    def solve(g,u,v,**kw):
        value,(left,right)=original(g,u,v,**kw)
        def cap(d):return d['capacity'] if math.isfinite(d['capacity'])else 'inf'
        rows=[[x,y,cap(d)]for x,y,d in g.edges(data=True)]
        edges=sorted(e for e in rows if e[0]in left and e[1]in right)
        assert value==sum(c for _,_,c in edges)
        dst.append(dict(source=u,sink=v,edges=rows,value=value,selected=edges,source_side=sorted(left)))
        return value,(left,right)
    return patch.object(nx,'minimum_cut',solve)
def tensors(values):
    return [x for x in t.utils._pytree.tree_leaves(values)if isinstance(x,t.Tensor)]
def note(values,ids):
    out=[]
    for x in tensors(values):
        key=x.untyped_storage()._cdata
        out.append(dict(storage=ids.setdefault(key,len(ids)),extent=x.untyped_storage().nbytes(),**meta(x)))
    return out
def probe(name,policy,keys=('tail','short','wrong','last'),budget=1.0,decomp=None):
    t._dynamo.reset()
    d=dict(steps=[],networks=[],executions=[],attempts=[],graphs={},policy=policy,budget=budget,name=name)
    log=d['steps'];graphs=d['graphs'];fn=FN[name]
    def compiler(tag):
        def wrap(gm,examples):
            log.append('compile '+tag);graphs[tag]=graph(gm)
            def run(*args):
                log.append('run '+tag)
                entry=dict(phase=tag,inputs=note(args,ids))
                d['executions'].append(entry)
                y=gm.forward(*args)
                entry['outputs']=note(y,ids)
                return y
            return make_boxed_func(run)
        return wrap
    def split(gm,inputs,**kw):
        log.append('partition');graphs['joint']=graph(gm)
        d['user_and_effects']=kw['num_fwd_outputs']
        with flow_recorder(d['networks']),conf.patch(activation_memory_budget=budget):
            f,b=(cut if policy=='cut'else plain)(gm,inputs,**kw)
        graphs['split_fw']=graph(f);graphs['split_bw']=graph(b)
        return f,b
    engine=aot_autograd(fw_compiler=compiler('fw'),bw_compiler=compiler('bw'),partition_fn=split,decompositions=decomp)
    def backend(gm,inputs):
        log.append('dynamo');graphs['dynamo']=graph(gm)
        graphs['children']={k:graph(v)for k,v in gm.named_modules()if k and isinstance(v,t.fx.GraphModule)}
        return engine(gm,inputs)
    f=fn if policy=='eager'else t.compile(fn,backend=backend,fullgraph=True,dynamic=False)
    for index,key in enumerate(keys):
        data=fixture(key) if isinstance(key,str)else build(*key)
        x,i,n=data
        if isinstance(key,str)and key in ('short','wrong'):
            assert name=='dual' and x.device.type=='cpu'
        else:check(x,i,n,len(n))
        x.requires_grad_()
        args=data
        if name=='bonus':args=(*args,t.zeros(len(n),requires_grad=True))
        if name=='report':
            output=x.new_full((len(n),x.size(1)),99.);args=(*data,output)
        ids={};r=dict(key=str(key),inputs=note(args,ids),ref=reference(x,i,n),begin=len(log))
        d['attempts'].append(r)
        try:
            r['stage']='forward';log.append('enter forward')
            y=f(*args);log.append('end forward')
            if isinstance(y,tuple):r['returned_rows']=y[1].tolist();y=y[0]
            r['loss']=y.item()
            if name=='report':r['after_copy']=output.tolist()
            r['stage']='backward';log.append('enter backward')
            y.backward();log.append('end backward')
            r['dx']=x.grad.tolist()
            if name=='bonus':r['dw']=args[-1].grad.tolist()
            r['stage']='done'
            r['matches']=r['dx']==r['ref']['dx'] and r['loss']==r['ref']['loss']
        except Exception as e:
            log.append('error');r['error']=error(e)
        r['end']=len(log)
    return d

def main(file):
    t.set_num_threads(1)
    out=dict(torch=t.__version__,sha=t.version.git_version,nx=nx.__version__)
    for name in FN:
        out[name]={}
        for policy in ('eager','default','cut'):
            keys=('tail','short','wrong','last') if name=='dual'else ('tail','last')
            r=out[name][policy]=probe(name,policy,keys)
            print(name,policy,[a['stage']for a in r['attempts']],r.get('user_and_effects'),
                [z['selected']for z in r['networks']],flush=True)
    dump(file,out)
if __name__=='__main__':main(sys.argv[1])
