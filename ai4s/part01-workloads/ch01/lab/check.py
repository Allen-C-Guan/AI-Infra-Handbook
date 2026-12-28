"""An auditable lab for chapter 1. No device timing and no pretrained weights."""
from pathlib import Path
import argparse,collections,json,platform
import torch
import numpy as np
import scipy
from torch.profiler import profile, ProfilerActivity
from scenes import make, windows, radius, sensors, messages, run, export, load, TARGET, SIDE, C, N

def put(path,d):
    path.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')

AXES={
    'window/pack':'[row,channel] -> [window,local,channel]',
    'window/reduce':'[window,local,channel] -> [window,channel]',
    'mesh/gather':'[node,channel] x 2 -> [edge,channel] x 2',
    'mesh/message':'[edge,channel] x 2 -> [edge,channel]',
    'mesh/reduce':'[edge,channel] -> [node,channel]',
    'moving/neighbours':'[body,xy] -> [endpoint,directed_edge]',
    'pair/views':'[site,channel] -> [query,1,channel] and [query,key,channel]',
    'pair/difference':'[query,1,channel] - [query,key,channel] -> [query,key,channel]',
    'pair/reduce':'[query,key,channel] -> [query,key]',
}
AXES.update({k.replace('mesh','moving'):v for k,v in list(AXES.items()) if k.startswith('mesh')})

def profile_case(r,ref):
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True,profile_memory=True) as p:
        out=run(r)
    torch.testing.assert_close(out,ref,rtol=0,atol=0)
    events=sorted(p.events(),key=lambda e:e.time_range.start)
    loc={id(e):k for k,e in enumerate(events,1)}
    trace=[]
    for k,e in enumerate(events,1):
        owner=e
        while owner is not None and owner.name not in AXES:owner=owner.cpu_parent
        if owner is None:continue
        trace.append(dict(seq=k,parent=loc.get(id(e.cpu_parent)),scope=owner.name,
                      name=e.name,shape=e.input_shapes,start_us=e.time_range.start,
                      end_us=e.time_range.end,self_bytes=e.self_cpu_memory_usage,
                      net_bytes=e.cpu_memory_usage))
    scopes={t['scope'] for t in trace}
    assert scopes=={k for k in AXES if k.startswith(r.name+'/')}
    return dict(shape=list(out.shape),axis={k:v for k,v in AXES.items() if k in scopes},trace=trace)

def neighbours(edge,i=TARGET):
    return sorted(edge[0,edge[1]==i].tolist())

def remap(r):
    # p[new] = old, inv[old] = new.
    p=torch.randperm(N,generator=torch.Generator().manual_seed(231))
    inv=torch.argsort(p)
    moved=r.x[:,p]
    y0=run(r)
    if r.name=='window':
        correct=windows(moved[:,inv])
        wrong=windows(moved)
    elif r.name=='pair':
        correct=sensors(moved,inv[r.relation])[:,inv]
        wrong=sensors(moved,r.relation)[:,inv]
    else:
        edges=r.relation if r.name=='mesh' else radius(r.relation)
        fresh=inv[edges] if r.name=='mesh' else radius(r.relation[p])
        correct=messages(moved,fresh,r.name)[inv]
        wrong=messages(moved,edges,r.name)[inv]
    assert torch.equal(y0,correct) and not torch.equal(y0,wrong)
    return dict(max_abs_fixed=(correct-y0).abs().max().item(),
                max_abs_wrong=(wrong-y0).abs().max().item())

def handcheck(r,y):
    # Reference calculations for a named output, independent of the gather/scatter expressions.
    i=TARGET
    if r.name=='window':
        group=8*((i//SIDE)//8)+(i%SIDE)//8
        raw=sum(float(r.x[0,SIDE*a+b,0]) for a in range(8) for b in range(56,64))/64
        value=y[group,0].item()
    elif r.name=='pair':
        k=186
        raw=sum((float(r.x[0,i,j])-float(r.x[0,k,j]))**2 for j in range(C))/C
        value=y[0,k].item()
    else:
        if r.name=='mesh':
            ids=[120,121,184,186,249,250]
        else:
            z=r.relation.numpy()
            ids=[j for j,row in enumerate(z) if j!=i and np.linalg.norm(row-z[i])<=1.1]
        raw=sum(float(r.x[0,j,0])-float(r.x[0,i,0]) for j in ids)
        value=y[i,0].item()
    assert value==raw
    return value

def stale(r):
    # Two frames, same N and E. Reuse a stale search result as a falsifiable counterexample.
    other=r.relation.clone()
    other[TARGET,0]-=.5
    a,b=radius(r.relation),radius(other)
    assert a.shape==b.shape==(2,16126)
    ya,yb=[messages(r.x,q,'moving') for q in (a,b)]
    assert not torch.equal(ya,yb)
    return dict(E=b.size(1),before=neighbours(a),after=neighbours(b),
                row185=[t[TARGET,0].item()for t in (ya,yb)],changed=torch.where((ya!=yb).any(1))[0].tolist())

def pair_storage(r):
    x=r.x.half()
    q=r.relation.numel()
    view=x[:,None].expand(-1,q,-1,-1)
    block=x[:,r.relation,None,:]-view
    def describe(t):
        return dict(shape=list(t.shape),stride=list(t.stride()),logical=t.numel()*t.element_size(),
                    backing=t.untyped_storage().nbytes(),
                    same_as_x=t.untyped_storage().data_ptr()==x.untyped_storage().data_ptr())
    assert describe(view)['same_as_x'] and not describe(block)['same_as_x']
    return dict(x=describe(x),view=describe(view),block=describe(block),hypothetical_full=N*N*C*2)

def example():
    # Discrete errors are distinguishable without any rounding.
    x=torch.tensor([2,5,11,23],dtype=torch.int64).view(1,4,1)
    edges=torch.tensor([[0,1,2,0],[1,2,1,3]])
    p=torch.tensor([2,0,3,1]);inv=p.argsort()
    g=lambda x,e:messages(x,e,'mesh')[:,0]
    raw=g(x,edges);wrong=g(x[:,p],edges)[inv];right=g(x[:,p],inv[edges])[inv]
    assert torch.equal(raw,right) and not torch.equal(raw,wrong)
    # Use separate operations, so no library reduction policy is assumed.
    a,b,c=[torch.tensor(v,dtype=torch.float32) for v in (2**26,-2**26,1)]
    fp=[float((a+b)+c),float(a+(b+c))]
    assert fp==[1.,0.]
    return dict(x=x.flatten().tolist(),edges=edges.tolist(),p=p.tolist(),inv=inv.tolist(),
                mapped=inv[edges].tolist(),correct=raw.tolist(),stale=wrong.tolist(),fp32=fp)

def buoy():
    # Same distances, different available samples. Inverse-distance interpolation at zero.
    distance=np.array([1.,2.,4.])
    temperature=np.array([10.,16.,28.])
    w=1/distance
    def eval(mask):return np.dot(temperature[mask],w[mask])/w[mask].sum()
    first=[True,True,True];next_=[True,False,True]
    stale=(w[next_]@temperature[next_])/w.sum()
    assert abs(eval(next_)-13.6)<1e-12 and abs(stale-eval(next_))>.1
    return dict(first=eval(first),next=eval(next_),stale=stale)

def main(out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    original=make()
    export(original,out)
    cases=list(load(out))
    for x,y in zip(original,cases):
        assert torch.equal(x.x,y.x) and torch.equal(x.relation,y.relation)
    data={};timeline={}
    for r in cases:
        assert r.x.shape==(1,N,C)
        ref=run(r)
        details=dict(shape=list(r.x.shape),dtype=str(r.x.dtype),output=list(ref.shape),
                     relation=list(r.relation.shape),one=handcheck(r,ref),remap=remap(r))
        if r.name=='mesh':details.update(dest185=neighbours(r.relation),E=r.relation.shape[1])
        if r.name=='moving':details.update(stale(r))
        if r.name=='pair':details.update(fp16=pair_storage(r))
        data[r.name]=details
        timeline[r.name]=profile_case(r,ref)
    checks={'window':'aten::mean','mesh':'aten::index_add_','moving':'aten::index_select','pair':'aten::sub'}
    for k,v in checks.items():assert v in [t['name'] for t in timeline[k]['trace']]
    put(out/'results.json',dict(cases=data,mini=example(),buoy=buoy()))
    put(out/'timeline.json',timeline)
    put(out/'versions.json',dict(torch=torch.__version__,revision=torch.version.git_version,
        numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),
        arch=platform.machine(),device='CPU',threads=torch.get_num_threads()))
    print('PASS 4 workloads, identity, counterexamples, traces and exact reference values')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    main(cli.parse_args().out)
