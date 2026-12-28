"""Same shape, one different coordinate, state retains part of every error. Fixed FP32 inference."""
from time import perf_counter_ns as clock
import random,torch as t,hashlib
import torch.nn.functional as func

def digest(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def coordinates(groups,dev):
    x=t.tensor([0.,2.,5.]).repeat(groups)
    src=t.arange(len(x)).reshape(-1,3).roll(1,dims=1).flatten()
    y=x.clone();y[1]=1.
    return (x.to(dev),y.to(dev)),src.to(dev)

def encode(p,src,scale):
    # The previous vertex in the same triangle is the only incoming neighbour.
    distance=p-p.index_select(0,src)
    return distance[:,None]*scale

def contract(c,dev):
    identity=t.eye(c,device=dev)
    return t.cat([.5*identity,identity],dim=1),(.5*identity,identity)
def project(x,g,weight,mode):
    w,(u,v)=weight
    if mode=='cat':return func.linear(t.cat((x,g),1),w)
    if mode=='split':return func.linear(x,u)+func.linear(g,v)
    if mode=='fixed':return .5*x+g
    raise ValueError('projection')

def calc(x0,coords,src,scale,weights,seq,cache,mode,inspect=False):
    x=x0;entries={};count=0;events=[]
    for i,ver in enumerate(seq):
        key=ver if cache in ('version','single')else None if cache=='shape'else i
        if key not in entries:
            if cache=='direct' or cache=='single':entries.clear()
            entries[key]=encode(coords[ver],src,scale)
            count+=1
        g=entries[key]
        x=project(x,g,weights,mode)
        if inspect:events.append((i+1,ver,count,g,x))
    return x,count,events

def run(seed,dev):
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    seq=[0]*4+[1]*5+[0]*3
    cases={'fixed':seq,'stable':[0]*12,'alternate':[0,1]*6}
    records=[]
    for groups in [1,4096]:
        (a,b),src=coordinates(groups,dev);c=16
        scale=t.tensor([1.,-.5,.25,-.125]*4,device=dev)
        w=contract(c,dev);x0=t.zeros((3*groups,c),device=dev)
        def path(s,k,mode='fixed',trace=False):
            return calc(x0,(a,b),src,scale,w,s,k,mode,trace)
        direct=path(seq,'direct',trace=True)
        snapshots={}
        for name in ['direct','single','version','shape']:
            x,count,events=path(seq,name,trace=True)
            details=[]
            for (_,_,_,truth0,truth),(i,v,n,geo,state)in zip(direct[2],events):
                g=geo.cpu();z=state.cpu()
                details.append(dict(step=i,version=v,builds=n,instant=(g-truth0.cpu()).abs().max().item(),
                    error=(z-truth.cpu()).abs().max().item(),field=z[:3,0].tolist(),sha=digest(z)))
            snapshots[name]=details
        assert snapshots['shape'][-1]['error']>0
        ref={k:path(order,'direct')[0]for k,order in cases.items()}
        profiles={}
        for k,order in cases.items():
            styles=['direct-fixed','single-fixed','version-fixed']
            if k=='fixed':styles+=['direct-cat','version-cat','direct-split','version-split']
            def once(name):
                cache,mode=name.split('-')
                sync()
                if dev!='cpu':
                    base=t.npu.memory_allocated()
                    t.npu.reset_peak_memory_stats()
                a0=clock()
                z,builds,_=path(order,cache,mode)
                sent=clock()
                sync();end=clock()
                peak=None if dev=='cpu'else t.npu.max_memory_allocated()-base
                assert t.equal(z,ref[k])
                return [(sent-a0)/1000,(end-a0)/1000,builds,peak]
            cold={s:once(s)for s in styles}
            rng=random.Random(seed+groups)
            rounds=[]
            for i in range(-3,15):
                rng.shuffle(styles)
                obs={s:once(s)for s in styles}
                if i>=0:rounds.append(obs)
            profiles[k]=dict(seq=order,output=digest(ref[k].cpu()),first=cold,rounds=rounds)
        records.append(dict(groups=groups,channels=c,history=snapshots,profiles=profiles))
    return records
