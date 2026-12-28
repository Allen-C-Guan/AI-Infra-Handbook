"""Frozen workload, independent scalar executor, and output contract. Times in the manifest are logical."""
from control import *
from pathlib import Path
import numpy as np
from dataclasses import replace
N=16
def start(offset=0):return tuple((((i*7+offset)%17)-8)/8 for i in range(N))
def weather(name,members,n,seed,at=0,due=30,v='w1'):
    return Request(name,'weather',v,start(ord(name)),tuple(range(members)),n,seed,deadline=due,arrival=at)
def mesh_req(name,seed,at=0):
    return Request(name,'mesh','m1',start(),(0,),3,seed,deadline=28,arrival=at,span=.25)
def force_req(seed):
    return Request('F','force','e1',(0.,1.5,-.5,.25),(0,),2,seed,('energy','force'),derivative='input',arrival=2,span=.125,deadline=11)
def streams(seed):
    return dict(known=(Request('A','two-field','r1',(8.,0.),(0,1),4,391),
                       Request('B','two-field','r1',(3.,0.),(0,),1,391,deadline=2,arrival=1)),
       mixed=(weather('A',2,7,seed),weather('B',1,1,seed,1,2),mesh_req('C',seed,1),
              mesh_req('D',seed,1),force_req(seed),weather('E',1,3,seed,3,14,'w2'),
              Request('G','adaptive','a1',(1.,),(0,),2,seed,arrival=3,deadline=18)),
       ones=tuple(weather(k,1,1,seed)for k in 'ABCDEF'),
       steady=(weather('A',2,6,seed),weather('B',2,6,seed)))
def draw(r,k,i):
    def one(j):
        s=np.random.SeedSequence([r.seed,ord(k.rid),k.member,i,j,0])
        return int(np.random.Generator(np.random.PCG64(s)).integers(-4,5))
    return (one(0),one(1))
def labels(r,i):
    # Different coordinate versions from frame 2, different connectivity at frame 3.
    return (0 if i==1 else (1 if r.rid=='C' else 2),int(i>=3))
def arrays(g,h):
    return tuple((4+g*(1+j%2))/8 for j in range(N)),tuple((j+1+h)%N for j in range(N))
def catalog(work):
    return [dict(contract=asdict(r),unit={'force':'energy and negative derivative','adaptive':'state at half ticks'}.get(r.model,'field'),
          observations=[i*(.5 if r.model=='adaptive'else r.span)for i in range(1,r.frames+1)],
          identities=[dict(key=k.name,origin=r.origin(k),draws=[draw(r,k,j+1)for j in range(r.frames)])for k in r.keys()],
          schedule=[labels(r,i+1)for i in range(r.frames)]if r.model=='mesh'else [])for r in work]
def truth(r,x,noise,i,dt):
    a,b=noise
    if r.model=='two-field':
        v=(x[1]+a+b)/2;y=(x[0]+v,v);publish=y[:1]
    elif r.model=='weather':
        f=1/8 if r.version=='w1'else 1/16
        def at(j):
            l=x[j-1];u=x[j];d=x[(j+1)%N]
            return u+f*(max(0,l-u+a/32)-max(0,u-d+b/32))
        y=tuple(at(j)for j in range(N));publish=y
    elif r.model=='mesh':
        g,h=labels(r,i);z=[]
        for j,u in enumerate(x):
            v=x[(j+h+1)%N];w=(4+g*(1+j%2))/8
            z.append(u+.25*w*(max(0,v-u)-.5*max(0,u-v)))
        y=tuple(z);publish=y
    elif r.model=='force':
        e=0;f=[]
        for j in range(0,4,2):
            d=x[j+1]-x[j];q=max(d-1,0);e+=.5*d*d+q*q/16
            f.extend([d+q/8,-d-q/8])
        y=tuple(u+dt*v for u,v in zip(x,f));publish=(e,*f)
    elif r.model=='adaptive':
        slope=-x[0]+a/32
        high=x[0]+dt*slope*(1-dt/2)
        if abs(slope)*dt**2/2>.2:return x,(),0.,dt/2
        y=(high,);publish=y
    else:raise ValueError('unknown')
    return y,publish,dt,dt
def oracle(work):
    out={};tries=[]
    for r in work:
        for k in r.keys():
            x=r.initial;h=r.origin(k);dt=r.span;clock=0.
            for i in range(1,r.frames+1):
                noise=draw(r,k,i)
                for _ in range(6):
                    y,p,advance,nxt=truth(r,x,noise,i,dt)
                    tries.append([k.name,i,dt,advance]);dt=nxt
                    if advance:break
                else:raise RuntimeError('no progress')
                x=y;clock+=advance
                h=digest([h,i,*noise,*x])
                out[f'{k.name}/{i}']=dict(draw=list(noise),values=list(x),output=list(p),clock=clock,history=h)
    return dict(records=out,attempts=tries)
def verify(work,records,ref):
    if records.keys()!=ref.keys():raise AssertionError('wrong frames')
    worst=0
    for r in work:
        for k in r.keys():
            h=r.origin(k)
            for j in range(1,r.frames+1):
                pos=f'{k.name}/{j}';row=records[pos];ex=ref[pos]
                for field in ['draw','clock']:assert row[field]==ex[field]
                for field in ['values','output']:
                    for a,b in zip(row[field],ex[field],strict=True):
                        assert math.isfinite(a)and abs(a-b)<=2e-5,(pos,a,b)
                        worst=max(worst,abs(a-b))
                h=digest([h,j,*row['draw'],*row['values']])
                assert row['history']==h
    return worst
def nine(out,order):
    original=json.loads(Path(__file__).with_name('known.json').read_text())
    assert order==original['order'] and len(out)==9
    for k,r in original['frames'].items():
        a=out[k]
        assert (a['draw'],a['history'],a['values'])==(r['draw'],r['history'],[r['x'],r['v']])
    return True
