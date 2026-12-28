"""Finite two-decision MDP. Exact values, score gradients, baselines and sampling."""
from itertools import product
from math import exp, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, pstdev
import json
import sys

OUT=Path(__file__).resolve().parents[2]/"results/series/L07.json"
THETA=[0.,log(3),-log(3)]
GAMMA=.9

def sigmoid(x):
    return 1/(1+exp(-x))


def bernoulli(x,p):
    return p if x else 1-p


def trajectory_prob(a,z,c,y,p):
    # a=1 deliberate approach; z=1 aligned; c=1 close now; y=1 success.
    return (bernoulli(a,p[0])*bernoulli(z,.8 if a else .4)
            *bernoulli(c,p[1] if z else p[2])
            *bernoulli(y, (.9 if c else .5) if z else (.1 if c else .7)))


def dynamic(p,gamma):
    aligned=.9*p[1]+.5*(1-p[1])
    offset=.1*p[2]+.7*(1-p[2])
    q1=gamma*(.8*aligned+.2*offset)
    q0=gamma*(.4*aligned+.6*offset)
    return dict(V1=[aligned,offset],Q0=[q1,q0],J=p[0]*q1+(1-p[0])*q0)


def enumerate_all(theta=THETA,gamma=GAMMA):
    p=list(map(sigmoid,theta))
    v=dynamic(p,gamma)
    states=[]
    for a,z,c,y in product((0,1),repeat=4):
        prob=trajectory_prob(a,z,c,y,p)
        score=[a-p[0],(c-p[1])*z,(c-p[2])*(1-z)]
        plain=[gamma*y*x for x in score]
        base=[v["J"],gamma*v["V1"][0],gamma*v["V1"][1]]
        centered=[(gamma*y-b)*x for b,x in zip(base,score)]
        # Deliberately invalid: subtract the actual return as an action-dependent "baseline".
        invalid=[(gamma*y-gamma*y)*x for x in score]
        states.append(dict(bits=[a,z,c,y],prob=prob,reward=y,plain=plain,
                           centered=centered,invalid=invalid))
    assert abs(sum(r['prob'] for r in states)-1)<1e-12
    assert abs(sum(r['prob']*r['reward']*gamma for r in states)-v["J"])<1e-12
    return v, states


def analytical(rows,estimator):
    g=[sum(r['prob']*r[estimator][j] for r in rows) for j in range(3)]
    var=[sum(r['prob']*(r[estimator][j]-g[j])**2 for r in rows) for j in range(3)]
    return dict(gradient=g,variance=var)


def replicate(rows,n,seed):
    draws=Random(seed).choices(rows,weights=[r["prob"] for r in rows],k=n)
    return mean(r['centered'][0] for r in draws)


def autograd():
    import torch
    t=torch.tensor(THETA,dtype=torch.float64,requires_grad=True)
    p=t.sigmoid()
    total=sum(GAMMA*y*trajectory_prob(a,z,c,y,p)
              for a,z,c,y in product((0,1),repeat=4))
    total.backward()
    return dict(version=str(torch.__version__),value=total.item(),gradient=t.grad.tolist())


def main():
    val,rows=enumerate_all()
    estimators={name:analytical(rows,name) for name in ('plain','centered','invalid')}
    expected=[.0225,.0405,-.0405]
    for name in ('plain','centered'):
        assert all(abs(a-b)<1e-10 for a,b in zip(estimators[name]['gradient'],expected))
    assert estimators['invalid']['gradient']==[0,0,0]
    samples={}
    for n in (32,512,8192):
        reps=[replicate(rows,n,1901+i) for i in range(64)]
        samples[str(n)]=dict(mean=mean(reps),std=pstdev(reps),
                             predicted=sqrt(estimators['centered']['variance'][0]/n),
                             negative=sum(x<0 for x in reps))
    auto=json.loads(OUT.read_text())['autograd'] if '--records' in sys.argv else autograd()
    assert abs(auto['value']-val['J'])<1e-12
    assert all(abs(a-b)<1e-10 for a,b in zip(auto['gradient'],expected))
    result=dict(discount=GAMMA,p=list(map(sigmoid,THETA)),bellman=val,paths=rows,
        estimators=estimators,replicates=samples,autograd=auto,
        event_log=[dict(episode=ep,step=t,version=4,action=name,ended=t==6,reward=int(t==6 and ep==0))
                   for ep in range(2) for t,name in enumerate(['close','lift','move','align','lower','open','retreat'])])
    OUT.parent.mkdir(exist_ok=True,parents=True)
    if '--records' in sys.argv:
        assert json.loads(OUT.read_text())==result
    else:
        OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(val,auto,estimators,samples)


if __name__=="__main__":
    main()
