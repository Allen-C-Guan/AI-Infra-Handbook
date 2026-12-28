"""Five final reviews. CPU PyTorch for case 1 only."""
from pathlib import Path
import json,sys,itertools
if not __debug__:raise RuntimeError('keep assertions')
def force():
    import torch
    torch.set_num_threads(1)
    def compute(theta,training):
        with torch.enable_grad():
            x=torch.tensor([1.,4.],dtype=torch.double,requires_grad=True)
            w=torch.tensor(theta,dtype=torch.double,requires_grad=training)
            energy=.5*w*(x[1]-x[0]).square()
            f=-torch.autograd.grad(energy,x,create_graph=training)[0]
            objective=(f[0]-5).square()*.5
            return [float(energy.detach()),f.detach().tolist(),float(objective.detach()),
                    float(torch.autograd.grad(objective,w)[0])if training else None]
    raw=compute(2.,True);plain=compute(2.,False)
    dx=1/1024;grad=(compute(2+dx,False)[2]-compute(2-dx,False)[2])/(2*dx)
    assert raw==[9.,[6.,-6.],.5,3.] and plain[:3]==raw[:3]and grad==raw[3]
    broken=None
    try:
        with torch.inference_mode():
            x=torch.tensor([1.,4.],requires_grad=True)
            torch.autograd.grad((x[1]-x[0]).square(),x)
    except RuntimeError as e:broken=type(e).__name__
    assert broken=='RuntimeError'
    return dict(local=plain,training=raw,fd=grad,failure=broken)
def scaling():
    def cost(data=46,left=20,right=30,comm=12,tail=4):
        return max(data,max(left,right)+comm)+tail
    costs=[cost(),cost(comm=6),cost(right=20),cost(data=20),cost(data=20,comm=6),cost(data=20,right=20),cost(data=20,right=20,comm=6)]
    assert costs==[50,50,50,46,40,36,30]
    return dict(steady_ms=costs,deadline=36,exposed_after_input=cost(data=20)-cost(data=20,right=20))
def actual():
    # Case 3. Medians from the 512-sample skewed workload, in microseconds.
    names = ('index', 'page', 'library', 'route', 'split')
    forward = dict(zip(names, [257.541, 98.261, 113.890, 143.990, 150.270]))
    training = dict(zip(names, [598.923, 463.383, 354.251, 592.353, 540.612]))
    best = [min(row, key=row.get) for row in (forward, training)]
    assert best == ['page', 'library']
    # Case 4. Two successive frames of A1 share a slot, but have different identities.
    frames = {('A1', 1): 7.5, ('A1', 2): 3.75}
    assert frames['A1', 1] != frames['A1', 2]
    times = {'fixed': (9717.793, 9286.762), 'budget': (23960.827, 1316.466),
             'accelerated': (22674.782, 1159.975)}
    joint = {k: [a <= 11000, b <= 2000] for k, (a, b) in times.items()}
    assert not any(all(pair) for pair in joint.values())
    return dict(best=best, old=frames['A1', 1], new=frames['A1', 2], joint=joint)

def portfolio():
    # Hypothetical avoidable hours. Two interventions partly target the same waiting periods.
    def choose(fft=28,required=True):
        values=dict(D=8,G=40,T=fft,S=33,P=21)
        def benefit(u,v):return values[u]+values[v]-(20 if {u,v}=={'G','S'}else 0)
        rows={a+b:benefit(a,b)for a,b in itertools.combinations(values,2)if not required or 'D'in [a,b]}
        return dict(scores=rows,best=max(rows,key=rows.get))
    cases=[choose(),choose(52),choose(required=False)]
    assert [v['best']for v in cases]==['DG','DT','GT']
    return cases
def answers():return dict(force=force(),scaling=scaling(),real=actual(),budget=portfolio())
if __name__=='__main__':
    out=answers()
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x')as f:json.dump(out,f,indent=1,ensure_ascii=False)
    print(json.dumps(out, indent=2))
