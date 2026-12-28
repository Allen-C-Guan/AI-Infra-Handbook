"""Per-edge scatter into a new list. No framework, no roll or scan."""
import json, math, sys
from pathlib import Path

def write(path,data):
    with Path(path).open('x')as f:json.dump(data,f,indent=1,allow_nan=False)
def read(path):return json.loads(Path(path).read_text())
def start(k=0,n=4):
    x=[0.]*n
    x[k]=4.
    return x
def advance(x,a):
    y=[0.]*len(x)
    for j,z in enumerate(x):
        y[j]+=(1-a)*z
        y[(j+1)%len(x)]+=a*z
    return y
def trajectory(x,weights):
    frames=[]
    for a in weights:
        x=advance(x,a)
        frames.append(x)
    return frames
def test(x,weights,sensor=2):
    # One independent column per original time index. Finite differences
    # are exact here for the tiny binary-rational fixtures (multiaffine).
    h=2.**-16
    def objective(a):return trajectory(x,a)[-1][sensor]
    d=[]
    for i in range(len(weights)):
        l=weights.copy();r=l.copy()
        l[i]-=h;r[i]+=h
        d.append((objective(r)-objective(l))/(2*h))
    return dict(x=x,steps=weights,sensor=sensor,frames=trajectory(x,weights),
                terminal=objective(weights),partial=d,shared=sum(d))
def transpose(x,weights,sensor=2):
    frames=[x]+trajectory(x,weights)
    g=[float(i==sensor)for i in range(len(x))]
    chain=[g]
    d=[]
    for prev,a in reversed(list(zip(frames,weights))):
        d.append(sum(v*(g[(i+1)%len(x)]-g[i])for i,v in enumerate(prev)))
        g=[(1-a)*u+a*g[(i+1)%len(x)] for i,u in enumerate(g)]
        chain.append(g)
    return dict(adjoint=chain[::-1],partial=d[::-1])
def suite():
    weights=[.25,.25]
    cases={'base':test(start(),weights),'split':test(start(),[.125,.5]),
           'next':test(start(1),weights),'long':test(start(),weights*2)}
    for q in cases.values():
        v=transpose(q['x'],q['steps'])
        assert v['partial']==q['partial']
        q['adjoint']=v['adjoint']
    return cases
if __name__=='__main__':write(sys.argv[1],suite())
