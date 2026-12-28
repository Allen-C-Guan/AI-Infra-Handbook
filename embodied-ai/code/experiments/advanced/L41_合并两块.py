"""Numerically stable exact block identity. Scalar value per key for a hand calculation."""
from pathlib import Path
from math import exp,log,isclose
import json,sys,itertools
P=Path(__file__).resolve().parents[2]/'results/advanced/L41-merge.json'
def state(data):
    if not data:return None
    m=max(s for s,v in data)
    return m,sum(exp(s-m) for s,v in data),sum(exp(s-m)*v for s,v in data)
def merge(a,b):
    if a is None:return b
    if b is None:return a
    m=max(a[0],b[0])
    return (m,*(exp(a[0]-m)*a[i]+exp(b[0]-m)*b[i] for i in (1,2)))
def value(a):return a[2]/a[1] if a else 0.
def run():
    lines=[(0.,2.),(log(2.),5.),(log(4.),9.),(0.,1.)]
    a,b=state(lines[:2]),state(lines[2:])
    exact=value(state(lines))
    counts=0
    for bits in itertools.product([0,1],repeat=4):
        data=[t for t,ok in zip(lines,bits) if ok]
        goal=value(state(data))
        for i in range(5):
            for j in range(i,5):
                x,y,z=[state([t for t,ok in zip(lines[l:r],bits[l:r]) if ok]) for l,r in [(0,i),(i,j),(j,4)]]
                for st in (merge(merge(x,y),z),merge(x,merge(y,z))):
                    assert isclose(value(st),goal,abs_tol=1.e-13)
                    counts+=1
    upper=[value(state(lines[:i+1])) for i in range(2)]
    lower=[value(state(lines[:i+3])) for i in range(2)]
    assert upper!=lower and exact==6.125
    return dict(left=a,right=b,merged=merge(a,b),answer=exact,wrong=(value(a)+value(b))/2,upper=upper,lower=lower,checks=counts)
if __name__=='__main__':
    d=json.loads(json.dumps(run()))
    if '--records' in sys.argv:assert d==json.loads(P.read_text())
    else:P.write_text(json.dumps(d,indent=2)+'\n')
    print(d)
