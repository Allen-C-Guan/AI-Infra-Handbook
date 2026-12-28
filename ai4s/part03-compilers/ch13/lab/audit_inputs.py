"""Independent rejection tests, including distributions not used for capture."""
import sys,itertools
import torch as t
from sample import CASES,batch,inspect,oracle,validate_shape,write
from routes import Layout,pack,validity,bucket,select,finish
def check(x,i,p,n):
    accepted=[]
    for algo in (False,True):
        try:v=Layout(x,i,p,n,13,vector=algo)
        except ValueError:accepted.append(False)
        else:accepted.append(True)
    ok=bool(validity(i,p)[0])
    ok2,z=bucket(*pack(x,i,p,n,4))
    ok3,u=select(x,i,p)
    assert accepted==[ok,ok] and ok==bool(ok2)==bool(ok3)
    if not ok:assert not z.count_nonzero() and not u.count_nonzero()
    else:
        y=v.apply(x,13)
        assert torch_equal(y,z,u)
    return ok
def torch_equal(*values):return all(t.equal(v,values[0])for v in values)
def main(out):
    t.set_num_threads(1)
    cases={}
    for k in CASES:
        x,i,p=batch(k)
        cases[k]=check(x,i,p,4)
    x,i,p=batch()
    for key,idx,ptr in [('wide',[0,2,2**32+2],[0,1,1,3,3]),
                ('min',[-2**63,2,2],[0,1,1,3,3]),('lastmax',[0,2,2],[0,2**63-1,1,3,3])]:
        cases[key]=check(x,t.tensor(idx),t.tensor(ptr),4)
    # Vary each of three destinations independently, hold all five offsets fixed.
    got=[]
    for ids in itertools.product(range(-1,5),repeat=3):
        if check(x,t.tensor(ids),p,4):got.append(list(ids))
    assert got==[[0,2,2]]
    # Enumerate valid contiguous segments. At most 4 messages, including no messages.
    valid=0;wrong=0;total=0
    for n in range(1,6):
        for e in range(5):
            for ids in itertools.combinations_with_replacement(range(n),e):
                ptr=[0]
                for r in range(n):ptr.append(ptr[-1]+ids.count(r))
                p0=t.tensor(ptr)
                i0=t.tensor(ids,dtype=t.long)
                m=t.arange(e*2,dtype=t.float).view(-1,2)
                assert check(m,i0,p0,n)
                valid+=1
                if (max(ids)+1 if e else 0)!=n:wrong+=1
                for pos in range(1,n):
                    bad=p0.clone();bad[pos]+=1
                    assert not check(m,i0,bad,n)
                    total+=1
    # A fabricated valid shape cannot override the externally supplied row count.
    try:Layout(x,i,p,5,1)
    except ValueError as e:domain=str(e)
    else:raise AssertionError
    try:pack(x,i,p,4,2)
    except ValueError as e:capacity=str(e)
    else:raise AssertionError
    args=pack(x,i,p,4,4)
    mismatch=bool(bucket(*args[:3],t.tensor(2))[0])
    assert not mismatch
    write(out,dict(cases=cases,domain=domain,capacity=capacity,valid=valid,missing=wrong,
         disrupted=total,accepted=got,combinations=6**3,mismatch=mismatch))
if __name__=='__main__':main(sys.argv[1])
