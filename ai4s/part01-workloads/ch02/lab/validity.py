"""Perturb the identity, physical configuration, and consumer independently."""
import sys,json,math
from pathlib import Path
import torch

def prefix(tokens,context='M1',block=2):
    # Nested tuples express ancestry exactly. They are not a vLLM storage format.
    parent=None;keys=[]
    for j in range(0,len(tokens)-block+1,block):
        parent=(parent,tokens[j:j+block],context)
        keys.append(parent)
    return keys

def check_prefix():
    root=prefix('ABCDEF')
    rows={}
    for text,ctx in [('ABCDEFG','M1'),('ABXDEF','M1'),('ABCDEF','M2')]:
        p=prefix(text,ctx)
        rows[text+'/'+ctx]=[a==b for a,b in zip(root,p)]
    assert list(rows.values())==[[True]*3,[True,False,False],[False]*3]
    return rows

def moving():
    # Sorted by physical identity, not by the current row in memory.
    def pairs(ids,xx,rc):
        return sorted(tuple(sorted((ids[i],ids[j]))) for i in range(len(xx))for j in range(i)
                      if abs(xx[i]-xx[j])<=rc)
    order='ABC'
    r=1.;s=.4
    frames=[[0.,.9,2.1],[0.,.94,2.1],[0.,1.06,2.1],[0.,1.2,2.1]]
    initial=frames[0];candidates=pairs(order,initial,r+s)
    result=[]
    for x in frames:
        max_move=max(abs(a-b)for a,b in zip(initial,x))
        edges=pairs(order,x,r)
        safe=2*max_move<=s
        if safe:assert set(edges)<=set(candidates)
        result.append(dict(x=x,move=max_move,active=edges,certified=safe))
    assert pairs('CAB',[2.1,0.,.9],r)==pairs(order,initial,r)
    assert result[2]['certified'] and result[2]['active']==[]
    # Both points move towards one another. Exceeding a displacement budget can lose a pair.
    start=[0.,1.5];later=[.3,1.2]
    assert pairs('AB',start,r+s)==[] and pairs('AB',later,r)==[('A','B')]
    return dict(frames=result,candidates=candidates,counterexample=[start,later])

def sample(early):
    # A toy scalar program, two members batched. No weather weights or randomness needed.
    trace=[]
    def denoise(x,role,m):
        trace.append([step,stage,role,len(x)])
        return .5*x+m
    with torch.no_grad():
        x=torch.tensor([1.,2.],dtype=torch.double)
        for step in range(1,4):
            for stage in range(1,4):
                a=denoise(x,'first',step)
                if stage==3 and early:
                    x=a
                    continue
                mid=(a+x)/2
                b=denoise(mid,'second',stage)
                x=torch.where(torch.tensor(stage==3),a,b)
    return dict(final=x.tolist(),calls=len(trace),member_calls=sum(t[-1] for t in trace),trace=trace)

def main():
    torch.set_num_threads(1)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        full=sample(False)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as q:
        early=sample(True)
    for row,prof in [(full,p),(early,q)]:
        row['cpu_where']=sum(e.name=='aten::where'for e in prof.events())
        row['cpu_mul']=sum(e.name=='aten::mul'for e in prof.events())
    assert full['final']==early['final'] and [full['calls'],early['calls']]==[18,15]
    out=dict(prefix=check_prefix(),moving=moving(),full=full,early=early)
    dest=Path(sys.argv[1])
    with dest.open('x')as f:json.dump(out,f,indent=2)
    print(full['final'],[(a['calls'],a['member_calls'],a['cpu_mul'],a['cpu_where'])for a in (full,early)])
if __name__=='__main__':main()
