"""Non-preemptive units, yield overhead, quotas and a numerical restart counterexample."""
from pathlib import Path
from collections import deque
import sys,json,math
OUT=Path(__file__).resolve().parents[2]/'results/advanced/L29.json'

def example(n_pre=1,n_steps=1,cost=1,gap=24,number=9,allow=None):
    # Independent long job: three visual groups forming a 48 ms prefill, four AR tokens, 12 solver steps, decode.
    # n_pre is the number of *independently resumable* prefill slices. Divide the exact same 48 ms of work.
    assert 48%n_pre==0 and 12%n_steps==0
    units=[('P',48//n_pre)]*n_pre+[('A',4)]*4+[('G',8*n_steps)]*(12//n_steps)+[('V',16)]
    pending=deque(units)
    short=deque([2+gap*j for j in range(number)])
    now=0
    runs=0
    rows=[]
    delivered=[]
    long_done=0
    while short or pending:
        if not pending:now=max(now,short[0])
        if short and short[0]<=now and (allow is None or runs<allow or not pending):
            ready=short.popleft()
            rows.append(['U',now,now+8])
            now+=8
            runs+=1
            delivered.append(now-ready)
        else:
            tag,t=pending.popleft()
            duration=t+cost
            rows.append([tag,now,now+duration])
            now+=duration
            if not pending:long_done=now
            runs=0
    assert long_done and now>=176+len(units)*cost+8*number
    return dict(timeline=rows,resp=delivered,ontime=sum(r<=25 for r in delivered),
                worst=max(delivered),last=now,video=long_done,overhead=len(units)*cost)

def ab2(drop):
    # y'= -y. First step by Euler; remaining steps by two-step Adams-Bashforth.
    x=1.
    prev=None
    result=[x]
    for j in range(8):
        if drop and j==3:prev=None
        v=-x
        x+=.125*(v if prev is None else 1.5*v-.5*prev)
        prev=v
        result.append(x)
    return result

if __name__=='__main__':
    r={f'p{n}g{s}':example(n,s) for n,s in [(1,12),(4,12),(4,3),(4,1),(12,1)]}
    r['dense']=example(4,1,gap=8,number=64)
    r['quota']=example(4,1,gap=8,number=64,allow=3)
    paths=[ab2(False),ab2(True)]
    assert paths[0][:4]==paths[1][:4] and paths[0][4]!=paths[1][4]
    for k,v in r.items():print(k,{t:s for t,s in v.items() if t not in ['timeline','resp']},v['resp'][:9])
    print(paths)
    out=dict(schedule=r,ab2=paths)
    if '--records' in sys.argv:assert json.loads(OUT.read_text())==out
    else:OUT.write_text(json.dumps(out,indent=1)+'\n')
