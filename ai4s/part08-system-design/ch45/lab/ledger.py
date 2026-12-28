"""Constructed examples for changing the denominator, losing pairs and incomplete service traces."""
import math,statistics as st,json
def gain(a,b):return 1-b/a
def check(ledger):
    ids=[r[0]for r in ledger]
    if len(set(ids))!=len(ids):raise ValueError('duplicate')
    counts={k:sum(row[1]==k for row in ledger)for k in ('ok','late','cancel','wrong','failed')}
    if sum(counts.values())!=len(ids):raise ValueError('unknown')
    observed=[r[2]for r in ledger if r[1] in ('ok','late')]
    return dict(counts=counts,completed=sorted(observed),on_time=counts['ok']/len(ledger),
           completed_p99=sorted(observed)[math.ceil(.99*len(observed))-1],
           original_p99=None if len(observed)!=len(ledger) else sorted(observed)[math.ceil(.99*len(observed))-1])
def example():
    timings=dict(loop=280,batch=21,cache=20)
    pairs=[[11,10],[110,100],[1100,1000]]
    t0,t1=zip(*pairs)
    mixed=list(reversed(t1))
    a,b,c=[8,2,1],[14,60,120],[7,66,132]
    aggregate=[sum(n*t for n,t in zip(a,times))for times in [b,c]]
    logs=[[1,'ok',3],[2,'ok',6],[3,'late',12],[4,'cancel',None],[5,'wrong',7],[6,'failed',None]]
    return dict(ledger=timings,speed=280/20,reduce=gain(21,20),pairs=pairs,
          mean_correct=st.mean(x/y for x,y in pairs),broken=st.mean(x/y for x,y in zip(t0,mixed)),
          matrix=list(zip(a,b,c)),weighted=aggregate,ratio=gain(*aggregate),service=logs,report=check(logs))
if __name__=='__main__':print(json.dumps(example(),indent=1))
