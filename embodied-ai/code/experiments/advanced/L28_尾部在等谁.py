"""Two different studies: stationary M/G/1 checks and finite batching with empirical service anchors."""
from pathlib import Path
from statistics import mean,median
import sys,math,heapq,json,random
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/advanced'
OUT=S/'L28.json'
def queue_test(heavy):
    # Poisson arrival rate .075/ms. Equal-mean service: constant 10 or uniform {2,18}.
    sums=[]
    for run in range(8):
        arrivals=random.Random(2701+run)
        sizes=random.Random(880+run)
        wait=0.
        total=0.
        for j in range(60000):
            if j>=10000:total+=wait
            s=(2 if sizes.random()<.5 else 18) if heavy else 10
            wait=max(0.,wait+s-arrivals.expovariate(.075))
        sums.append(round(total/50000,5))
    target=.075*(164 if heavy else 100)/(2*(1-.75))
    assert abs(mean(sums)-target)<1.5
    return dict(estimate=sums,expected=target)

def times():
    d=json.loads((S/'L23-service.json').read_text())['samples']
    return [0]+[round(median(r['total'] for r in d[k])/1e6) for k in ('one','two')]

def workload(name):
    # arrival in microseconds. Even rooms require speed, odd rooms tolerate delay.
    z={}
    stream=[]
    if name=='closed':
        for i in range(8):
            r=json.loads((ROOT/f'results/series/online/member{i}.json').read_text())
            stream.append((0,i,0))
            for b in r['blocks']:z[i,b['j']]=round(b['env_s']*1e6)
    else:
        for i in range(80):
            a=150*i if name=='flat' else 600*(i//4)+[0,18,35,127][i%4]
            stream.append((a*1000,i,0))
    return stream,z

def run(name,rule,wait_ms=90,save=False):
    costs=times()
    q,z=workload(name)
    heapq.heapify(q)
    pool=[]
    now=0
    trace=[]
    batches=0
    def deadline(item):return item[0]+(235000 if item[1]%2==0 else 540000)
    def shift():
        while q and q[0][0]<=now:pool.append(heapq.heappop(q))
    while pool or q:
        if not pool:now=max(now,q[0][0])
        shift()
        if rule=='deadline':pool.sort(key=lambda r:(deadline(r),r))
        else:pool.sort()
        if rule in ('fixed','deadline') and len(pool)==1:
            depart=pool[0][0]+wait_ms*1000
            if rule=='deadline':depart=min(depart,deadline(pool[0])-1000*costs[2])
            if q:depart=min(depart,q[0][0])
            now=max(now,depart)
            shift()
            if rule=='deadline':pool.sort(key=lambda r:(deadline(r),r))
        start=now
        size=min(1 if rule=='single' else 2,len(pool))
        # If the first deadline is achievable only as a singleton, preserve it.
        if rule=='deadline' and start+costs[1]*1000<=deadline(pool[0])<start+costs[size]*1000:size=1
        batch=pool[:size]
        del pool[:size]
        batches+=1
        now+=costs[size]*1000
        for item in batch:
            a,i,j=item
            assert a<=start
            trace.append([i,j,a,start,now,deadline(item),size])
            if (i,j+1) in z:heapq.heappush(q,(now+z[i,j],i,j+1))
    lat=sorted(t[4]-t[2] for t in trace)
    good=[t for t in trace if t[4]<=t[5]]
    by_class=[[sum(t[0]%2==a for t in good),sum(t[0]%2==a for t in trace)] for a in (0,1)]
    assert len(trace)==len(set((t[0],t[1]) for t in trace))==(95 if z else 80)
    if z:
        end={(t[0],t[1]):t[4] for t in trace}
        assert all(t[1]==0 or t[2]==end[t[0],t[1]-1]+z[t[0],t[1]-1] for t in trace)
    r=dict(batches=batches,items=len(trace),last_ms=now/1000,good=len(good),by_class=by_class,
           mean=round(mean(lat)/1000,3),p95=lat[math.ceil(.95*len(lat))-1]/1000,
           good_per_s=round(len(good)*1e6/now,4))
    if save:r['trace']=trace
    return r

def study():
    scenarios={name:{rule:run(name,rule,save=True) for rule in ['single','ready','fixed','deadline']} for name in ['flat','burst','closed']}
    sweep={name:[run(name,'fixed',wait) for wait in range(0,181,5)] for name in ['flat','burst','closed']}
    return dict(mg1=[queue_test(False),queue_test(True)],cost_ms=times(),scenarios=scenarios,sweep=sweep)

if __name__=='__main__':
    r=study()
    if '--records' in sys.argv:assert json.loads(OUT.read_text())==r
    else:OUT.write_text(json.dumps(r,indent=1)+'\n')
    print([mean(x['estimate']) for x in r['mg1']],r['cost_ms'])
    for name,rows in r['scenarios'].items():
        print(name)
        for k,v in rows.items():print(k,*list(v.values())[:-1])
