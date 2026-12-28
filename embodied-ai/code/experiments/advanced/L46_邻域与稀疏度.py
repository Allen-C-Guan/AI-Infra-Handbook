"""Exact fixed-radius on CPU. Bucket width equals radius. Compare same Python distance predicate."""
from pathlib import Path
import itertools,json,math,random,statistics,time,sys,hashlib
P=Path(__file__).resolve().parents[2]/'results/advanced/L46-grid.json'
def grid(p):return tuple(math.floor(t/2) for t in p)
def ok(p,q):
    return (p[0]-q[0])**2+(p[1]-q[1])**2+(p[2]-q[2])**2<=4
def query(keys,queries,hashed):
    count=0
    out=[]
    if hashed:
        cells={}
        for i,p in enumerate(keys):cells.setdefault(grid(p),[]).append(i)
        def find(q):
            c=grid(q)
            return itertools.chain.from_iterable(cells.get(k,()) for k in itertools.product(*(range(j-1,j+2) for j in c)))
    else:
        def find(q):return range(len(keys))
    for q in queries:
        hit=[]
        for i in find(q):
            count+=1
            if ok(keys[i],q):hit.append(i)
        out.append(sorted(hit))
    return count,out
def sample(span,n,m,seed):
    rng=random.Random(seed)
    a=[[rng.randrange(-span,span) for _ in range(3)] for _ in range(n+m)]
    a[:4]=[[-1,0,0],[1,0,0],[1,0,0],[0,2,0]]
    a[n]=[0,0,0]
    return a[:n],a[n:]
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def run():
    rec=[]
    for n in [16,256,2048]:
        for span in [32,2]:
            keys,qs=sample(span,n,96,3146)
            ref=query(keys,qs,False)[1]
            row=dict(n=n,span=span,hash=digest(ref),hits=sum(map(len,ref)),dense=[],grid=[])
            for j in range(5):
                for method in (['grid','dense'] if j%2 else ['dense','grid']):
                    start=time.perf_counter_ns()
                    c,out=query(keys,qs,method=='grid')
                    row[method].append((time.perf_counter_ns()-start)/1e6)
                    assert out==ref
                    if method=='grid':row['candidates']=c
            rec.append(row)
    return rec
def check(data):
    assert len(data)==6
    for r in data:
        n=r['n']
        keys,qs=sample(r['span'],n,96,3146)
        c,out=query(keys,qs,True)
        assert out==query(keys,qs,False)[1] and digest(out)==r['hash']
        assert c==r['candidates'] and sum(map(len,out))==r['hits']
        print(n,r['span'],c,r['hits'],*[round(statistics.median(r[k]),4) for k in ('dense','grid')])
if __name__=='__main__':
    saved='--records' in sys.argv
    data=json.loads(P.read_text()) if saved else run()
    check(data)
    if not saved:P.write_text(json.dumps(data,indent=2)+'\n')
