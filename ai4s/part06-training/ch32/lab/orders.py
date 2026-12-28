"""Separate storage order, delivery order and optimizer batches."""
from blocks import *
from collections import OrderedDict
batch=16
def schedule(keys,layout,limit):
    unit=len(keys)if limit==0 else limit
    for a in range(0,len(keys),unit):
        ids=list(range(a,min(len(keys),a+unit)))
        if unit>1:ids.sort(key=lambda i:touches(keys[i],layouts[layout]))
        yield ids
def coefficient(k):
    a=reference(k).astype('float64')
    last,target,w=a[2],a[6],a[7]
    return float((w*last**2).sum()),float((w*last*target).sum()),float(w.sum())
def evolve(stats,order):
    v=.85;steps=[]
    for a in range(0,len(order),batch):
        ids=order[a:a+batch]
        xx,xy,mass=np.array([stats[i]for i in ids]).sum(0)
        grad=float((v*xx-xy)/mass)
        v-=grad/8
        steps.append(dict(lane=a//batch,count=len(ids),mass=float(mass),grad=grad,value=v))
    return steps

def trace(folder,label,keys,ids,capacity):
    h,_=paths(folder,label);idx=address(h)
    records=[];stamps=[]
    with Spy(h,'r')as reader:
        reader.record=[]
        with h5py.File(reader,'r',rdcc_nbytes=capacity,rdcc_nslots=1009,rdcc_w0=0.)as f:
            a=f['air']
            for i in ids:
                k=keys[i];reader.record.clear()
                v=a[box(k)]
                assert np.array_equal(v,A[box(k)])
                reads=[(blob(idx[q]),q[1])for q in reader.record if q in idx]
                records.append(reads)
                stamps.append(hash_array(v))
    return records,stamps
def one(folder,label,keys,limit,stats,capacity):
    ch=layouts[label];size=int(np.prod(ch))*4
    parts=list(schedule(keys,label,limit))
    order=[i for block in parts for i in block]
    count=len(order)
    assert sorted(order)==list(range(len(keys)))
    calls,stamps=trace(folder,label,keys,order,capacity)
    restored=[None]*count;pending={};need=0;high=0
    available=[]
    for t,index in enumerate(order):
        pending[index]=stamps[t]
        while need in pending:
            restored[need]=pending.pop(need)
            need+=1
        high=max(high,len(pending));available.append(need)
    assert restored==[hash_array(A[box(k)])for k in keys]
    nread=sum(map(len,calls))
    requests=sum(len(touches(q,ch))for q in keys)
    return dict(index=order,reads=calls,read_count=nread,requests=requests,
                avoided=requests-nread,expanded=nread*size,
                compressed=sum(b for row in calls for _,b in row),
                held=high,first=available.index(next(v for v in available if v>=batch))+1,
                prefix=available,restored=digest(''.join(restored).encode()),
                delivered=digest(''.join(stamps).encode()),training_if_reordered=evolve(stats,order))
def run(folder,seed):
    keys=manifest(seed)
    stats=[coefficient(k) for k in keys]
    cache=73728
    cases={}
    for name in layouts:
        for limit in [1,16,64,0]:
            cases[name+'/'+str(limit)]=one(folder,name,keys,limit,stats,cache)
    return dict(seed=seed,keys=keys,stats=stats,cache=cache,batch=batch,cases=cases,
                training=evolve(stats,list(range(len(keys)))))
if __name__=='__main__':save(sys.argv[3],run(sys.argv[1],int(sys.argv[2])))
