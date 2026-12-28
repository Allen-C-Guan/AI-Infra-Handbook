"""Counterbalanced host measurements. Values are per decision over twelve already-built objects."""
from pathlib import Path
import time,random,statistics,json,sys
import torch
from work import stream,meta,CAP,amount
from replay import split_bytes,verify

def main():
    torch.set_num_threads(1)
    jobs=stream()
    order=list(range(len(jobs)))
    def shape():return [tuple(j.data.x.shape)for j in jobs]
    def size():return [amount(j.data.x.shape[0],j.data.edge_index.shape[1])for j in jobs]
    def bounds():return [meta(j.data,False)for j in jobs]
    def rows():return [meta(j.data,True)for j in jobs]
    def scan():return [torch.bincount(j.data.edge_index[1],minlength=len(j.data.x))for j in jobs]
    fns=dict(shape=shape,size=size,bounds=bounds,rows=rows,scan=scan)
    def timing(fn,n=1):
        a=time.perf_counter_ns()
        for _ in range(n):fn()
        return (time.perf_counter_ns()-a)/n/1000
    cold={k:timing(fn)for k,fn in fns.items()}
    cache=rows()
    def plan(cost):
        return verify(list(split_bytes(order,cost,CAP)),cost,CAP)
    def prepared():return plan([r['bytes']for r in cache])
    def inline():return plan([r['bytes']for r in rows()])
    fns.update(prepared=prepared,inline=inline)
    for k in ('prepared','inline'):cold[k]=timing(fns[k])
    assert prepared()==inline()
    for fn in fns.values():
        for _ in range(6):fn()
    rng=random.Random(219);orders=[];obs={k:[]for k in fns}
    for _ in range(25):
        keys=rng.sample(list(fns),len(fns));orders.append(keys)
        for k in keys:obs[k].append(timing(fns[k],20))
    qs={k:statistics.quantiles(v,n=4,method='inclusive')for k,v in obs.items()}
    out=dict(names=''.join(j.name for j in jobs),units='us per 12 requests',threads=1,
             first=cold,warm=6,inner=20,orders=orders,raw=obs,q=qs)
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,indent=1)
    print({k:round(v[1],2) for k,v in qs.items()})
if __name__=='__main__':main()
