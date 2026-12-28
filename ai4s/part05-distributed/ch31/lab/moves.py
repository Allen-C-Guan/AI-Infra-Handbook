"""Fixed number of useful input rows; terminal tensors explicitly differ across tasks."""
from letters import *

def source(i,c,dev):
    v=t.arange(c,dtype=t.float32)[:,None]%8
    return (v/16+t.tensor(basic()['x'][i])).to(dev).T
def shuffle(x,i,k,method):
    table0=routes[k]
    op=Deliver(table0,i,method)
    return lambda:op(x)

def programs(x,i):
    def merge():
        z=x.clone() if x.is_contiguous() else x.contiguous()
        dist.all_reduce(z)
        return z
    def collect():
        z=allrows(x,4)
        return z[16*((i-1)%4):16*((i-1)%4+1)].clone()
    bag={'reduce':merge,'split_sum':lambda:allrows(parts(x),4),'ring':lambda:ring(x,i)[0],
        'collect':collect,'pack':lambda:x.contiguous()}
    for k in ('block','halo','ragged','quiet','skew'):
        for how in ('variable','padded'):
            bag[k+'/'+how]=shuffle(x,i,k,how)
    bag['block/fixed']=shuffle(x,i,'block','fixed')
    return bag

def gold(name,i,c):
    v=t.arange(c,dtype=t.float32)[None,:]%8
    if name in ('reduce','split_sum'):
        return t.tensor(basic()['full'],dtype=t.float32)[:,None]+v/4
    k='halo' if name in ('ring','collect')else name.split('/')[0]
    rows=basic()['x'][i] if name=='pack'else basic()['expected'][k][i]
    return t.tensor(rows,dtype=t.float32)[:,None]+v/16

def run(i,n,dev,p,seed,sync):
    tests={}
    widths=(1,4096,65536,524288) if dev!='cpu'else (1,4096,65536)
    for c in widths:
        x=source(i,c,dev)
        jobs=programs(x,i)
        ts=clocks(jobs,sync,seed+c,17 if dev!='cpu'else 7,4)
        verified={}
        for k,f in jobs.items():
            y=f()
            verified[k]=equal(y,gold(k,i,c))
        tests[str(c)]=dict(times=ts,input=stamp(x),stride=list(x.stride()),checks=verified,
            peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(cases=tests)
if __name__=='__main__':trial(run)
