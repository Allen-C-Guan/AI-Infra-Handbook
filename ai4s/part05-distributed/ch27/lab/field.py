"""The same finite field on one and two workers, with the terminal placement kept explicit."""
from world import *

def step(z,i=None,group=None):
    # A replicated endpoint at each physical boundary. Only the artificial cut exchanges data.
    if i is not None:
        send=z[-1 if i==0 else 0].clone()
        both=z.new_empty(2,*send.shape)
        dist.all_gather_into_tensor(both,send.unsqueeze(0),group=group)
        other=both[1-i]
    out=z*2
    out[1:].add_(z[:-1])
    out[:-1].add_(z[1:])
    out[0].add_(other if i==1 else z[0])
    out[-1].add_(other if i==0 else z[-1])
    return out.mul_(.25)

def projected(x,u,v,tile=0):
    if not tile:return ((x@u).relu_())@v
    n=x.shape[0];q=t.empty_like(x)
    for start in range(0,n,tile):
        slab=x[start:start+tile]
        hidden=(slab@u).relu_()
        t.mm(hidden.flatten(0,1),v,out=q[start:start+tile].flatten(0,1))
        del hidden
    return q

def allrows(x):
    z=x.new_empty((2*len(x),*x.shape[1:]))
    dist.all_gather_into_tensor(z,x)
    return z

def methods(i,dev,inputs,tile):
    a,b,c=inputs
    assert len(a)%2==0 and b.shape[1]%2==0 and min(len(a),tile)>0
    x,u,v=(z.to(dev)for z in inputs)
    rows=len(x)//2
    sl=slice(i*rows,(i+1)*rows)
    local=x[sl].clone()
    us=u.chunk(2,1)[i].clone();vs=v.chunk(2,0)[i].clone()
    def one(f):return f if i==0 else lambda:None
    def field(h,k=None):
        z=(h@u).relu_()
        r=step(z,k)
        del z
        return r@v
    def summed(raw,scatter):
        q=projected(raw,us,vs)
        if scatter:
            part=t.empty_like(local)
            dist.reduce_scatter_tensor(part,q)
            return step(part,i)
        dist.all_reduce(q)
        return step(q)[sl].clone()
    def slim():return step(projected(local,u,v),i)
    return {
        'original':one(lambda:field(x)),
        'local':one(lambda:step(projected(x,u,v))),
        'tiled':one(lambda:step(projected(x,u,v,tile))),
        'feature':lambda:summed(x,False),
        'scatter':lambda:summed(x,True),
        'rebuild':lambda:summed(allrows(local),True),
        'wide':lambda:field(local,i),
        'slim':slim,
        'panel':lambda:step(projected(local,u,v,tile),i),
        'everyone':lambda:allrows(slim())
    }
def expected(y,k,i):
    if k in ('original','local','tiled'):return y if i==0 else None
    return y if k=='everyone'else y.chunk(2)[i]
def demand(shape,tile,name):
    h,w,c,k=shape
    x=h*w*c*4
    # Logical nonlocal payload per rank, counting the other half of a two-way exchange.
    narrow=4*w*c
    return dict(original=[],local=[],tiled=[],feature=[x],scatter=[x//2,narrow],
        rebuild=[x//2,x//2,narrow],wide=[4*w*k],slim=[narrow],panel=[narrow],
        everyone=[narrow,x//2])[name]
def resident(shape,label,i):
    h,w,c,k=shape
    x=h*w*c*4;p=8*c*k
    if label in ('original','local','tiled'):return x+p if i==0 else 0
    if label in ('feature','scatter'):return x+p//2
    if label=='rebuild':return x//2+p//2
    return x//2+p
def run(i,n,dev,p,seed,sync):
    assert n==2
    tiny=t.tensor([1.,4.,2.,8.,3.]).reshape(5,1,1)
    local=tiny[:3]if not i else tiny[3:]
    expected5=stencil(tiny)
    got=step(local.to(dev),i)
    equal(got,expected5[:3] if not i else expected5[3:])
    rep=5 if dev=='cpu'else 17
    record={}
    settings=[('small',(32,64,16,256),4),('medium',(128,256,16,256),16),
              ('dense',(256,512,16,256),32)] if dev=='cpu'else [
              ('small',(32,64,16,256),4),('medium',(128,256,16,256),16),
              ('dense',(256,512,16,256),32),('deep',(256,512,16,1024),32)]
    for j,(key,shape,tile)in enumerate(settings):
        # Same deterministic source on both ranks. This is the test harness, outside the request.
        inputs=make_grid(shape)
        y=ref_grid(*inputs)
        pool=methods(i,dev,inputs,tile)
        clock=clocks(pool,sync,seed+j,reps=rep,warm=2)
        memory=measure(pool,sync)if dev!='cpu'else{}
        out={}
        for name,f in pool.items():
            val=f();ref=expected(y,name,i)
            if ref is None:assert val is None
            out[name]=dict(result=None if ref is None else equal(val,ref),
              stored=resident(shape,name,i),payload=demand(shape,tile,name))
            del val
        # Fresh numerical input, exactly the same positional contract.
        other=make_grid(shape,frame=1)
        oracle=ref_grid(*other)
        for name,f in methods(i,dev,other,tile).items():
            target=expected(oracle,name,i)
            if target is not None:out[name]['new']=equal(f(),target)
        record[key]=dict(shape=shape,tile=tile,checks=out,memory=memory,times=clock,
                         inputs=[stamp(z)for z in inputs],ref=stamp(y),new=stamp(oracle))
        del pool
        print(i,key,flush=True)
    return dict(five=got.cpu().ravel().tolist(),cases=record)
if __name__=='__main__':trial(run)
