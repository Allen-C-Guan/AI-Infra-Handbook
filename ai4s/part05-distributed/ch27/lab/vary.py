"""Fixed destination contract. Counts are rows at the Python boundary."""
from world import *
def prepare(i,dev,m,c,cut):
    lengths=[cut,m-cut];mx=max(lengths)
    start=0 if i==0 else cut
    if not 0<cut<m or c<1:raise ValueError('invalid split')
    x=t.arange(m*c,dtype=t.long).reshape(m,c).remainder(127).float()-63
    part=x.narrow(0,start,lengths[i])
    src=part.clone().to(dev)
    contribution=(x*(i+1)).to(dev)

    def gather():
        # Put the shorter row block in a padded slot, then return a compact result.
        tmp=src.new_zeros((mx,c))
        tmp[:len(src)].copy_(src)
        both=src.new_empty((2*mx,c))
        dist.all_gather_into_tensor(both,tmp)
        return t.cat((both[:cut],both[mx:mx+lengths[1]]))
    def reduce():
        tmp=src.new_zeros((2*mx,c))
        tmp[:cut].copy_(contribution[:cut])
        tmp[mx:mx+lengths[1]].copy_(contribution[cut:])
        out=src.new_empty((mx,c))
        dist.reduce_scatter_tensor(out,tmp)
        return out[:lengths[i]].clone()
    def exchange():
        peer=1-i
        out=src.new_empty((lengths[peer],c))
        send=[0,0];send[peer]=lengths[i]
        receive=[0,0];receive[peer]=lengths[peer]
        dist.all_to_all_single(out,src,receive,send)
        return t.cat((src,out)if i==0 else(out,src))
    pool={'pad_g':gather,'pad_r':reduce,'pair_g':exchange}
    # Equal lengths need neither padding nor another compacting copy.
    if cut==m-cut:
        def even_g():
            out=src.new_empty((m,c));dist.all_gather_into_tensor(out,src)
            return out
        def even_r():
            out=t.empty_like(src);dist.reduce_scatter_tensor(out,contribution)
            return out
        pool.update(even_g=even_g,even_r=even_r)
    if dev!='cpu':
        import torch_npu as ext
        def direct():
            out=src.new_empty((m,c))
            ext.distributed.all_gather_into_tensor_uneven(out,src,lengths)
            return out
        def scatter():
            out=t.empty_like(src)
            ext.distributed.reduce_scatter_tensor_uneven(out,contribution,lengths)
            return out
        pool.update(native_g=direct,native_r=scatter)
    expected={k:x if k.endswith('_g')else part*3 for k in pool}
    return pool,expected
def paths(jobs,sync):
    results={}
    for k,f in jobs.items():
        with t.autograd.profiler.profile(use_kineto=False)as profile:
            x=f();sync()
        results[k]=[e.name for e in profile.function_events if any(q in e.name.lower()
            for q in ('hccl','c10d','gloo:','alltoall','all_to_all','copy_','cat','zero_','clone'))]
        del x
    return results
def run(i,n,dev,p,seed,sync):
    assert n==2
    cases={}
    settings=[('five',5,3,1),('split',4096,37,2048),('tail',4096,37,256),
              ('even',65536,37,32768),('large',65536,37,4096),('reverse',65536,37,61440)]
    for j,(label,m,c,cut)in enumerate(settings):
        pool,expected=prepare(i,dev,m,c,cut)
        times=clocks(pool,sync,seed+j,21)
        mem=measure(pool,sync)if dev!='cpu'else{}
        vals={k:equal(f(),expected[k])for k,f in pool.items()}
        cases[label]=dict(shape=[m,c],lengths=[cut,m-cut],outputs=vals,memory=mem,times=times)
    jobs,_=prepare(i,dev,4096,37,256)
    return dict(cases=cases,paths=paths(jobs,sync))
if __name__=='__main__':trial(run)
