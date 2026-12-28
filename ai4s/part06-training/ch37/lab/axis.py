"""All-to-all and gradient evidence on CPU or two devices."""
from pair import *
def transpose(x,log,tag):
    r,n,h=x.shape
    send=t.stack(list(x.split(r,dim=1))).contiguous()
    recv=t.empty_like(send)
    dist.all_to_all_single(recv,send)
    if log is not None:log.append([tag,list(send.shape),send.numel()*send.element_size()//2])
    return recv.permute(2,0,1,3).reshape(r,n,h).contiguous()
class Exchange(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,log):ctx.log=log;return transpose(x,log,'swap')
    @staticmethod
    def backward(ctx,v):return transpose(v.contiguous(),ctx.log,'back'),None
def run(i,p,dev,path,seed,sync):
    assert p==2
    trials={}
    for m,n in shapes():
        raw=make(m,n,seed)
        data=prepare(i,p,raw,dev);reference=oracle(m,seed)
        comm=[];prior=[]
        def recorded(x):
            z=Exchange.apply(x,comm)
            assert z.shape==x.shape
            return z
        def merge(q):
            prior.append(q.detach().cpu().clone())
            comm.append(['sum',list(q.shape),q.numel()*q.element_size()])
            dist.all_reduce(q)
        value=step(data,m,n,recorded,merge)
        good=check(value,reference,i,p,m,n)
        gap=(prior[0]-value[2].cpu()).abs().max().item()
        assert gap>1e-7
        correct=value[2].cpu().clone()
        del value
        # Negative control for padding uses the same contributions but a different denominator.
        wrong=step(data,m,n,lambda x:Exchange.apply(x,None),dist.all_reduce,denom=n)
        bad=float((wrong[2].cpu()-(reference[2].float() if m==n else
                         t.nn.functional.pad(reference[2].float(),(0,n-m,0,n-m)))).abs().max())
        t.testing.assert_close(wrong[2].cpu(),correct*(m/n)**2,rtol=2e-4,atol=1e-8)
        if m<n:assert bad>1e-6
        del wrong
        def job():return step(data,m,n,lambda x:Exchange.apply(x,None),dist.all_reduce)
        if dev!='cpu':
            sync();dist.barrier();sync()
            start=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
            z=job();sync()
            good['peak']=t.npu.max_memory_allocated()-start
            del z
        clocks=timing({'distributed':job},dev,seed+n,sync,dist.barrier,count=13)
        trials[f'{m}/{n}']=dict(m=m,n=n,log=comm,pre=stamp(prior[0]),missing_gap=gap,
            padded_gap=bad,checked=good,formula=work(m,n,p),clocks=clocks)
        if dev!="cpu" and m==n==128:
            from device import profile
            trials[f"{m}/{n}"]["profile"]=profile(dev,path/"profile",sync,job)
    return dict(cases=trials)
if __name__=='__main__':trial(run)
