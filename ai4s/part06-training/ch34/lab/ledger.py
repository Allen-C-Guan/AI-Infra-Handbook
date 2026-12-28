"""Record wrapper metadata, local backing storage and allocator counters separately."""
from world import *
import gc
def counters(dev):
    if dev=='cpu':return {}
    s=t.npu.memory_stats()
    return {q:[s[q+'.all.'+key]for key in ('current','peak')]for q in ('active_bytes','allocated_bytes','reserved_bytes')}
class Ledger:
    def __init__(self):
        self.keys={}
    def describe(self,v):
        local=getattr(v,'_local_tensor',v)
        st=local.untyped_storage()
        token=(str(st.device),st.data_ptr(),st.nbytes())
        addr=self.keys.setdefault(token,len(self.keys))
        return dict(shape=list(v.shape),local=list(local.shape),stride=list(local.stride()),device=str(local.device),
            dtype=str(local.dtype),offset=local.storage_offset(),logical=v.numel()*v.element_size(),
            payload=local.numel()*local.element_size(),capacity=st.nbytes(),token=addr)
    def snapshot(self,objects):
        rows={k:self.describe(v) for k,v in objects.items()if v is not None}
        live={v['token']:v['capacity']for v in rows.values()}
        return dict(entries=rows,logical=sum(r['logical'] for r in rows.values()),
            payload=sum(r['payload']for r in rows.values()),unique=sum(live.values()),
            device_bytes=sum({r['token']:r['capacity']for r in rows.values()if r['device']!='cpu'}.values()))
    def model(self,model,opt,extra=None):
        names={}
        for k,p in model.named_parameters():
            names[k]=p
            if p.grad is not None:names[k+'/grad']=p.grad
            for tag,z in opt.state.get(p,{}).items():
                if t.is_tensor(z):names[k+'/'+tag]=z
        if extra:names.update(extra)
        return self.snapshot(names)

def alias(dev):
    l=Ledger()
    x=t.arange(8*6,device=dev,dtype=t.float32).view(8,6)
    crop=x[1:3,2:5]
    stride=x[:,1::2]
    y=x.T
    copy=crop.contiguous()
    dup=crop.detach()
    records=l.snapshot(dict(base=x,transpose=y,corner=crop,every_other=stride,copy=copy,detached=dup))
    del y,x,stride,crop
    after=l.snapshot(dict(detached=dup,copy=copy))
    assert records['unique']==216 and after['unique']==216
    return dict(all=records,two=after,clone=l.snapshot(dict(copy=copy)),values=copy.cpu().tolist())

def adam(dev,shape,dtype=t.float32,amsgrad=False,foreach=False):
    log=Ledger();history=[]
    def note(k):
        sync()
        history.append(dict(key=k,visible=log.model(model,opt),counters=counters(dev)))
        if dev!='cpu':t.npu.reset_peak_memory_stats()
    sync=(lambda:None) if dev=='cpu'else t.npu.synchronize
    gc.collect();sync()
    if dev!='cpu':t.npu.reset_peak_memory_stats()
    initial=counters(dev)
    model=t.nn.Linear(shape[1],shape[0],bias=False,dtype=dtype,device=dev)
    with t.no_grad():model.weight.fill_(.25)
    opt=t.optim.AdamW(model.parameters(),lr=.0625,weight_decay=.125,amsgrad=amsgrad,foreach=foreach,fused=False)
    x=t.full((4,shape[1]),1/16,device=dev,dtype=dtype)
    note('constructed')
    for j,mode in enumerate((False,True)):
        y=model(x)
        note('forward'+str(j))
        y.float().sum().backward()
        del y
        note('backward'+str(j))
        opt.step()
        note('updated'+str(j))
        opt.zero_grad(set_to_none=mode)
        note('cleared'+str(j))
    sync()
    state=opt.state[model.weight]
    assert int(state['step'].item())==2
    assert model.weight.grad is None
    return dict(shape=shape,dtype=str(dtype),amsgrad=amsgrad,foreach=foreach,initial=initial,history=history,
        state={k:[str(v.dtype),str(v.device),float(v.flatten()[0])]for k,v in state.items()},
        param=float(model.weight.detach().flatten()[0]))
def stream_use(dev):
    assert dev!='cpu'
    api=t.npu
    side=api.Stream()
    a=t.ones((2048,2048),device=dev)*.5
    out=t.empty_like(a)
    t.mm(a,a,out=out)
    api.synchronize()
    captures=[]
    for j in range(4):
        guarded=j%2==0
        x=t.full((1024,1024),float(3+j),device=dev)
        ptr=x.data_ptr()
        ready=api.current_stream().record_event()
        api.synchronize()
        before=counters(dev)
        with api.stream(side):
            side.wait_event(ready)
            for _ in range(48):t.mm(a,a,out=out)
            y=x.sum()
            if guarded:x.record_stream(side)
            done=side.record_event()
        if not guarded:done.synchronize()
        del x
        state=done.query()
        immediate=counters(dev)
        z=t.empty((1024,1024),device=dev)
        reused=ptr==z.data_ptr()
        done.synchronize()
        assert y.item()==float(3+j)*1024**2
        # A second allocation lets the allocator process the pending event.
        reserve=t.empty_like(z)
        captures.append(dict(recorded=guarded,complete_at_probe=state,reused=reused,before=before,
            after_delete=immediate,after_sync=counters(dev),sum=y.item()))
        del z,y,reserve
        api.synchronize()
    return captures
def run(dev):
    configs=[('tiny',(4,3),t.float32,False,False),('fp32',(1024,2048),t.float32,False,False),
        ('bf16',(1024,2048),t.bfloat16,False,False),('ams',(1024,2048),t.float32,True,False),
        ('foreach',(1024,2048),t.float32,False,True)]
    return dict(aliases=alias(dev),adam={k:adam(dev,*c)for k,*c in configs},
        streams=stream_use(dev)if dev!='cpu'else [])
if __name__=='__main__':
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0'
    save(sys.argv[1],run(dev))
