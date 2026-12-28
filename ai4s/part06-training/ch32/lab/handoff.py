"""Host source lifetime and device reread are different dependencies."""
from pipeline import *
from contextlib import nullcontext
def backend(kind):
    if kind=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('no CUDA device')
        api=torch.cuda;extra={'cuda':torch.version.cuda}
    elif kind=='npu':
        import torch_npu
        api=torch.npu;extra={'torch_npu':torch_npu.__version__,'revision':torch_npu.version.git_version}
        if api.device_count()!=1:raise ValueError('choose one assigned device')
    else:raise ValueError(kind)
    api.set_device(0)
    return api,kind+':0',dict(kind=kind,torch=torch.__version__,git=torch.version.git_version,
        name=api.get_device_name(0),pool=pool,**extra)
def update(x,v):
    last,target,w=x[:,2],x[:,6],x[:,7]
    mass=w.sum()
    grad=((v*last-target)*w*last).sum()/mass
    value=v-grad*.125
    return value,torch.stack((value,grad,mass))
def truth(listing):
    a=torch.from_numpy(np.stack([reference(k)for k in listing]))
    values=[(x,list(range(i*batch,i*batch+x.size(0))),[])for i,x in enumerate(a.split(batch))]
    v=torch.tensor(.85);trace=[]
    for x,ids,_ in values:
        v,z=update(x,v);trace.append(z)
    return values,torch.stack(trace)
class Flow:
    def __init__(self,api,dev):
        self.api=api;self.dev=dev
        self.copy=api.Stream()
        self.compute=api.current_stream()
        self.host=[torch.empty((batch,8,8,12),pin_memory=True)for _ in range(2)]
        assert all(v.is_pinned() for v in self.host)
        self.target=[torch.empty_like(v,device=dev,pin_memory=False)for v in self.host]
        self.initial=torch.tensor(.85,device=dev)
        api.synchronize()
    def run(self,source,mode,want,mark=False):
        api=self.api;api.synchronize()
        v=self.initial
        sent=[None]*2;used=[None]*2
        ids=[];wait=[];report=[]
        def stamp(i,name):
            return torch.profiler.record_function(f'lesson32/{mode}/{i}/{name}')if mark else nullcontext()
        t0=now()
        it=iter(source)
        created=now()
        for j in range(len(source)):
            a=now()
            with stamp(j,'next'):x,seq,_=next(it)
            b=now();ids.extend(seq)
            s=j%2;n=x.size(0)
            with stamp(j,'prepare'):
                if mode in ('pinned','side'):
                    # CPU is about to overwrite a source, so a device-stream wait is insufficient.
                    if sent[s] is not None:sent[s].synchronize()
                    self.host[s][:n].copy_(x)
                    x=self.host[s][:n]
                y=self.target[s][:n]
            c=now()
            with stamp(j,'copy'):
                if mode=='side':
                    with api.stream(self.copy):
                        if used[s] is not None:self.copy.wait_event(used[s])
                        y.copy_(x,non_blocking=True)
                        sent[s]=self.copy.record_event()
                    self.compute.wait_event(sent[s])
                elif mode=='resident':y=x
                elif mode in ('blocking','pageable','pinned','loader_pin'):
                    y.copy_(x,non_blocking=mode!='blocking')
                    if mode=='pinned':sent[s]=self.compute.record_event()
                else:raise KeyError(mode)
            d=now()
            with stamp(j,'use'):
                v,z=update(y,v)
                if mode=='side':used[s]=self.compute.record_event()
            e=now();report.append(z)
            wait.append([b-a,c-b,d-c,e-d])
        submit=now()
        api.synchronize()
        finish=now()
        out=torch.stack(report).cpu()
        assert torch.isfinite(out).all()
        assert torch.allclose(out,want,rtol=2e-5,atol=3e-6),float((out-want).abs().max())
        assert ids==list(range(len(ids))) and len(ids)==(len(source)-1)*batch+len(seq)
        return dict(ids=digest(str(ids).encode()),count=len(ids),begin=t0,
            elapsed=[(q-t0)/1000 for q in (created,submit,finish)],ns=wait,final=out[-1].tolist(),
            gap=(out-want).abs().max(0).values.tolist())
def run(folder,seed,kind,short=False):
    torch.set_num_threads(1)
    api,dev,env=backend(kind)
    listing=manifest(seed)
    warm,want=truth(listing)
    flow=Flow(api,dev)
    resident=[(x.to(dev),i,z)for x,i,z in warm]
    locked=[(x.pin_memory(),i,z)for x,i,z in warm]
    assert all(x.is_pinned() for x,_,_ in locked)
    choices=['blocking','pageable','pinned','side','resident','loader_pin']
    rng=random.Random(seed);orders=[];modes={k:[]for k in choices}
    loops=3 if short else 10
    for _ in range(loops):
        rng.shuffle(choices);orders.append(choices.copy())
        for k in choices:
            source=resident if k=='resident'else locked if k=='loader_pin'else warm
            modes[k].append(flow.run(source,k,want))
    # No fork after device initialization. Each worker has its own file.
    jobs=[('slab','plain',0,False),('slab','batch',0,False),('patch','plain',0,False),
          ('patch','plain',2,False),('patch','plain',2,True),('slab','batch',2,True)]
    if short:jobs=jobs[-1:]
    rng.shuffle(jobs);cases={}
    for label,m,w,pin in jobs:
        ds=rows(folder,listing,m,label)
        opts=dict(multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=2)if w else {}
        loader0=DataLoader(ds,batch_sampler=Tickets(len(ds)),collate_fn=collect,num_workers=w,
                    worker_init_fn=bind,pin_memory=pin,**opts)
        results=[]
        try:
            for j in range(2 if short else 6):
                results.append(flow.run(loader0,'loader_pin' if pin else 'pageable',want))
            z=next(iter(loader0))[0]
            assert z.is_pinned()==pin
        finally:shutdown(loader0,ds)
        cases[f'{label}/{m}/{w}/{int(pin)}']=results
    return dict(seed=seed,environment=env,orders=orders,modes=modes,cases=cases,expected=want.tolist(),
                total_bytes=sum(x.numel()*x.element_size()for x,_,_ in warm))
if __name__=='__main__':save(sys.argv[3],run(sys.argv[1],int(sys.argv[2]),sys.argv[4],'--short'in sys.argv))
