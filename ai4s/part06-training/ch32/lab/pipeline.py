"""One real DataLoader and a small deterministic optimizer. Each process opens its own files."""
import os,time,psutil,torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
from orders import *
pool=sorted(os.sched_getaffinity(0))
def now():return time.perf_counter_ns()
def cpu():return time.process_time_ns()
class Tickets:
    def __init__(self,n,start=0):
        self.n=n;self.start=start;self.issued=[]
    def __len__(self):return (self.n-self.start+batch-1)//batch
    def __iter__(self):
        for a in range(self.start,self.n,batch):
            t=now();b=min(self.n,a+batch)
            self.issued.append([a,b,t])
            yield [(i,t) for i in range(a,b)]

class Reader(Dataset):
    def __init__(self,folder,listing,where='slab',method='plain',pause=False):
        self.path,self.zpath=paths(folder,where)
        self.where=where;self.ch=layouts[where]
        self.listing=listing
        self.method=method;self.file=self.db=None
        self.pid=None;self.pause=pause
        # The two replacements are populated before timing. Workers inherit read-only data.
        if method in ('compressed','decoded'):
            with self.path.open('rb')as f:
                self.blocks={}
                for (p,n),ix in address(self.path).items():
                    f.seek(p);s=f.read(n)
                    self.blocks[ix]=s if method=='compressed'else zlib.decompress(s)
        if method=='pread':self.address={ix:q for q,ix in address(self.path).items()}
        if method=='ready':self.ready=[reference(k) for k in listing]
    def __len__(self):return len(self.listing)
    def open(self):
        if self.pid is None:self.pid=os.getpid()
        assert self.pid==os.getpid()
        if self.db is None:
            if self.method=='zarr':
                self.db=zarr.open_array(str(self.zpath),mode='r')
            else:
                self.file=h5py.File(self.path,'r',rdcc_nbytes=73728,rdcc_nslots=1009,rdcc_w0=0.)
                self.db=self.file['air']
    def close(self):
        if self.file is not None:self.file.close()
        self.db=self.file=None;self.pid=None
    def read(self,k):
        if self.method in ('pread','compressed','decoded'):
            # Same slicing and assembly in the two memory controls.
            out=np.empty((4,8,12),dtype='<f4')
            for ix in touches(k,self.ch):
                if self.method=='pread':
                    if self.file is None:self.file=self.path.open('rb',buffering=0)
                    off,n=self.address[ix];buf=os.pread(self.file.fileno(),n,off)
                    assert len(buf)==n
                else:buf=self.blocks[ix]
                if self.method!='decoded':buf=zlib.decompress(buf)
                src=np.frombuffer(buf,dtype='<f4').reshape(self.ch)
                a=region(ix,self.ch)
                sl1=[];sl2=[]
                for z,b in zip(a,box(k)):
                    lo=max(z.start,b.start);hi=min(z.stop,b.stop)
                    sl1.append(slice(lo-z.start,hi-z.start));sl2.append(slice(lo-b.start,hi-b.start))
                out[tuple(sl2)]=src[tuple(sl1)]
            return out
        if self.method=='memory':return A[box(k)].copy()
        self.open()
        return self.db[box(k)]
    def __getitem__(self,key):
        pos,issued=key
        start=now();a=cpu();k=self.listing[pos]
        if self.pause and pos==0:time.sleep(.08)
        if self.method=='ready':x=self.ready[pos]
        else:x=self.read(k)
        got=now()
        if self.method!='ready':x=prepare(x,k)
        return pos,x,issued,start,got,now(),cpu()-a

class Locality(Reader):
    def __getitems__(self,items):
        # Change what the storage reader sees, never the sampler's permutation.
        if self.method=='batch':
            time0=now();c0=cpu()
            ordered=sorted(range(len(items)),key=lambda j:touches(self.listing[items[j][0]],self.ch))
            finish=now();cc=cpu()-c0
            out=[None]*len(items)
            for j in ordered:out[j]=self[items[j]]
            i=ordered[0];v=out[i];out[i]=(*v[:7],time0,finish,cc)
            return out
        return [self[item]for item in items]

def collect(rows):
    a=now();c=cpu()
    info=get_worker_info()
    ids=[v[0]for v in rows]
    values=torch.from_numpy(np.stack([v[1]for v in rows]))
    ready=now()
    plan=next((v[7:] for v in rows if len(v)>7),None)
    return values,ids,[info.id if info else -1,rows[0][2],min(v[3]for v in rows),a,ready,
        sum(v[4]-v[3]for v in rows),sum(v[5]-v[4]for v in rows),
        cpu()-c+sum(v[6]for v in rows)+(plan[2] if plan else 0),plan]
def bind(i):
    allowed=pool
    if len(allowed)<=i+1:raise RuntimeError('leave one CPU for the consumer')
    os.sched_setaffinity(0,{allowed[i+1]})
    torch.set_num_threads(1)
def loader(data,requests,workers,depth=1,ordered=True):
    os.sched_setaffinity(0,pool)
    return DataLoader(data,batch_sampler=requests,collate_fn=collect,
        num_workers=workers,prefetch_factor=depth if workers else None,
        persistent_workers=workers>0,worker_init_fn=bind,in_order=ordered,
        multiprocessing_context='fork'if workers else None)
def step(x,v):
    last=x[:,2].double();target=x[:,6].double();w=x[:,7].double()
    mass=w.sum()
    grad=((last*v-target)*w*last).sum()/mass
    return v-grad/8,grad,mass
def profile_workers(it):
    rows=[]
    for p in [os.getpid()]+[w.pid for w in getattr(it,'_workers',[])]:
        proc=psutil.Process(p)
        mem=proc.memory_full_info()
        rows.append([p,proc.cpu_affinity(),mem.rss,getattr(mem,'pss',None)])
    return rows
def epoch(data,requests,stream,workers,stop=None,initial=.85,probe=False,retain=False):
    records=[];ids=[];masses=[];slots=[]
    v=torch.tensor(initial,dtype=torch.float64)
    requests.issued.clear()
    os.sched_setaffinity(0,pool)
    begin=now();it=iter(stream);entered=now()
    os.sched_setaffinity(0,{pool[0]})
    after_create=len(requests.issued)
    goal=len(requests)if stop is None else stop
    for j in range(goal):
        a=now()
        x,batch_ids,stages=next(it)
        b=now()
        v,g,m=step(x,v)
        finish=now()
        if retain:slots.append(x.numpy().copy())
        ids.extend(batch_ids)
        masses.append([float(v),float(g),float(m)])
        records.append([*stages[:8],a,b,finish,len(requests.issued),stages[8]])
    end=now()
    extra=profile_workers(it)if probe else []
    return dict(records=records,values=masses,indices=ids,created=after_create,begin=begin,
                iter_ready=entered,end=end,issued=requests.issued.copy(),memory=extra,
                packed=hash_array(np.concatenate(slots))if slots else None)
def shutdown(stream,data):
    # This diagnostic explicitly ends a persistent iterator between configurations.
    if stream._iterator is not None:stream._iterator._shutdown_workers()
    data.close()
def rows(folder,listing,method,where):
    cls=Locality if method=='batch' else Reader
    return cls(folder,listing,where,method)
def audit(q,want):
    assert q['indices']==list(range(len(q['indices'])))
    for actual,expected in zip(q['values'],want,strict=True):
        assert np.allclose(actual,[expected[k]for k in ('value','grad','mass')],rtol=0,atol=1e-10)
def run(folder,seed):
    os.sched_setaffinity(0,{pool[0]})
    torch.set_num_threads(1)
    listing=manifest(seed);stats=[coefficient(q)for q in listing]
    want=evolve(stats,list(range(len(listing))))
    ident=hash_array(np.stack(list(map(reference,listing))))
    out={}
    options=[('slab',m,w,p)for m in ('plain','batch')for w,p in [(0,0),(1,1),(2,1),(2,2),(2,4),(4,2)]]
    options+=[('patch','plain',w,p)for w,p in [(0,0),(2,2),(4,2)]]
    random.Random(seed).shuffle(options)
    for l,m,w,p in options:
        data=rows(folder,listing,m,l);requests=Tickets(len(data))
        stream=loader(data,requests,w,p)
        results=[]
        try:
            for j in range(5):
                tr=epoch(data,requests,stream,w,probe=j in (0,4))
                audit(tr,want);results.append(tr)
            check=epoch(data,requests,stream,w,retain=True)
            audit(check,want);assert check['packed']==ident
        finally:shutdown(stream,data)
        out[f'{l}/{m}/{w}/{p}']=dict(epochs=results,packed=check['packed'])
    return dict(seed=seed,pool=pool,affinity=sorted(os.sched_getaffinity(0)),torch=torch.__version__,
                git=torch.version.git_version,options=options,cases=out)
if __name__=='__main__':save(sys.argv[3],run(sys.argv[1],int(sys.argv[2])))
