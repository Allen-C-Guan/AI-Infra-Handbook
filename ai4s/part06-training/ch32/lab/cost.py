"""Mechanism replacements and an isolated page-residency probe. Linux only."""
from pipeline import *
import mmap,ctypes
def beneath(folder,seed):
    listing=manifest(seed)
    stats=[coefficient(k)for k in listing]
    want=evolve(stats,list(range(len(listing))))
    expected=hash_array(np.stack(list(map(reference,listing))))
    choices=['plain','batch','zarr','pread','compressed','decoded','memory','ready']
    rng=random.Random(seed);orders=[];cases={}
    for layout in ('slab','patch'):
        jobs={}
        for k in choices:
            data=rows(folder,listing,k,layout)
            req=Tickets(len(data))
            stream=loader(data,req,0,0)
            jobs[k]=(data,req,stream)
        result={k:[]for k in choices}
        turns=[]
        for _ in range(8):
            order=choices.copy();rng.shuffle(order);turns.append(order)
            for k in order:
                q=epoch(*jobs[k],0)
                audit(q,want)
                result[k].append(dict(us=(q['end']-q['begin'])/1e3,last=q['values'][-1][0],
                    detail=[[x[5],x[6],x[4]-x[3],x[9]-x[8],x[10]-x[9]]for x in q['records']]))
        hashes={}
        for k,(data,req,stream)in jobs.items():
            q=epoch(data,req,stream,0,retain=True)
            hashes[k]=q['packed'];assert hashes[k]==expected
            shutdown(stream,data)
        cases[layout]=dict(orders=turns,results=result,hashes=hashes)
    return cases

def resident(f):
    # mincore inspects residency. The copy-on-write mapping is not touched by this code.
    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)as buf:
        vec=(ctypes.c_ubyte*((len(buf)+mmap.PAGESIZE-1)//mmap.PAGESIZE))()
        addr=ctypes.addressof(ctypes.c_char.from_buffer(buf))
        rc=ctypes.CDLL(None,use_errno=True).mincore(ctypes.c_void_p(addr),ctypes.c_size_t(len(buf)),vec)
        if rc:raise OSError(ctypes.get_errno(),'mincore')
        return [int(v&1)for v in vec]
def probe(folder,label):
    f,_=paths(folder,label)
    key=(7,7,11)
    ref=A[box(key)]
    def trial(fp):
        pages0=resident(fp)
        before=psutil.Process().io_counters().read_bytes
        start=now()
        with h5py.File(f,'r',rdcc_nbytes=0)as g:
            a=g['air'];opened=now()
            value=a[box(key)]
            fetched=now()
        stop=now()
        diff=psutil.Process().io_counters().read_bytes-before
        pages1=resident(fp)
        assert np.array_equal(value,ref)
        return dict(before=pages0,after=pages1,read_bytes=diff,
             elapsed=[(v-start)/1000 for v in (opened,fetched,stop)],sha=hash_array(value))
    with f.open('rb')as fp:
        os.fsync(fp.fileno())
        pairs=[]
        for _ in range(13):
            # Only the experiment's own file. Advice is not proof of eviction.
            os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            pairs.append([trial(fp),trial(fp)])
    return dict(page=mmap.PAGESIZE,bytes=f.stat().st_size,rounds=pairs)
def run(folder,seed):
    torch.set_num_threads(1)
    os.sched_setaffinity(0,{pool[0]})
    cold={k:probe(folder,k)for k in layouts}
    return dict(seed=seed,cache=cold,cases=beneath(folder,seed))
if __name__=='__main__':save(sys.argv[3],run(sys.argv[1],int(sys.argv[2])))
