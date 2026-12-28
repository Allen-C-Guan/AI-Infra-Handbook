"""Host assembly of the 95 real policy input images. Only in-memory gather is timed."""
from pathlib import Path
import hashlib,random,statistics,time,sys,json,gc
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/series'
D=ROOT/'data/rlinf/probe'
OUT=S/'L19-gather.json'


def meta():
    return [json.loads((S/f'libero/member{i}.json').read_text()) for i in range(8)]


def main():
    import numpy as np
    x=meta()
    data={}
    records=[]
    for i,ep in enumerate(x):
        with np.load(D/f'obs{i}.npz') as arrays:
            z=arrays['image']
        for j,b in enumerate(ep['blocks']):
            key=(i,j)
            records.append((key,b['m'],tuple(sum(b['ids'],[]))))
            data[key]=z[j]
    rng=random.Random(2112)
    ids=list(range(len(records)))
    rng.shuffle(ids)
    arrival=[records[i] for i in ids]
    original={key:i for i,(key,*_) in enumerate(records)}
    shape=(len(records),256,256,3)

    def path(mode):
        if mode=='double':
            raw=np.stack([data[k] for k,_,_ in arrival])
            order=np.argsort([original[k] for k,_,_ in arrival])
            return raw[order]
        if mode=='sorted':
            return np.stack([data[k] for k,_,_ in sorted(arrival,key=lambda r:original[r[0]])])
        buf=np.empty(shape,dtype=np.uint8)
        for k,_,_ in arrival:
            buf[original[k]]=data[k]
        return buf
    ref=np.stack([data[k] for k,_,_ in records])
    assert not np.array_equal(ref,np.stack([data[k] for k,_,_ in arrival]))
    assert sorted(arrival)==records and sum(x[1] for x in records)==729
    hist={m:[] for m in ('double','sorted','slot')}
    for mode in hist:
        assert np.array_equal(path(mode),ref)
    for rep in range(-3,25):
        modes=list(hist)
        rng.shuffle(modes)
        for mode in modes:
            t=time.perf_counter_ns()
            o=path(mode)
            dt=(time.perf_counter_ns()-t)/1e6
            assert np.array_equal(o,ref)
            if rep>=0:hist[mode].append(dt)
            del o
    return dict(measurement="CPU NumPy / hot image input / 95 blocks",numpy=np.__version__,shape=shape,
                bytes=ref.nbytes,sha256=hashlib.sha256(ref.tobytes()).hexdigest(),raw_ms=hist)


if __name__=='__main__':
    frozen='--records' in sys.argv
    result=json.loads(OUT.read_text()) if frozen else main()
    assert result['bytes']==95*256*256*3
    for name,v in result['raw_ms'].items():
        assert len(v)==25
        print(name,min(v),statistics.median(v),max(v))
    if not frozen: OUT.write_text(json.dumps(result,indent=2)+'\n')
