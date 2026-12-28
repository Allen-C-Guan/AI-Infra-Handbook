"""Measure real HDF5 payload reads and Zarr store requests. No inference about disk traffic."""
from field import *
from itertools import product
import io,zarr,h5py,numcodecs
layouts={'slab':(16,24,48),'frame':(1,24,48),'patch':(4,8,12),'middle':(8,12,16)}
requests=[(7,7,11),(7,7,11),(8,7,11),(9,7,11),(8,8,12),(4,8,12)]
def paths(folder,name):
    folder=Path(folder)
    return folder/(name+'.h5'),folder/(name+'.zarr')
def create(folder):
    Path(folder).mkdir()
    for name,ch in layouts.items():
        h,z=paths(folder,name)
        assert all(n%d==0 for n,d in zip(A.shape,ch))
        with h5py.File(h,'x')as f:f.create_dataset('air',data=A,chunks=ch,compression='gzip',compression_opts=1)
        dst=zarr.open(str(z),mode='w-',shape=A.shape,chunks=ch,dtype=A.dtype,compressor=numcodecs.Zlib(level=1))
        dst[:]=A
def touches(k,ch):
    return list(product(*(range(s.start//m,(s.stop-1)//m+1)for s,m in zip(box(k),ch))))
def region(ix,ch):return tuple(slice(i*m,(i+1)*m)for i,m in zip(ix,ch))
def blob(ix):return '.'.join(map(str,ix))
def address(h):
    results={}
    with h5py.File(h,'r')as f:
        d=f['air']
        for j in range(d.id.get_num_chunks()):
            e=d.id.get_chunk_info(j)
            assert not e.filter_mask
            ix=tuple(a//b for a,b in zip(e.chunk_offset,d.chunks))
            results[(e.byte_offset,e.size)]=ix
    return results
class Spy(io.FileIO):
    def readinto(self,buf):
        start=self.tell();n=super().readinto(buf)
        self.record.append((start,n))
        return n
class Store(zarr.DirectoryStore):
    def __getitem__(self,key):
        data=super().__getitem__(key)
        if key[0].isdigit():self.reads.append((key,len(data)))
        return data
class Tap(numcodecs.Zlib):
    def decode(self,buf,out=None):
        result=super().decode(buf,out)
        self.log.append(len(memoryview(result).cast('B')))
        return result
def log_one(k,ch,x,items,other,decoded,blocks):
    actual=[a for a,b in items]
    need=[blob(ix) for ix in touches(k,ch)]
    assert set(actual)<=set(need) and len(set(actual))==len(actual)
    assert all(blocks[a]==b for a,b in items)
    assert np.array_equal(x,A[box(k)])
    raw=int(np.prod(ch))*4
    if decoded is not None:assert decoded==[raw]*len(actual)
    return dict(key=token(k),sha=hash_array(x),use=x.nbytes,need=need,read=actual,
        avoided=[a for a in need if a not in actual],raw=len(actual)*raw,
        compressed=sum(b for _,b in items),other=other,decode_sizes=decoded)
def review(folder,name):
    h,z=paths(folder,name);ch=layouts[name];size=int(np.prod(ch))*4
    loc=address(h)
    sizes={blob(ix):n for (o,n),ix in loc.items()}
    offsets={blob(ix):o for (o,n),ix in loc.items()}
    # Independent verification of every stored payload, outside the read trace.
    encoded={}
    with h.open('rb')as f:
        for (o,n),ix in loc.items():
            f.seek(o)
            chunk=f.read(n)
            raw=A[region(ix,ch)].tobytes()
            zchunk=(z/blob(ix)).read_bytes()
            assert zlib.decompress(chunk)==raw==zlib.decompress(zchunk)
            encoded[blob(ix)]=len(zchunk)
    logs={}
    for capacity in [0,1,9,32]:
        events=[]
        with Spy(h,'r')as reader:
            reader.record=[]
            with h5py.File(reader,'r',rdcc_nbytes=capacity*size,rdcc_nslots=1009,rdcc_w0=.75)as f:
                a=f['air']
                cache=list(a.id.get_access_plist().get_chunk_cache())
                for k in requests:
                    reader.record.clear()
                    out=a[box(k)]
                    items=[(blob(loc[q]),q[1])for q in reader.record if q in loc]
                    other=[q for q in reader.record if q not in loc]
                    # Reject an unrecognised or partial payload read.
                    assert not any(s<o+n and o<s+length for s,length in other for o,n in loc)
                    events.append(log_one(k,ch,out,items,other,None,sizes))
        logs[str(capacity)]=dict(cache=cache,events=events)
    store=Store(str(z));store.reads=[]
    array=zarr.open_array(store,mode='r')
    assert array.compressor.codec_id=='zlib' and array.compressor.level==1
    tap=Tap(level=1);tap.log=[];array._compressor=tap
    events=[]
    for k in requests:
        store.reads.clear();tap.log=[]
        out=array[box(k)]
        events.append(log_one(k,ch,out,store.reads,[],tap.log,encoded))
    for h5,zr in zip(logs['0']['events'],events):
        assert not h5['avoided'] and not zr['avoided'] and h5['sha']==zr['sha']
    return dict(chunks=ch,bytes=size,hdf5_size=sizes,offsets=offsets,zarr_size=encoded,readers=logs,zarr=events)
def build(folder):
    create(folder)
    return dict(versions=[h5py.__version__,h5py.version.hdf5_version,zarr.__version__,numcodecs.__version__],
        layouts={k:review(folder,k)for k in layouts})
if __name__=='__main__':save(sys.argv[2],build(sys.argv[1]))
