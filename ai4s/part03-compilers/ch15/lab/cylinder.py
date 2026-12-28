"""Extract static graph sizes from public MeshGraphNets valid.tfrecord, without TensorFlow."""
import sys,json,hashlib,base64,struct
from pathlib import Path
import numpy as np
def varint(buf,pos):
    value=0
    for shift in range(0,64,7):
        v=buf[pos];pos+=1
        value|=(v&127)<<shift
        if v<128:return value,pos
    raise ValueError("bad varint")
def fields(buf):
    p=0
    while p<len(buf):
        tag,p=varint(buf,p)
        if tag&7!=2 or tag>>3<=0:raise ValueError('expected only length-delimited fields')
        n,p=varint(buf,p)
        if p+n>len(buf):raise ValueError('truncated data')
        yield tag>>3,buf[p:p+n]
        p+=n
def first(buf):
    ((tag,v),)=fields(buf)
    if tag!=1:raise ValueError('unexpected field')
    return v
def parse(x):
    # Example.features -> feature map -> Feature.bytes_list -> single bytes
    out={}
    for k,entry in fields(first(memoryview(x))):
        d=dict(fields(entry))
        assert k==1 and set(d)=={1,2}
        out[bytes(d[1]).decode()]=first(first(d[2]))
    return out
def frames(path):
    with Path(path).open('rb')as f:
        while True:
            prefix=f.read(12)
            if not prefix:return
            size,=struct.unpack('<Q',prefix[:8])
            assert 0<size<128*1024*1024
            content=f.read(size)
            if len(content)<size or len(f.read(4))!=4:raise EOFError
            yield parse(content)
def mesh(d):
    pos=np.frombuffer(d['mesh_pos'],'<f4').reshape(-1,2)
    faces=np.frombuffer(d['cells'],'<i4').reshape(-1,3)
    n=len(pos)
    assert faces.min()>=0 and faces.max()<n and np.isfinite(pos).all()
    assert len(d['node_type'])==n*4 and len(d['velocity'])==n*8*600 and len(d['pressure'])==n*4*600
    pairs=np.concatenate([faces[:,:2],faces[:,1:],faces[:,[2,0]]],axis=0)
    lo,hi=pairs.min(1),pairs.max(1)
    _,keep=np.unique(hi.astype('int64')*n+lo,return_index=True)
    keep.sort()
    src=np.r_[hi[keep],lo[keep]]
    dst=np.r_[lo[keep],hi[keep]]
    assert np.all(src!=dst) and len(src)==len(dst) and np.all(np.bincount(dst,minlength=n)>0)
    return pos,faces,src,dst
def record(i,d):
    pos,tri,u,v=mesh(d)
    n=len(pos);e=len(u)
    return dict(record=i,nodes=n,triangles=len(tri),edges=e,frames=600,
        degree=np.bincount(np.bincount(v,minlength=n)).tolist(),
        faces_sha=hashlib.sha256(tri.tobytes()).hexdigest(),pos_sha=hashlib.sha256(pos.tobytes()).hexdigest(),
        edge_sha=hashlib.sha256(np.stack([u,v]).tobytes()).hexdigest())
def summary(file,out):
    with file.open('rb')as f:
        h=base64.b64encode(hashlib.file_digest(f,'md5').digest()).decode()
    assert h=='Ci9fWREtaut/tC75dNrKTQ==' and file.stat().st_size==1363987289
    with file.open('rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    data=[record(i,d)for i,d in enumerate(frames(file))]
    assert len(data)==100
    for row in data:
        assert sum(row['degree'])==row['nodes'] and sum(j*v for j,v in enumerate(row['degree']))==row['edges']
    with out.open('x')as f:json.dump(dict(sha256=sha,md5_base64=h,records=data),f,indent=1)
    print(sha,len(data),len({(q['nodes'],q['edges'])for q in data}))
if __name__=='__main__':summary(*map(Path,sys.argv[1:]))
