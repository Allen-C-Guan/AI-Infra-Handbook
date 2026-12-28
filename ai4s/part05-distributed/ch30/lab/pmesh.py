"""One process with four logical CPU devices. Compare eager boundaries of compiled pieces."""
from layout import *
import jax,jax.numpy as jnp,numpy as np,jaxdecomp as jd
from jax.sharding import AxisType,NamedSharding,PartitionSpec as P
import hashlib,sys
def sig(a):
    return dict(shape=list(a.shape),spec=str(a.sharding.spec),
        ranges=[dict(device=s.device.id,box=[list(u.indices(v))[:2] for u,v in zip(s.index,a.shape)])
                for s in a.addressable_shards])

def trial(folder,flag):
    assert len(jax.devices())==4 and all(p.platform=='cpu'for p in jax.devices())
    jd.config.update('transpose_axis_contiguous',flag)
    mesh=jax.make_mesh((2,2),axis_names=('x','y'),axis_types=(AxisType.Auto,AxisType.Auto))
    x=np.zeros((4,6,8),np.float32);x[1,4,3]=1
    a=jax.device_put(x,NamedSharding(mesh,P('x','y')))
    perm=(1,2,0) if flag else (0,1,2)
    inv=tuple(perm.index(i)for i in range(3))
    hlos={}
    def stage(name,fn,value,target=None):
        obj=jax.jit(fn,in_shardings=value.sharding,out_shardings=target).lower(value).compile()
        text=obj.as_text()
        (folder/(name+'.txt')).write_text(text)
        calls=[line.strip()for line in text.splitlines()if ' = ' in line and any(
            (' '+k+'(')in line for k in ('all-to-all','all-gather','collective-permute','all-reduce','fft'))]
        hlos[name]=dict(code=hashlib.sha256(text.encode()).hexdigest(),calls=calls)
        return obj(value).block_until_ready()
    def mean(q,i):
        shape=[1]*3;shape[i]=q.shape[i]
        return q*(jnp.arange(q.shape[i])==0).reshape(shape)
    ref=np.fft.fftn(x)
    avg=x.mean(axis=1,keepdims=True)
    with jax.set_mesh(mesh):
        y=stage('fft',jd.pfft3d,a)
        z=stage('inverse',jd.pifft3d,y)
        local=stage('consume',lambda q:mean(q,inv[1]),y,y.sharding)
        direct=stage('direct',jd.pifft3d,local)
        # Make the request for the original distribution a visible caller boundary.
        brought=stage('bring',lambda q:q.transpose(inv),y,a.sharding)
        tmp=stage('plain',lambda q:mean(q,1),brought,a.sharding)
        again=stage('resume',lambda q:q.transpose(perm),tmp,y.sharding)
        via=stage('via',jd.pifft3d,again)
        bad=stage('old_axis',lambda q:mean(q,1),y,y.sharding)
        wrong=stage('misread',jd.pifft3d,bad)
    def gap(v,tgt):return float(np.max(np.abs(np.asarray(v)-tgt)))
    errors=dict(fft=gap(y,ref.transpose(perm)),inverse=gap(z,x),brought=gap(brought,ref),
        direct=gap(direct,avg),via=gap(via,avg),old=gap(wrong,avg))
    assert max(v for k,v in errors.items()if k!='old')<1e-5
    assert (errors['old']>0.1)==flag
    file=Path(jd.__file__).parent
    stamps={k:hashlib.sha256((file/k).read_bytes()).hexdigest() for k in ('fft.py','_src/jax/fft.py','_src/pencil_utils.py')}
    return dict(version=jd.__version__,jax=jax.__version__,sources=stamps,axis_contiguous=flag,
        inputs=sig(a),output=sig(y),restored=sig(z),canonical=sig(brought),errors=errors,hlo=hlos)
if __name__=='__main__':
    folder=Path(sys.argv[1]);folder.mkdir()
    dump(folder/'result.json',trial(folder,bool(int(sys.argv[2]))))
