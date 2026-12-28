"""4 x 4 logical CPU devices. Observe collective types and shapes, not a fabric time."""
import sys,json,hashlib
from pathlib import Path
import jax,jax.numpy as j,numpy as np,jaxdecomp as jd
from jax.sharding import AxisType,NamedSharding,PartitionSpec as P
def sha(buf):return hashlib.sha256(buf).hexdigest()
def trial(shape,out):
    mesh=jax.make_mesh((4,4),('p','q'),axis_types=(AxisType.Auto,)*2)
    jd.config.update('transpose_axis_contiguous',True)
    x=np.zeros(shape,np.float32);x[1,3,2]=1;x[4,5,7]=.25
    a=jax.device_put(x,NamedSharding(mesh,P('p','q')))
    run={}
    def stage(name,fn,q,external=None):
        engine=jax.jit(fn,in_shardings=q.sharding,out_shardings=external).lower(q).compile()
        code=engine.as_text();(out/(name+'.txt')).write_text(code)
        z=engine(q).block_until_ready()
        ops=[s.strip().split(', metadata=')[0]for s in code.splitlines()if ' = 'in s and any(' '+k+'('in s for k in
             ['all-to-all','all-gather','collective-permute','all-reduce','fft','all-to-all-start','all-to-all-done'])]
        run[name]=dict(sha=sha(code.encode()),ops=ops,shape=z.shape,spec=str(z.sharding.spec),
             local=z.addressable_shards[0].data.shape,offsets=[[b.indices(n)[0]for b,n in zip(s.index,z.shape)]for s in z.addressable_shards])
        return z
    def err(a,b):return float(np.abs(np.asarray(a)-b).max())
    def apply(y):
        ks=jd.fftfreq3d(y)
        return j.stack([1j*j.sin(k)*y for k in ks])
    with jax.set_mesh(mesh):
        y=stage('forward',jd.pfft3d,a)
        stack=NamedSharding(mesh,P(None,*tuple(y.sharding.spec)))
        v=stage('frequencies',apply,y,stack)
        def three(v):return j.stack([jd.pifft3d(v[i]).real for i in range(3)])
        def one(v):return jax.vmap(jd.pifft3d)(v).real
        z=stage('three',three,v)
        batch=stage('batch',one,v)
        restored=stage('bring',lambda w:w.transpose(2,0,1),y,a.sharding)
        again=stage('return',lambda w:w.transpose(1,2,0),restored,y.sharding)
    f=np.fft.fftn(x)
    ref=np.stack([.5*(np.roll(x,-1,i)-np.roll(x,1,i))for i in range(3)])
    tests=[err(y,f.transpose(1,2,0)),err(z,ref),err(batch,ref),err(restored,f),err(again,y)]
    print(shape,tests,flush=True)
    assert max(tests)<5e-5
    return dict(shape=shape,errors=tests,stages=run)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    assert len(jax.devices())==16 and all(d.platform=='cpu'for d in jax.devices())
    root=Path(sys.argv[1]);root.mkdir()
    r=dict(script=sha(Path(__file__).read_bytes()),jax=jax.__version__,jd=jd.__version__,cases=[])
    for i,shape in enumerate([(8,12,16),(16,16,16)]):
        sub=root/str(i);sub.mkdir()
        r['cases'].append(trial(shape,sub))
    with open(root/'mesh.json','x')as f:json.dump(r,f,indent=1)
