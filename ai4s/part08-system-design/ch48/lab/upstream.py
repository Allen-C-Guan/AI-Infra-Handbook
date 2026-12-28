"""Probe the released package without editing it. Keep the isolated annotation probe distinct."""
from kernel import *
from types import FunctionType
import jaxpm, jaxpm.pm as pm, jaxpm.painting as p, jax_cosmo as jc, jaxdecomp as jd
from importlib.metadata import version
def attempt(f):
    try:
        value=f()
        jax.block_until_ready(value)
        return dict(ok=True,shape=str(getattr(value,'shape','function')))
    except Exception as e:
        return dict(ok=False,kind=type(e).__name__,message=str(e)[:280])
def pulse(shape,point):
    x=j.zeros(shape).at[point].set(1.)
    spec=pm.fft3d(x)
    inv=pm.ifft3d(spec)
    other=pm.fft3d(spec)
    return dict(shape=shape,point=point,spectrum=sid(spec),forward_twice=sid(other),
          k=[list(t.shape)for t in pm.fftk(spec)],difference=err(inv,x),
          spectral_error=err(np.fft.fftn(np.array(x)).transpose(1,2,0),spec),
          peak=list(map(int,np.unravel_index(np.abs(other).argmax(),other.shape))),height=float(j.max(j.abs(other))),
          power=float(j.sum(j.abs(spec)**2)))
def released(seed):
    x,v,w,o=initial(4,seed);n=4
    z=j.zeros((n,)*3);ordinary=pm.pm_forces(x,z.shape)
    classroom=compute(x,None,.5,4,0,0)
    hits=dict(pgd=attempt(lambda:pm.pgd_correction(x,z.shape,(.25,.5,1.))),
              neural=attempt(lambda:pm.make_neural_ode_fn(net(),z.shape)))
    # A separate function object with a copy of globals. No edits to the installed module.
    f=pm.make_neural_ode_fn
    test=FunctionType(f.__code__,dict(f.__globals__,Cosmology=jc.Cosmology))
    class Zero:
        @staticmethod
        def apply(theta,k,t):return j.zeros_like(k)
    cosmo=jc.Planck15();a=.5
    def run():
        dx,dv=test(Zero(),z.shape)((x,v),a,cosmo,None)
        scale=1.5*cosmo.Omega_m/(a*a*j.sqrt(jc.background.Esqr(cosmo,a)))
        return dv/scale
    special=attempt(run)
    if special['ok']:
        value=np.asarray(run())
        special.update(dtype=str(value.dtype),max_error=err(value,ordinary),imag=float(abs(value.imag).max()),
           value=value[0].real.tolist(),ordinary=np.asarray(ordinary)[0].tolist())
    params={k:{h:sid(z)for h,z in p0.items()}for k,p0 in w.items()}
    g=j.arange(64,dtype=j.float64).reshape((4,)*3)
    # Public entry reshapes positions to the grid. Feed 64 items, only one of them with nonzero mass.
    coords=x.at[0].set(j.asarray([3.25,1.5,2.75]))
    m=j.zeros(64).at[0].set(1.)
    rho=p.cic_paint(z,coords,m)
    readout=p.cic_read(g,coords)
    vals=[]
    for h in [0,.01,.55,.80]:
        xx=coords[0]+j.array([h,0.,0.])
        def sample(x):return read(g,*neighborhood(x[None,:],n,True))[0]
        index,b=neighborhood(xx[None,:],n,True)
        vals.append(dict(pos=arrays(xx),index=arrays(index[0]),weights=arrays(b[0]),
                         output=float(sample(xx)),grad=arrays(jax.grad(sample)(xx))))
    mt=j.arange(64,dtype=j.float64)/32-1
    rv=p.cic_paint(z,coords,mt)
    collision=p.cic_paint(z,coords.at[1].set(coords[0]),m.at[1].set(2.))
    cic=dict(positions=vals,published=float(readout[0]),mass=float(rho.sum()),collision=err(collision,3*rho),
             left=float(j.vdot(rv,g)),right=float(j.vdot(mt,readout)))
    spec=pm.fft3d(p.cic_paint(z,x))
    k=pm.fftk(spec);ks=j.sqrt(sum((u/j.pi)**2 for u in k))
    def corrected():
        q=spec*pm.invlaplace_kernel(k)*(1+net().apply(w,ks,j.array([a])))
        return j.stack([p.cic_read(pm.ifft3d(-pm.gradient_kernel(k,i)*q),x)for i in range(3)],-1)
    reference=compute(x,w,a,4,1,1)
    gain=net().apply(w,ks,j.array([a]))
    installed={k:version(k)for k in ['jax','jaxlib','jaxdecomp','jaxpm','jax-cosmo','dm-haiku','numpy']}
    def files(mod,names):return {name:sha(Path(mod.__file__).with_name(name).read_bytes())for name in names}
    return dict(installed=installed,seed=seed,params=params,released=hits,annotation_only=special,
        ordinary=err(ordinary,classroom),independent_composition=err(corrected(),reference),
        paths=files(jaxpm,['painting.py','kernels.py','distributed.py','nn.py','pm.py']),
        decomp={k:sha((Path(jd.__file__).parent/k).read_bytes())for k in ['fft.py','_src/jax/fft.py','_src/jax/fftfreq.py']},
        cubic=pulse((4,4,4),(1,0,2)),noncubic=pulse((4,6,8),(1,3,2)),
        cic=cic,filter_at_zero=float(gain[0,0,0]),variation=err(gain,net().apply(w,ks,j.array([a+1/32]))))
if __name__=='__main__':
    q=released(int(sys.argv[1]))
    with open(sys.argv[2],'x')as f:json.dump(q,f,allow_nan=False,indent=1)
    print(q['released'],q['annotation_only'])
