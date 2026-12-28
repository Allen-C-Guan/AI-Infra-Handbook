"""Run the packaged cuEquivariance frontend and check the actual inner method."""
from field import *
from lesson import invariant_test
import warnings
import importlib.metadata as im
import cuequivariance_torch as cuet

def make(layout,method,dev,dtype):
    ir=[cue.Irreps('O3',s)for s in spec()]
    return cuet.FullyConnectedTensorProduct(*ir,layout=layout,internal_weights=False,
        shared_weights=False,method=method,dtype=dtype,math_dtype=dtype,device=dev)
def what(mod,q):
    seen=[];hs=[]
    def event(name):
        def f(m,x,y):seen.append([name,type(m).__name__])
        return f
    for name,v in mod.named_modules():
        if name in ('f','f.m','transpose_in1','transpose_in2','transpose_out'):hs.append(v.register_forward_hook(event(name)))
    try:mod(*q)
    finally:
        for h in hs:h.remove()
    return dict(outer=mod.method,inner=mod.f.method,cpu_fallback=hasattr(mod.f,'_cpu_fallback'),modules=seen)
def records(dev,dtype,wait,seed):
    t.set_default_dtype(t.float64)
    v={k:im.version(k)for k in ['torch','e3nn','cuequivariance','cuequivariance-torch']}
    p=compile_table();_,sx,sy,sz=p['segments']
    base=native()
    point=system();gold=oracle(point)
    a=samples(p,17);ref=gradients(base,a)
    q=convert(a,dev,dtype)
    perm=[t.tensor(order(shape,'mul','ir'),device=dev)for shape in (sx,sy,sz)]
    rev=t.tensor(order(sz,'ir','mul'),device=dev)
    variants={};jobs={}
    for key,layout,method in [('naive',cue.mul_ir,'naive'),('requested',cue.mul_ir,'fused_tp'),
                              ('ir',cue.ir_mul,'naive')]:
        with warnings.catch_warnings(record=True)as notices:
            warnings.simplefilter('always')
            mod=make(layout,method,dev,dtype)
            if layout==cue.mul_ir:fn=mod;data=q
            else:
                def fn(x,y,w,mod=mod):
                    return mod(x[:,perm[0]],y[:,perm[1]],w)[:,rev]
                data=(q[0][:,perm[0]],q[1][:,perm[1]],q[2])
            meta=what(mod,data)
        meta['warnings']=[str(r.message)[:260]for r in notices][:8]
        actual=meta['inner']=='fused_tp' and not meta['cpu_fallback']
        meta['fused_on_gpu']=bool(dev=='cuda:0'and actual)
        if dev=='cuda:0'and key=='requested' and not actual:
            raise RuntimeError("CUDA fused path was not selected")
        meta['checked']=check_all(gradients(fn,q),ref)
        meta['geometry']=invariant_test(fn,q,1e-5)
        layerfn=lambda a,fn=fn:layer(a,fn)
        meta['mixed']=check_all(request(layerfn,point.on(dev,dtype),'train'),gold)
        variants[key]=meta
        if key!='requested' or actual:jobs[key]=fn
    sizes={}
    for n in (32,2048):
        base_inputs=samples(p,n)
        test=convert(base_inputs,dev,dtype)
        calls={k:lambda f=fn:f(*test)for k,fn in jobs.items()}
        control=base(*base_inputs)
        for f in calls.values():diff(f(),control)
        if dev=='cpu':calls['e3nn']=lambda:base(*test)
        sizes[n]=timing(calls,wait,seed+n,19)
    return dict(versions=v,device=dev,variants=variants,times=sizes)
def main(root,dev,wait,seed):
    if '--cuda'in sys.argv:
        assert t.cuda.device_count()==1
        return records('cuda:0',t.float32,t.cuda.synchronize,seed)
    return records('cpu',t.float64,wait,seed)
if __name__=='__main__':serial(main)
