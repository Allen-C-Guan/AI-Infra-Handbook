"""CPU entry for a fixed pair model. Validate each new host request before the compiled callable."""
from transform import *
def service(policy,limit,compile_target=None,trace=None,eager=False):
    log=trace if trace is not None else []
    kernel={'pairs':pairs,'rows':rows,'grid':grid}[policy] if eager else make(log,policy,target=compile_target,validated=True,limit=limit)
    def submit(x,y,a,b,c,i,j):
        # Pure CPU example. The application owns the data during the call.
        if any(not isinstance(v,t.Tensor)or v.device.type!='cpu' for v in (x,y,a,b,c,i,j)):
            raise TypeError('host inputs only')
        if any(v.ndim!=2 for v in (x,y,a,b)) or c.ndim!=0 or x.shape[1]!=a.shape[0] or y.shape[1]!=b.shape[0] or a.shape[1]!=b.shape[1]:
            raise ValueError('dimensions')
        if any(v.dtype!=t.float32 or not bool(t.isfinite(v).all()) for v in (x,y,a,b,c)):
            raise ValueError('finite FP32 only')
        if t.is_autocast_enabled('cpu'):raise ValueError('no autocast')
        # Validate copies so later edits to caller-owned ID columns cannot change backward.
        left,right=i.clone(),j.clone()
        validate(len(x),len(y),left,right)
        if eager and policy=='grid' and len(x)*len(y)*4>limit:
            return pairs(x,y,a,b,c,left,right)
        return kernel(x,y,a,b,c,left,right)
    return submit
def cases():
    z={}
    for cap in (4096,4095):
        t._dynamo.reset()
        log=[]
        f=service('grid',cap,trace=log)
        results=[]
        for mode in ('mixed','reverse'):
            info,host,up,truth=shape_case(8,128,256,mode)
            xs=ready(host,True)
            v=f(*xs)
            xs[-1][0]=128 # after submit: backward must still see the original request
            numbers=compare((v,*t.autograd.grad(v,xs[:5],up)),truth)
            calls=len(log)
            try:f(*xs)
            except ValueError as exc:why=str(exc)
            else:raise AssertionError('bad coordinate accepted')
            assert len(log)==calls
            results.append(dict(mode=mode,returned=brief(v),errors=numbers,refused=why,graphs=calls))
        z[str(cap)]=dict(log=log,requests=results)
    return z
if __name__=='__main__':save(sys.argv[1],cases())
