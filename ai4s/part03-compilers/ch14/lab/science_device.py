"""Two legitimate NPU training requests. Capture the first failing stage and full forward/backward inputs."""
from subject import *
from higher import sample,oracle,known,compiled_force,residual,imperative,fit
from extension import setup
from unittest.mock import patch

def test(name,mode,air,compiler):
    t._dynamo.reset()
    z,p=[v.detach().to('npu:0').requires_grad_()for v in sample()]
    task=dict(explicit=known,transformed=compiled_force,small=fit,residual=residual)[name]
    gold=oracle([-1,2],[.5,2],name)
    result=dict(phase='setup',conversions=[])
    orig=compiler._NpuFxCompiler._get_compiled_gm
    def emit(self,gm,inputs,*a,**kw):
        d=dict(description=graph(gm),inputs=list(map(meta,inputs)))
        result['conversions'].append(d)
        r=orig(self,gm,inputs,*a,**kw);d['returned']=True
        return r
    with patch.object(compiler._NpuFxCompiler,'_get_compiled_gm',emit):
        try:
            fn=t.compile(task,backend=air.get_npu_backend(),fullgraph=True,dynamic=False) if mode=='ge'else task
            result['phase']='prepare'
            args=(imperative(z,p),)if name=='small'else (z,p)
            result['phase']='loss'
            y=fn(*args);t.npu.synchronize()
            result['loss']=y.item()
            result['phase']='grad'
            dp,=t.autograd.grad(y,p);t.npu.synchronize()
            result['gradient']=dp.cpu().tolist()
            result['phase']='check'
            t.testing.assert_close(result['loss'],gold['loss'],atol=1e-4,rtol=1e-5)
            t.testing.assert_close(result['gradient'],gold['gradient'],atol=1e-4,rtol=1e-5)
            result['phase']='done'
        except Exception as e:result['error']=error(e)
    return result
def main(path):
    torchair=setup()
    from torchair import npu_fx_compiler as compiler
    out={}
    for k in ('explicit','transformed','small','residual'):
        for mode in ('eager','ge'):
            z=out[k+'-'+mode]=test(k,mode,torchair,compiler)
            print('MIXED',k,mode,z['phase'],z.get('gradient'),z.get('error',{}).get('detail','')[:230].replace('\n',' '),flush=True)
    dump(path,out)
if __name__=='__main__':main(sys.argv[1])
