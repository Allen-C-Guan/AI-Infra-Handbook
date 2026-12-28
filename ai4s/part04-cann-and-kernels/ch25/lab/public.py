"""Public prefix contract; CUDA only on an explicitly selected, suitable device."""
from rows import *
import importlib.metadata as im
import importlib.util
import cuequivariance_torch as api

def public(q,k,v,b,g,lengths=False):
    # B=1, leading batch omitted
    kwargs={'kv_lengths':api.mask_to_kv_lengths(g)} if lengths else {'mask':g}
    return api.triangle_attention(q,k,v,b,scale=q.shape[-1]**(-.5),**kwargs)

def main(root,dev,wait,seed):
    cuda='--cuda'in sys.argv
    z=t.tensor([[1,1,0,0],[1,0,1,0],[0,0,0,0],[1,1,1,1]],dtype=t.bool)
    cases={}
    for row in z:
        name=''.join(str(int(x))for x in row)
        try:l=api.mask_to_kv_lengths(row.view(1,1,1,-1))
        except ValueError as e:cases[name]=dict(reject=str(e))
        else:cases[name]=dict(length=l.item(),output=stamp(l))
    a=example(3,2,32,32,32,'prefix').on(dev,t.float32)
    try:api.triangle_attention(*a[:4],mask=a.keep,kv_lengths=api.mask_to_kv_lengths(a.keep))
    except ValueError as e:exclusive=str(e)
    else:raise AssertionError('two simultaneous encodings')
    results=dict(version=im.version('cuequivariance-torch'),prefix=cases,exclusive=exclusive)
    if not cuda:
        if not importlib.util.find_spec('cuequivariance_ops_torch'):
            try:public(*a[:5])
            except ImportError as e:results['missing']=str(e)
            else:raise AssertionError('missing extension')
        return results
    assert t.cuda.device_count()==1
    results['device']=t.cuda.get_device_name(0)
    for k in ('holes','prefix','empty'):
        a=example(3,2,128,128,32,k).on('cuda:0',t.float16)
        ref=run(explicit,a.on('cpu',t.float64))
        f=lambda *args:public(*args,lengths=(k=='prefix'))
        results[k]=check(run(f,a),ref,.005)
    return results

if __name__=='__main__':serial(main)
