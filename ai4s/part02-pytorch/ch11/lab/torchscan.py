"""A laboratory probe of a prototype. Keep both successful and failed gradients."""
import sys,torch as t
from torch._higher_order_ops.scan import scan
from oracle import suite,write
from eager import step,frames,inputs

def explicit(x,w):
    def update(state,a):
        y=step(state,a)
        return y,y.clone()
    return scan(update,x,w)
def closed(x,a,n):
    def update(state,_):
        y=step(state,a)
        return y,y.clone()
    return scan(update,x,x.new_zeros(n))
def case(q,initial,kind):
    x,w=inputs(q,initial)
    a=w if kind=='sequence' else x.new_tensor(.25,requires_grad=True)
    def run():
        if kind=='sequence':return explicit(x,w)
        if kind=='expand':return explicit(x,a.expand(len(w)))
        if kind=='closure':return closed(x,a,len(w))
        out=frames(x,w)
        return out[-1],out
    def one(trace):
        # Read the actual context of the returned autograd function below.
        y,f=run()
        d=dict(y=y.tolist(),frames=f.tolist(),node=type(y.grad_fn).__name__)
        if trace:
            impl=y.grad_fn._scan_impl
            part=impl.hop_partitioned_graph
            d['forward']=part.fw_gm.code
            d['backward']=part.bw_gm.code
            d['bw_ops']=[str(k.target)for k in part.bw_gm.graph.nodes if k.op=='call_function']
        inp=w if kind=='python' else a
        d['grad']=t.autograd.grad(y[2],inp,retain_graph=True)[0].tolist()
        d['via_frames']=t.autograd.grad(f[-1,2],inp,retain_graph=True)[0].tolist()
        if initial:d['dx']=t.autograd.grad(y[2],x)[0].tolist()
        return d
    return one(kind!='python')
def main(dest):
    t.set_num_threads(1)
    data={}
    for k,q in suite().items():
        data[k]={}
        for flag in (False,True):
            for mode in (('python','sequence') if k=='split' else ('python','sequence','expand','closure')):
                z=case(q,flag,mode)
                assert z['frames']==q['frames']
                data[k][mode+str(int(flag))]=z
                print(k,flag,mode,z['grad'],flush=True)
    write(dest,data)
if __name__=='__main__':main(sys.argv[1])
