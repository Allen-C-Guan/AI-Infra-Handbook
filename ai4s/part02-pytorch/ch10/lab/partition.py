"""Pin the forward/backward boundary of an AOT program; never run invalid offsets in a raw backend."""
import torch as t,sys,json
from pathlib import Path
from torch._functorch.aot_autograd import aot_function
from torch._functorch.partitioners import min_cut_rematerialization_partition,default_partition
from functorch.compile import make_boxed_func
from testing import sample
import rows

def graphs(fn,mode='default'):
    traces={};order=[]
    def compiler(name):
        def collect(gm,args):
            traces[name]=dict(code=gm.code,nodes=[str(v.target)for v in gm.graph.nodes if v.op=='call_function'])
            class Logger(t.fx.Interpreter):
                def call_function(self,target,args,kwargs):
                    order.append([name,str(target)])
                    return super().call_function(target,args,kwargs)
            return make_boxed_func(Logger(gm).run)
        return collect
    def loss(x,p):
        y=fn(x,p)
        return y.square().sum()/2
    def inspect_joint(joint,example_inputs,*,num_fwd_outputs,**kwargs):
        traces['joint']=dict(code=joint.code,nodes=[str(v.target)for v in joint.graph.nodes if v.op=='call_function'])
        split=default_partition if mode=='default'else min_cut_rematerialization_partition
        return split(joint,example_inputs,num_fwd_outputs=num_fwd_outputs,**kwargs)
    call=aot_function(loss,fw_compiler=compiler('fw'),bw_compiler=compiler('bw'),partition_fn=inspect_joint)
    x,p,_,_=sample()
    y=call(x,p);dx,=t.autograd.grad(y,x)
    traces.update(value=float(y.detach()),gradient=dx.tolist(),log=order.copy())
    if fn is rows.correct:
        # Offset by one. The adjacent differences remain [1,0,2,0], safe for repeats.
        # The real checked operator rejects before indexing. No invalid ranges reach segment_reduce.
        order.clear()
        try:call(x,p+1)
        except (ValueError,RuntimeError)as err:
            traces['invalid']=dict(error=str(err).splitlines()[0],log=order.copy())
        else:raise AssertionError
    return traces
def main(out):
    t.set_num_threads(1)
    info={}
    for mode in ['default','cut']:
        for name,fn in [('custom',rows.correct),('double',rows.double),('native',rows.native),('combo',rows.composite)]:
            r=graphs(fn,mode)
            info[mode+'_'+name]=r
            print(mode,name,r['fw']['nodes'],r['bw']['nodes'],r.get('invalid'),flush=True)
    with out.open('x')as f:json.dump(info,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
