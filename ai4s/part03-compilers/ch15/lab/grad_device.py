"""Use only checked real endpoints. All padded endpoints are sanitized inside the graph."""
from specimen import *
from observe import toy
from device import setup
def main(src,dest):
    air,ext=setup()
    data=[(toy(n,e),(8,12))for n,e in [(0,0),(1,0),(1,1),(4,3),(8,12)]]
    data+=[(x,capacity(len(x[0]),len(x[1])))for x in inputs(src,3)]
    z={}
    for mode in ('eager','compiled'):
        t._dynamo.reset()
        records=[]
        backend=air.get_npu_backend()
        def compile(gm,examples):
            records.append(graph(gm))
            return backend(gm,examples)
        fn=padded if mode=='eager'else t.compile(padded,backend=compile,fullgraph=True,dynamic=False)
        r=z[mode]=dict(graphs=records,cases=[])
        for args,cap in data:
            validate(*args)
            y,w,dx=reference(args)
            p,i,j,m=pack(*args,cap)
            p,i,j,m=[v.to('npu:0')for v in (p,i,j,m)]
            p.requires_grad_()
            n=len(y)
            weights=t.cat([w,w.new_full((len(p)-n,1),5.)]).to('npu:0')
            case=dict(n=n,e=int(m.sum().item()),cap=cap,stage='forward')
            r['cases'].append(case)
            try:
                v=fn(p,i,j,m)
                t.npu.synchronize();case['stage']='backward'
                g,=t.autograd.grad(v,p,weights);t.npu.synchronize()
                case['stage']='readback'
                v,g=v.cpu(),g.cpu()
                case.update(diff=compatible(v[:n],y),gdiff=compatible(g[:n],dx),pad=int(v[n:].count_nonzero()),pad_grad=int(g[n:].count_nonzero()))
                assert not case['pad']and not case['pad_grad']
                case['stage']='done'
            except Exception as e:
                case.update(error=type(e).__name__,detail=str(e)[:600])
                break
        print('GRAD',mode,len(records),len(r['cases']),r['cases'][-1],flush=True)
    dump(dest,z)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
