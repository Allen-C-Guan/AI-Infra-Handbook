"""Count CPU Dynamo handoffs, not vendor compiler binaries or accelerator compilations."""
import torch as t
def body(x,d):
    return x*.5+d

def test(trace,mode,declared_dynamic):
    t._dynamo.reset()
    handoffs=[];calls=[]
    def backend(gm,inputs):
        handoffs.append(dict(rows=[list(a.shape)for a in inputs if isinstance(a,t.Tensor)],graph=gm.code))
        return gm.forward
    job=t.compile(body,backend=backend,fullgraph=True,dynamic=declared_dynamic)
    for rep in range(2):
        for r in trace['batches']:
            bs=len(r['plan']);w=r['width']
            e=t.ones((bs,w,128))
            d=t.full((bs,1,1),2.)
            if mode=='constant':
                e=t.ones((2,4,128))
                d=t.full((2,1,1),2.)
            out=job(e,d)
            assert t.equal(out,t.full_like(e,2.5))
            calls.append([rep,list(e.shape),len(handoffs)])
    return dict(mode=mode,dynamic=declared_dynamic,handoffs=handoffs,calls=calls)
def verify(traces):
    return [test(traces[k]['fill'],mode,dynamic) for k,mode,dynamic in [
        ('shape','exact',False),('padded','bucket',False),('shape','constant',False),('shape','exact',True)]]
if __name__=='__main__':
    import sys,json
    from cases import review
    t.set_num_threads(1)
    z=verify(review()['traces'])
    with open(sys.argv[1],'x')as f:json.dump(z,f,indent=1)
    print([(a['mode'],a['dynamic'],len(a['handoffs']))for a in z])
