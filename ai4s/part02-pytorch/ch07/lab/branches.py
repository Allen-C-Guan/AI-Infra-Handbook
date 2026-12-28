"""Find the first unused input. Recover its contribution with the same adjoint."""
import json
from pathlib import Path
import sys
import torch
from workload import inputs, trace_request, T

def probe(model,points,cut):
    p=points.detach().clone().requires_grad_(True)
    ux,us=torch.autograd.grad(model(p).sum(),p,create_graph=True)[0].unbind(1)
    uxx=torch.autograd.grad(ux.sum(),p,create_graph=True)[0][:,0]
    r=us-T*(uxx.detach() if cut else uxx)
    loss=r.square().mean()
    # Keep the first graph for the two isolated pullbacks. Do not run this in a memory test.
    a,b=torch.autograd.grad(loss,(us,uxx),allow_unused=True,materialize_grads=False,retain_graph=True)
    torch.testing.assert_close(a,2*r/len(points))
    if cut:
        assert b is None
    else:
        torch.testing.assert_close(b,-T*a)
    def branch(z,v):
        ps=tuple(model.parameters())
        ds=torch.autograd.grad(z,ps,grad_outputs=v,retain_graph=True,allow_unused=True)
        # Fill a truly unused parameter only after preserving the missing-edge observation.
        return torch.cat([(torch.zeros_like(param) if d is None else d).flatten()
                          for d,param in zip(ds,ps)])
    return a,b,branch(us,a),branch(uxx,-T*a)

def main():
    torch.set_num_threads(1)
    model,points=inputs()
    _,good,_=trace_request(model,points)
    _,bad,_=trace_request(model,points,policy='cut')
    a,b,left,right=probe(model,points,False)
    other,missing,remaining,_=probe(model,points,True)
    torch.testing.assert_close(a,other)
    for x,y in [(left+right,good),(left,bad),(remaining,bad),(right,good-bad)]:
        torch.testing.assert_close(x,y,rtol=1e-11,atol=1e-11)
    d=dict(us_example=[a[0].item(),other[0].item()],uxx_example=[b[0].item(),missing],
           error_max_reconstruction=(left+right-good).abs().max().item(),
           error_max_missing_term=(right-(good-bad)).abs().max().item(),
           missing_term_norm=right.norm().item(),reference_norm=good.norm().item(),
           missing_ratio=(right.norm()/good.norm()).item())
    Path(sys.argv[1]).write_text(json.dumps(d,indent=2)+'\n')
    print(d)

if __name__=='__main__':
    main()
