"""Freeze the actual user's scalar rather than opcheck's internal test loss."""
from pathlib import Path
import json,sys,torch
from testing import sample
from rows import correct,double,cut

def trial():
    torch.set_num_threads(1)
    x,p,_,_=sample()
    x=x.detach()
    def compare(op):
        def objective(a,x,p):
            return op(a*x,p).square().sum()/2
        compiled=torch.compile(objective,fullgraph=True,backend='aot_eager')
        def one(fn):
            a=x.new_tensor(1.,requires_grad=True)
            loss=fn(a,x,p)
            gradient,=torch.autograd.grad(loss,a)
            return dict(loss=loss.item(),parameter=gradient.item(),next=(a-gradient*.01).item(),
                        backward=type(loss.grad_fn).__name__)
        h=2.**-10
        with torch.no_grad():
            ref=(objective(1+h,x,p)-objective(1-h,x,p))/(2*h)
        return dict(eager=one(objective),aot_eager=one(compiled),forward_fd=ref.item())
    return {name:compare(fn) for name,fn in [('good',correct),('twice',double),('stop',cut)]}

if __name__=='__main__':
    data=trial()
    with Path(sys.argv[1]).open('x')as f:json.dump(data,f,indent=1)
    print(data['twice'])
