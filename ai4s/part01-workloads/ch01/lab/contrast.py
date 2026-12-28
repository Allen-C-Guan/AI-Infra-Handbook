"""Eligibility checks for two layer rewrites. Independent PyTorch CPU programs."""
from pathlib import Path
import sys,json
import torch
from torch.nn.functional import linear
from torch.profiler import profile,ProfilerActivity
from scenes import make,windows

def direct(x):
    return x.view(8,8,8,8,64).mean(dim=(1,3)).reshape(64,64)

def stats(fn,x):
    with profile(activities=[ProfilerActivity.CPU],profile_memory=True,record_shapes=True) as p:
        y=fn(x)
    ops=[(e.name,e.self_cpu_memory_usage)for e in p.events()]
    return y, dict(clones=sum(k=='aten::clone' for k,_ in ops),
        positive_self_bytes=sum(v for k,v in ops if v>0),events=ops)

def impulse():
    x=torch.zeros(1,4096,64)
    x[0,185,0]=1.
    ref=windows(x)
    assert ref.nonzero().tolist()==[[7,0]] and ref[7,0]==1/64
    # The same 64 x 64 shape but a different reduction.
    bad=x.view(8,8,8,8,64).permute(0,2,1,3,4).reshape(64,64,64).mean(0)
    assert bad.nonzero().tolist()==[[17,0]]
    return [ref.nonzero().tolist(),bad.nonzero().tolist()]

def edge_model(index):
    # Isolate the first affine layer. Dimensions are unrelated to a production checkpoint.
    send,recv=index
    n=4096
    torch.manual_seed(120)
    def leaf(*shape):return torch.randn(*shape,dtype=torch.double,requires_grad=True)
    z,x,w,b=leaf(len(send),8),leaf(n,64),leaf(16,136),leaf(16)
    ref=linear(torch.cat((z,x[send],x[recv]),dim=1),w,b)
    we,ws,wd=w.split((8,64,64),dim=1)
    out=linear(z,we)+linear(x,ws)[send]+linear(x,wd,b)[recv]
    wrong=linear(z,we,b)+linear(x,ws,b)[send]+linear(x,wd,b)[recv]
    torch.testing.assert_close(out,ref,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(wrong-ref,(2*b).expand_as(out),atol=1e-11,rtol=1e-11)
    assert not torch.allclose(wrong,ref)
    g=torch.randn_like(ref)
    def backward(y):return torch.autograd.grad(y,(z,x,w,b),g)
    def delta(a,b):return (a-b).abs().max().item()
    errors=[delta(a,b)for a,b in zip(backward(ref),backward(out))]
    assert max(errors)<1e-9
    return dict(n=n,E=len(send),max_abs=delta(ref,out),bias_error=delta(ref,wrong),
                grad_max=errors,MACs=[len(send)*136*16,(len(send)*8+2*n*64)*16])

def main(out):
    torch.set_num_threads(1)
    win,mesh,_,_=make()
    a,log_a=stats(windows,win.x)
    b,log_b=stats(direct,win.x)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    r=dict(window=dict(base=log_a,direct=log_b,impulse=impulse()),linear=edge_model(mesh.relation))
    assert not out.exists()
    out.write_text(json.dumps(r,indent=2)+'\n')
    print(log_a['clones'],log_b['clones'],r['linear'])
if __name__=='__main__':main(Path(sys.argv[1]))
