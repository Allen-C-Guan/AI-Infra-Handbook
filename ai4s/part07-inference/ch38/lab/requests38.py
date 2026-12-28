"""Examples of different request contracts, with explicit traces and independent checks."""
import torch as t
def plain(x):return x.detach().cpu().tolist()
def block(x,d):
    # Two ordered pieces of work. Only their joint result has a new lead time.
    return x*.5+d
def forecast(dev):
    raw=t.full((2,1),8.,device=dev)
    delta=t.tensor([[1.],[-1.]],device=dev)
    history=[];book={};committed={}
    x=raw
    for lead in [12,24]:
        trial=x*.5
        history.append(['internal',lead-12,plain(trial[:,0])])
        x=trial+delta
        committed[lead]=x
        history.append(['advance',lead,plain(x[:,0])])
    for member,lead in [(0,12),(0,24),(1,24),(1,24),(1,12)]:
        book[member,lead]=committed[lead][member,0].item()
        history.append(['ack',member,lead,len(book),len(book)==4])
    assert len(book)==4 and all(book[m,l]==(8*.5**(l//12)+2*(1-.5**(l//12))*(1-2*m)) for m,l in book)
    # Return a final field for two requests with identical input and different model versions.
    def end(d):return block(block(raw,d),d)
    a,b=end(delta),end(2*delta)
    bank={tuple(raw.shape):a}
    bad=bank[tuple(raw.shape)]
    assert not t.equal(bad,b) and bad.mean().item()==b.mean().item()
    return dict(events=history,correct=plain(b[:,0]),wrong=plain(bad[:,0]),mean=b.mean().item(),
                max_error=(b-bad).abs().max().item())
def mesh(dev):
    frames=[]
    for name,shift in [('sparse',[1]),('rotated',[3]),('dense',[1,2,3])]:
        x=t.arange(8,dtype=t.float32,device=dev).reshape(4,2)
        pairs=[(u,(u+s)%4)for u in range(4)for s in shift]
        ends=t.tensor(pairs,dtype=t.long,device=dev).T.contiguous()
        messages=x.index_select(0,ends[0])
        y=t.zeros_like(x)
        y.index_add_(0,ends[1],messages)
        live=[q.numel()*q.element_size()for q in (x,ends,messages,y)]
        oracle=[[sum(u*2+k for u,v in pairs if v==i)for k in range(2)]for i in range(4)]
        assert plain(y)==oracle
        frames.append(dict(version=name,pairs=pairs,output=plain(y),at_reduce=live,accept192=sum(live)<=192))
    assert frames[0]['output']!=frames[1]['output']
    return frames

def force(dev):
    def potential(x,k):return (x[1:]-x[:-1]).square().sum()*(.5*k)
    cases={}
    for name in ['energy','off','inner','local','normal']:
        with t.inference_mode(name!='normal'):
            raw=t.tensor([0.,1.,3.],device=dev)
            k=t.tensor(2.,device=dev)
            with t.inference_mode(False)if name=='local'else t.enable_grad()if name=='inner'else t.set_grad_enabled(name=='normal'):
                x=raw.clone().requires_grad_(name!='energy')
                w=k.clone()
                e=potential(x,w)
                out=None;failure=None
                if name!='energy':
                    try:out=-t.autograd.grad(e,x)[0]
                    except RuntimeError as exc:
                        if e.requires_grad or 'does not require grad'not in str(exc):raise
                        failure='no grad_fn'
                cases[name]=dict(grad=t.is_grad_enabled(),inference=t.is_inference_mode_enabled(),
                    fresh=x.is_inference(),weight=w.requires_grad,energy=e.item(),node=type(e.grad_fn).__name__ if e.grad_fn else None,
                    output=plain(out)if out is not None else None,failure=failure)
    assert {r['energy'] for r in cases.values()}=={5}
    assert cases['inner']['grad'] and cases['inner']['inference'] and cases['inner']['failure']
    assert cases['off']['failure']and cases['energy']['output']is None
    assert cases['local']['output']==cases['normal']['output']==[2,2,-4]
    return cases

def attempts():
    # The error ratios are supplied test data. This is a protocol replay, not an ODE solver.
    clock=0;value=8;frames=[]
    for h,ratio in [(2,1.8),(1,.6),(1,.8)]:
        before=(clock,value)
        candidate=value-h
        if ratio<=1:clock,value=clock+h,candidate
        frames.append([*before,h,ratio,candidate,clock,value])
    return frames
def three(dev):
    return dict(weather=forecast(dev),mesh=mesh(dev),force=force(dev),attempts=attempts())
