"""Two iterations of message passing on synthetic directed meshes. A shared channel parameter."""
from fan import *

def layer_data(name,copies,dev,dtype):
    x,dst,dy=make(name,copies,11)
    sender=(dst+1+ t.arange(len(x))%7)%8+8*(dst//8)
    degree=t.tensor(PATTERNS[name],dtype=dtype).repeat(copies).clamp_min(1)[:,None]
    init=dy/4
    parameter=t.linspace(.1,.35,F,dtype=t.float32)
    vals=[x,init,parameter,dy,degree,sender,dst]
    return tuple(a.to(device=dev,dtype=dtype if a.is_floating_point()else t.long) for a in vals)

def step(data,fn,train=False):
    x,u,p,h,degree,sender,dst=data
    if train:
        x,u,p=[a.detach().requires_grad_()for a in (x,u,p)]
    state=u
    for j in range(2):
        a=state.index_select(0,sender)
        b=state.index_select(0,dst)
        msg=t.tanh(x*p+(a-b)*.125)
        agg=fn(msg)
        state=.5*(state+t.tanh(agg/degree))
    if not train:return state
    loss=(state-h).square().mean()*.5
    dx,du,dp=t.autograd.grad(loss,(x,u,p))
    return state,loss,dx,du,dp

def oracle(name,copies):
    p=boundaries(name)
    def loop(v):
        s=v.reshape(copies,E,F)
        return t.stack([s[:,a:b].sum(1)for a,b in zip(p,p[1:])],dim=1).reshape(-1,F)
    a=layer_data(name,copies,'cpu',t.float64)
    ans=step(a,loop,True)
    j=int(ans[-1].abs().argmax())
    def at(delta):
        q=a[2].clone();q[j]+=delta
        o=step((*a[:2],q,*a[3:]),loop)
        return (o-a[3]).square().mean().item()*.5
    slope=(at(1e-5)-at(-1e-5))/2e-5
    assert abs(slope-ans[-1][j].item())<1e-8 and abs(slope)>1e-6
    return ans,[j,ans[-1][j].item(),slope]
def main(root,dev,wait,seed):
    assert dev!='cpu'
    meta=open_fan(sys.argv[3])
    cases={};watch={}
    for c in (1,512):
        for tag in ('even','skew','hot'):
            p=boundaries(tag);a=layer_data(tag,c,dev,t.float32);d=a[-1]
            ref,point=oracle(tag,c)
            w=matrix(tag).to(dev)
            work=dict(scatter=lambda x,d=d,c=c:expanded(x,d,N*c),
                      matrix=lambda x,w=w,c=c:(w@x.view(c,E,F)).reshape(-1,F),
                      page=wrap(Plan(p,5)),fan=options(p,d)['fan'])
            record=cases[f'{tag}_{c}']=dict(input=[digest(q)for q in a],derivative=point,errors={},times={})
            for mode in ('infer','train'):
                js={k:lambda op=op,a=a,mode=mode:step(a,op,mode=='train')for k,op in work.items()}
                for k,fn in js.items():
                    y=fn()
                    if mode=='train':
                        errors=[diff(s,z,2e-5,2e-5)for s,z in zip(y,ref,strict=True)]
                        record['errors'][k]=errors
                    else:diff(y,ref[0],2e-5,2e-5)
                record['times'][mode]=timing(js,wait,seed+c,19)
                if tag=='skew'and c==512 and mode=='train':watch=js
            print('step',tag,c,record['times']['train']['median'],flush=True)
    return dict(library=meta,cases=cases,events=profile(watch,root/'trace',2,seed))
if __name__=='__main__':serial(main)
