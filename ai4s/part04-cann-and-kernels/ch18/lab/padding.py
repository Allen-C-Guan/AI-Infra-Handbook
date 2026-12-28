"""Does the 37-column contract benefit from changing the internal width?"""
from workload import *
from measure import timing
def run(root,seed):
    dev,wait,about=context(True);root=root.resolve();root.mkdir()
    host=problem('base')
    truth=gold(host)
    x,i,j,w,dy=[a.to(dev) for a in host[:5]]
    pre={f:t.nn.functional.pad(x,(0,f-37))for f in (40,64)}
    def solve(f,mode,x,w):
        src=x if mode=='plain'else pre[f] if mode=='prepared'else t.nn.functional.pad(x,(0,f-37))
        y=aggregate(src,i,j,w)
        return y[:,:37].contiguous()
    variants={'plain':(37,'plain'),'prepared40':(40,'prepared'),'prepared64':(64,'prepared'),
         'end40':(40,'full'),'end64':(64,'full')}
    jobs={k:lambda size=f,r=m:solve(size,r,x,w)for k,(f,m)in variants.items()}
    def check(k,v):
        compare(v,truth[:1])
        assert v.is_contiguous()and v.shape==x.shape
    t1=timing(jobs,wait,check,seed,reps=41)
    xg=x.detach().requires_grad_();wg=w.detach().requires_grad_()
    def train(size,mode):
        y=solve(size,mode,xg,wg)
        return y,*t.autograd.grad(y,(xg,wg),dy)
    training={k:lambda size=f,r=m:train(size,r)for k,(f,m)in variants.items()if m!='prepared'}
    t2=timing(training,wait,lambda k,v:compare(v,truth[:3]),seed+1,reps=41)
    print('PADDING',t1['median'],t2['median'],flush=True)
    save(root/'result.json',dict(about=about,inference=t1,training=t2,prepared_bytes={k:v.numel()*4 for k,v in pre.items()}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
