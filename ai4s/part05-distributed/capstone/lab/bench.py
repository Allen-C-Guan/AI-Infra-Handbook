"""Full input-to-reader trials. Independent, randomized rounds within each case."""
from layer import *
def agenda():
    base=(128,512,8,5)
    return {
      **{f'last{n}':(Case(*base,n),False) for n in (1,2,4,8)},
      'every4':(Case(*base,4,True),False),
      'cross4':(Case(*base,4,cross=True),False),
      'cross_every':(Case(*base,4,True,True),False),
      'training':(Case(*base,4),True),
      'training_cross':(Case(*base,4,cross=True),True),
      'thin':(Case(128,512,3,5,4),False),
      'tall':(Case(1024,64,8,5,4),False),
      'wide':(Case(64,1024,8,5,4),False),
      'many':(Case(64,1024,8,192,4),False),
      'odd':(Case(131,509,9,5,4),False)}
def options(p):
    cases={k:(k,'compact',True)for k in methods(p)}
    for k in ('stay','stay_gemm','partial'):
        cases[k+'_early']=(k,'compact',False)
        cases[k+'_p2p']=(k,'direct',True)
    return cases

def one(i,p,train,dev,sync,seed,iters,warm):
    data=field(p,seed)
    model=Layer(p,data,i,dev)
    truth=gold(p,exact(p,data,train),i,train)
    jobs={key:(lambda k=k,m=m,z=z:model.run(k,train,m,z))for key,(k,m,z) in options(p).items()}
    ts=clocks(jobs,sync,seed+p.h+p.n*313+p.k,iters,warm)
    checks={key:compare(fn(),truth)for key,fn in jobs.items()}
    return dict(case=p.tags,train=train,account=p.account(),times=ts,
                tables=dict(partial=model.basis.size,full=model.dense.size,mask=model.mask.numel()*4),
                inputs=[stamp(x)for x in (*model.data,model.weight)],checks=checks,
                peak=measure(jobs,sync)if dev!='cpu'else {})
def run(i,n,dev,path,seed,sync):
    selected=agenda()
    test='probe'in sys.argv
    reps=2 if test else (13 if dev!='cpu'else 7)
    cases={}
    for k,(p,training) in selected.items():
        if test and k not in ('last4','cross4','training','thin','odd','many'):continue
        cases[k]=one(i,p,training,dev,sync,seed,reps,1 if test else 3)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
