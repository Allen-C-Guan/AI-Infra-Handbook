"""Admit on an explicit budget and (optionally) a previously observed exact signature."""
from advisor import *
from collections import OrderedDict
def signature(q,grad,about):
    x,a,w=q
    if any(v.dtype!=t.float32 for v in q) or not (a.is_contiguous()and w.is_contiguous()):
        raise ValueError("fixed demonstration requires plain FP32 weights")
    b,k,i,r,o=dims_of(q)
    if x.is_contiguous():fmt='row'
    elif x.stride()==(k*i,1,k):fmt='inter'
    else:raise ValueError("unmeasured stride")
    return (tuple(sorted((k,str(v))for k,v in about.items())),
            tuple((tuple(v.shape),tuple(v.stride()),v.storage_offset(),str(v.dtype),str(v.device))for v in q),grad,fmt)
def admit(sig,coeff,observed,work_cap=None,save_cap=None,peak_cap=None):
    _,meta,grad,fmt=sig
    dims=(*meta[0][0],meta[1][0][1],meta[2][0][1])
    decision=choose(dims,fmt,grad,coeff,work_cap,save_cap)
    for r in decision['rows']:
        high=observed.get(sig,{}).get(r['method'])
        r['observed']=high
        if peak_cap is not None:
            if high is None:r['reject'].append('unobserved')
            elif high>peak_cap:r['reject'].append('observed_peak')
    ranked=sorted([r for r in decision['rows']if not r['reject']],key=lambda r:r['estimate_us'])
    close=[r for r in ranked if r['estimate_us']<=ranked[0]['estimate_us']*1.05 and r['form']=='flat']
    decision['choose']=(close or ranked or [None])[0]
    return decision

class Dispatch:
    # Local immutable calibration & budget epoch. Invalidate if observations/configuration change.
    def __init__(self,about,coeff,peaks,capacity=8):
        self.about=about;self.coeff=coeff;self.peaks=peaks
        self.cache=OrderedDict();self.capacity=capacity
    def get(self,q,grad,work=None,saved=None,peak=None):
        sig=signature(q,grad,self.about)
        k=(sig,work,saved,peak)
        if k not in self.cache:
            c=self.coeff['train'if grad else 'infer']
            z=admit(sig,c,self.peaks,work,saved,peak)['choose']
            if self.capacity==0:return z
            if len(self.cache)==self.capacity:self.cache.popitem(last=False)
            self.cache[k]=z
        self.cache.move_to_end(k)
        return self.cache[k]
    def run(self,q,grad,work=None,saved=None,peak=None):
        z=self.get(q,grad,work,saved,peak)
        if z is None:raise MemoryError("No admitted route. Re-plan outside this request.")
        fn=routes[z['method']]
        return train(fn,q) if grad else fn(*q)
def main(root,device,wait,seed,about,prices):
    assert prices['about']==about
    coeff=prices['coeff'];obs={};records={}
    q=move(make(tie),device);sig=signature(q,True,about)
    # Only exact shapes, strides, offsets and the same build. The peak is not an upper bound.
    if device!='cpu':
        obs[sig]={k:z['train_peak'][0]for k,z in prices['test'][key(tie,'inter')]['storage'].items()}
    jobs=Dispatch(about,coeff,obs);bare=Dispatch(about,coeff,obs,0)
    for tag,s,p in [('saved',20000,None),('both',20000,17050000),('larger',60000,17050000),
                     ('unknown',70000,17050000)]:
        a=move(make(tie,'row'),device)if tag=='unknown'else q
        v=signature(a,True,about)
        decision=admit(v,coeff['train'],obs,100000,s,p)
        out=jobs.get(a,True,100000,s,p)
        assert out==decision['choose']
        if out is not None:errors(jobs.run(a,True,100000,s,p),reference(a))
        else:
            try:jobs.run(a,True,100000,s,p)
            except MemoryError:pass
            else:raise AssertionError('ran a rejected method')
        records[tag]=decision
    cases={}
    for label,dims in [('tiny',(1,3,8,5,7)),('main',principal),('wide',(8,384,96,12,80))]:
        cpu=make(dims);a=move(cpu,device);ref=reference(cpu)
        selected=jobs.get(a,False)
        direct=routes[selected['method']]
        tasks={'static':lambda:direct(*a),'memo':lambda:jobs.run(a,False),
               'replan':lambda:bare.run(a,False),'easy':lambda:flat_left(*a)}
        for fn in tasks.values():diff(fn(),ref[0])
        t1=timing(tasks,wait,seed,31)
        t2=timing({'choose':lambda:bare.get(a,False),'memo':lambda:jobs.get(a,False)},lambda:None,seed+30,31)
        cases[label]=dict(dims=dims,selected=selected,times=t1,host=t2)
    return dict(cases=cases,admission=records,locked=prices['locked'])
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();root.mkdir()
    seed=int(sys.argv[2]);dev,wait,about=setup('--npu'in sys.argv)
    measurements=load(sys.argv[3])
    save(root/'result.json',dict(about=about,seed=seed,**main(root,dev,wait,seed,about,measurements)))
