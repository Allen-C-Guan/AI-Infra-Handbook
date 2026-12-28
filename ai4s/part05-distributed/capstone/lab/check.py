"""Before timing any candidate, check orientation, all readers and one actual update."""
from layer import *
def run(i,n,dev,path,seed,sync):
    tests={}
    for label,p in [('first',Case(9,12,3,3,1)),('two',Case(9,12,3,3,2)),('long',Case(9,12,3,3,8)),
                    ('uneven',Case(11,17,7,6,4,cross=True)),('movie',Case(11,17,7,6,4,True,True))]:
        neg=label in ('first','two')
        data=field(p,0 if p.w==12 else seed)
        model=Layer(p,data,i,dev,neg)
        learn=not p.every
        ref=gold(p,exact(p,data,learn),i,learn)
        cases={}
        for name in methods(p):
            for transfer,delay in [('compact',True),('direct',True),('compact',False)]:
                if name.startswith('channel') and (not delay or transfer!='compact'):continue
                q=model.run(name,learn,transfer,delay)
                cases[name+'/'+transfer+('/late'if delay else '/early')]=compare(q,ref)
        bad={}
        if neg:
            for q in ['offset','lag','average','detach']:
                bad[q]=compare(model.run(q,True),ref,False)
            assert bad['offset']['errors'][0]>1e-3
            assert (bad['lag']['errors'][0]<2e-5)==(p.n==1)
            assert bad['average']['errors'][1]>1e-6
            assert bad['detach']['errors'][0]<2e-5 and bad['detach']['errors'][2]>1e-5
        tests[label]=dict(case=p.tags,overview=p.account(),weight=float(p.part(data[2],i).sum()),
            ref=[stamp(z)for z in ref],direction=direction(p,data) if learn else None,
            good=cases,bad=bad)
    return dict(cases=tests)
if __name__=='__main__':trial(run)
