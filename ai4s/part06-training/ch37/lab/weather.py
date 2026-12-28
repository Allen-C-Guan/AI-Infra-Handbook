"""Two initial times, three forecast leads. Synthetic data, predetermined acceptance rule."""
from extract import *
import math
lat=[-60.,0.,60.]
leads=[6,24,48]
limits=[.5,1.,1.3]
def errors(k):
    # per-checkpoint error scale. Step two has a narrow equatorial error.
    config=[(.90,1.80,2.5),(.40,1.20,1.75),(.42,1.60,.90),
            (.39,.90,1.9),(.40,.85,1.20),(.25,.70,1.)][k]
    def item(t,h,i,j):
        s=config[h]
        if k==2 and h==1 and i!=1:s=0.
        if k==3 and h==2 and t==0:s=0.
        return s*(-1 if j else 1)
    return [[[[item(t,h,i,j)for j in range(2)]for i in range(3)]for h in range(3)]for t in range(2)]
def area(lat):
    bounds=[-90.]+[(a+b)*.5 for a,b in zip(lat,lat[1:])]+[90.]
    return [(math.sin(math.radians(b))-math.sin(math.radians(a)))/2 for a,b in zip(bounds,bounds[1:])]
def evaluate(z,weights,first=False):
    out=[]
    for h in range(3):
        per=[sum(a*sum(v*v for v in row)/len(row)for row,a in zip(t[h],weights,strict=True))for t in z]
        out.append(sum(math.sqrt(q)for q in per)/len(per) if first else math.sqrt(sum(per)/len(per)))
    return out
def science():
    weights=area(lat)
    models=[]
    for i in range(6):
        v=errors(i)
        true=evaluate(v,weights)
        curves=dict(fixed=true,early_root=evaluate(v,weights,True),uniform=evaluate(v,[1/3]*3))
        ok={key:all(a<=b for a,b in zip(values,limits)) for key,values in curves.items()}
        ok['near']=true[0]<=limits[0]
        models.append(dict(index=i,curves=curves,pass_test=ok))
    return dict(lat=lat,weights=weights,leads=leads,limits=limits,models=models)
def queue(target,training,evaluation,workers=1,versions=6):
    need(0<=target<versions and min(workers,training,evaluation)>=1,'invalid configuration')
    # All snapshots follow the same quality sequence. The list shows what would happen without cancellation.
    available=[0]*workers;rows=[]
    for j in range(versions):
        ready=j*training
        w=min(range(workers),key=lambda i:(available[i],i))
        start=max(ready,available[w])
        end=start+evaluation
        available[w]=end
        rows.append(dict(index=j,ready=ready,worker=w,start=start,stop=end,wait=start-ready))
    return dict(service=evaluation,workers=workers,production=training,rows=rows,target=target,delivery=rows[target]['stop'])
def run():
    data=science()
    targets={k:next(r['index']for r in data['models']if r['pass_test'][k])for k in data['models'][0]['pass_test']}
    assert targets==dict(fixed=4,near=1,uniform=2,early_root=3)
    main=targets['fixed']
    cases={'normal':queue(main,12,10),'faster':queue(main,6,10),'more_train':queue(main,3,10),
           'two_eval':queue(main,6,10,2),'less_eval_work':queue(main,6,5),
           'last':queue(5,6,10),'wrong':queue(targets['early_root'],6,10)}
    return dict(data=data,target=targets,cases=cases)
if __name__=='__main__':save(sys.argv[1],run())
