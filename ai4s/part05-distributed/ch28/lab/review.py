"""Use both runs at an identical endpoint. This is a project rule, not a distribution model."""
from world import Path,load,critical,st
def once(log):
    runners=[v['start']for v in log['ranks']]
    return {k:st.median(max(z[1]for z in row)for row in zip(*(s['samples'][k]for s in runners)))
                for k in runners[0]['samples']}
def forecast(log,new):
    r=once(log)
    start=r['send']+r['back']
    if new:start+=r['init_move']-r['init_keep']
    delta=r['keep_step']-r['next_step']
    # Budget for the two extra state transfers if per-step work had zero cost.
    return dict(extra=start,per_step=delta,strict_steps=None if delta<=0 else max(1,int(start//delta)+1))
def signed(data,key,baseline,candidate):
    times=critical(data,key)
    old=times[baseline];new=times[candidate]
    diff=[a-b for a,b in zip(new,old,strict=True)]
    return dict(base=st.median(old),candidate=st.median(new),delta=st.median(diff),
                wins=sum(x<0 for x in diff),total=len(diff))
def recommend(runs,steps,new=False,price=.05):
    if len(runs)!=2 or any(str(steps)not in r['ranks'][0]['cases']for r in runs):return 'unmeasured',[]
    if len({tuple(r['ranks'][0]['shape'])for r in runs})!=1:raise ValueError('different layer')
    prefix='new_'if new else ''
    verdicts=[signed(r,str(steps),prefix+'keep',prefix+'move')for r in runs]
    ok=all(v['wins']*3>=v['total']*2 and v['delta'] < -price*v['base']for v in verdicts)
    return ('review' if ok else 'keep'),verdicts
def saved(name):
    return [load(Path(__file__).resolve().parent.parent/'work'/p/(name+'.json'))for p in ('first','second')]
if __name__=='__main__':
    for key in ('device_lease','device_wide'):
        z=saved(key)
        for new in (False,True):
            print(key,new,forecast(z[0],new))
            for k in [1,4,16,64]:print(k,recommend(z,k,new)[0])
