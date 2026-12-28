"""The recorded order is authoritative. Only whole process observations are resampled."""
from pathlib import Path
import json,itertools,statistics as st,sys
here=Path(__file__).resolve().parent
plan=json.loads((here/'plan.json').read_text())
arms=plan['arms'];groups=plan['groups']

def flatten(log):
    return [item for row in log['rounds'] for item in row]
def unit(log):
    flat=flatten(log)
    assert len(log['rounds'])==plan['rounds']
    assert all(sorted((r['group'],r['arm'])for r in row)==sorted(itertools.product(groups,arms))for row in log['rounds'])
    assert all(r['ok']and r['answer']==log['inputs'][r['group']]['answer']for r in flat)
    return {k:[st.median(r['us']for r in flat if r['group']==g and r['arm']==k)for g in groups]for k in arms}
def mean(blocks,arm):
    return [st.mean(q[arm][i]for q in blocks)for i in range(2)]
def total(t,p=plan['mix'][0]):return t[0]*p+t[1]*(1-p)
def gain(t0,t1):return 1-t1/t0
def quantile(seq,p):
    a=sorted(seq)
    x=p*(len(a)-1);i=int(x)
    return a[i]+(x-i)*(a[min(i+1,len(a)-1)]-a[i])
def select(blocks):
    return [min(keys,key=lambda k:total(mean(blocks,k)))for keys in (['batch','batch_roll'],['cache','cache_roll'])]
def compare(blocks,a,b):
    x=mean(blocks,a);y=mean(blocks,b)
    saving=gain(total(x),total(y))
    dynamic=gain(x[1],y[1])
    ids=range(len(blocks))
    vals=[]
    for draw in itertools.product(ids,repeat=len(blocks)):
        z=[blocks[i]for i in draw]
        vals.append(gain(total(mean(z,a)),total(mean(z,b))))
    individual=[gain(total(t[a]),total(t[b]))for t in blocks]
    return dict(base=a,candidate=b,t0=total(x),t1=total(y),saving=saving,dynamic=dynamic,
        qualified=saving>=.05 and dynamic>=-.10,individual=individual,
        worst=individual.index(min(individual)),draws=len(vals),lo=quantile(vals,.025),hi=quantile(vals,.975))
def read(logdir,k):
    return json.loads((logdir/(k+'.json')).read_text())
def study(logs,chosen=None):
    blocks=[unit(x)for x in logs]
    table={k:mean(blocks,k)for k in arms}
    if chosen is None:chosen=select(blocks)
    timeouts={k:sum(r['timeout']for log in logs for r in flatten(log)if r['arm']==k)for k in arms}
    return dict(table=table,blocks=blocks,choice=chosen,timeout=timeouts,
        primary=compare(blocks,'batch','cache'),tuned=compare(blocks,*chosen))
def reports(first_only=False):
    out={}
    for tag in (['d'] if '--npu' in sys.argv else ['h']):
        a=study([read(here.parent/'work/first',tag+str(i))for i in plan['train_process_seeds']])
        out[tag]=dict(first=a)
        if not first_only:
            frozen=read(here.parent/'work','freeze-'+tag)[tag]['first']
            assert frozen==a
            b=study([read(here.parent/'work/second',tag+str(i))for i in plan['second_process_seeds']],frozen['choice'])
            out[tag].update(second=b,expand=a['primary']['qualified']and b['primary']['qualified'])
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(reports('--first-only'in sys.argv),indent=1))
