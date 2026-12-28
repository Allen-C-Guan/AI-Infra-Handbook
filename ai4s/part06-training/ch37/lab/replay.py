"""Read a fixed submission. Do not extrapolate the field conventions to other submissions."""
from extract import *
import statistics as st
import copy,math
from fractions import Fraction
def facts(row):return {k:v[1]for k,v in row['facts'].items()}
def classify(lo,hi,train,valid):
    need(isinstance(lo,int)and isinstance(hi,int)and lo<hi,'invalid clock')
    edges={lo:[0,0],hi:[0,0]}
    for dim,task in enumerate((train,valid)):
        for r in task:
            a,b=r[:2];need(a<=b,'negative interval')
            a,b=max(lo,a),min(hi,b)
            if a>=b:continue
            edges.setdefault(a,[0,0])[dim]+=1
            edges.setdefault(b,[0,0])[dim]-=1
    bins=dict(train=0,eval=0,both=0,gap=0);parts=[]
    last=lo;x=y=0
    for tick,(u,v) in sorted(edges.items()):
        if tick>last:
            which=('gap','train','eval','both')[int(x>0)+2*int(y>0)]
            bins[which]+=tick-last
            parts.append([last-lo,tick-lo,which])
        x+=u;y+=v
        need(x>=0 and y>=0,'edge balance')
        last=tick
    need(x==y==0 and sum(bins.values())==hi-lo,'duration')
    return bins,parts

def audit(row):
    f=facts(row)
    need(set(f)==info,'missing configuration')
    step=f['global_batch_size']*f['val_every_iters']
    need(step==10240 and f['target_avg_lddt_ca_value']==.8,'sample or target mismatch')
    events={}
    prev=-1
    for line,k,t,m,v in row['events']:
        need(k in window and isinstance(t,int)and t>=prev,'unexpected or reversed event')
        prev=t
        bucket=events.setdefault(k,{})
        need(m not in bucket,'duplicate event')
        bucket[m]=[t,v,line]
    need(set(events)==window,'missing event type')
    def single(k):
        need(list(events[k])==[None],'expected scalar event')
        return events[k][None][0]
    lo=single('run_start');hi=single('run_stop')
    need(events['run_stop'][None][1]=='success','non-success is not a timed success')
    need(single('init_start')<=single('init_stop')<=lo<hi,'clock order')
    train=events['epoch_start'];valid=events['eval_start']
    need(train.keys()==events['epoch_stop'].keys(),'incomplete train')
    need(valid.keys()==events['eval_stop'].keys()==events['eval_accuracy'].keys(),'incomplete evaluation')
    need(list(train)==list(range(step,(len(train)+1)*step,step))and len(train)>0,'sample tags')
    need(list(valid)==[0]+list(train)[:-1],'missing or extra evaluated version')
    train_rows=[];valid_rows=[]
    for m,(start,_,_) in train.items():
        stop=events['epoch_stop'][m][0]
        need(lo<=start<stop and (not train_rows or start>=train_rows[-1][1]),'train order')
        train_rows.append([start-lo,stop-lo,m])
    for m,(start,_,_) in valid.items():
        stop=events['eval_stop'][m][0]
        scored,q,line=events['eval_accuracy'][m]
        need(lo<=start<=scored<=stop<=hi,'inconsistent score boundary')
        need(isinstance(q,(int,float)) and math.isfinite(q),'bad score')
        need(not valid_rows or start>=valid_rows[-1][1],'eval order')
        need(m==0 or events['epoch_stop'][m][0]<=start,'version not ready')
        valid_rows.append([start-lo,stop-lo,m,scored-lo,q,line])
    duration=hi-lo
    accepted=[r for r in valid_rows if r[4]>=f['target_avg_lddt_ca_value']]
    need(accepted and accepted[0]==valid_rows[-1],'target or stop mismatch')
    bins,parts=classify(0,duration,train_rows,valid_rows)
    init=lo-single('init_start')
    tail=max(0,train_rows[-1][1]-duration)
    return dict(index=row['index'],origin=lo,init_to_run=init,init=single('init_stop')-single('init_start'),
        duration=duration,reached=accepted[0],train=train_rows,eval=valid_rows,tail=tail,bins=bins,parts=parts)
def aggregate(rows):
    # None is reserved for a verified non-converging trial. Missing data must fail separately.
    need(len(rows)==10 and len(set(i for i,d in rows))==10,'ten distinct runs required')
    need(all(v is None or type(v)is int and v>0 for _,v in rows),'unusable duration')
    good=sorted([(v,i)for i,v in rows if v is not None])
    need(len(good)>=9,'too many non-converged runs')
    fast=good[0][1]
    slow=good[-1][1] if len(good)==10 else next(i for i,d in rows if d is None)
    kept=[(v,i)for v,i in good if i not in (fast,slow)]
    need(len(kept)==8,'trim error')
    total=sum(v for v,i in kept)
    return dict(drop=[fast,slow],keep=[i for v,i in kept],sum_ms=total,ms=total/8,minutes=total/480000)
def report(src):
    need(src['commit']==rev and len(src['runs'])==10,'source')
    runs=[]
    system=src['system']['facts']
    f=facts(src['runs'][0])
    need(f['number_of_ranks']==int(system['number_of_nodes'])*int(system['accelerators_per_node']),'system')
    for i,r in enumerate(src['runs']):
        need(i==r['index']and facts(r)==f,'mixed systems or configurations')
        runs.append(audit(r))
    def table(fn):return aggregate([(r['index'],fn(r))for r in runs])
    tests={}
    for k in ['duration','init','tail']:
        tests[k]=[r[k]for r in runs]
    windows=dict(official=table(lambda r:r['duration']),
        earlier_score=table(lambda r:r['reached'][3]),last_train=table(lambda r:r['train'][-1][1]),
        with_init=table(lambda r:r['duration']+r['init_to_run']),
        sum_intervals=table(lambda r:r['duration']-r['bins']['gap']+r['bins']['both']))
    rows=[(r['index'],r['duration'])for r in runs]
    tests['one_failure']=aggregate([(i,None if i==0 else v)for i,v in rows])
    bad={}
    def reject(name,fn):
        try:fn()
        except BadLog as e:bad[name]=str(e);return
        raise AssertionError(name)
    reject('two',lambda:aggregate([(i,None if i<=1 else v)for i,v in rows]))
    reject('missing',lambda:aggregate(rows[:-1]))
    for k in ['eval_stop','eval_accuracy','run_stop','epoch_stop']:
        item=copy.deepcopy(src['runs'][0]);r=item['events']
        r.pop(max(j for j,v in enumerate(r)if v[1]==k))
        reject(k,lambda:audit(item))
    for k in ['target','version','mixed']:
        item=copy.deepcopy(src['runs'][0])
        if k=='mixed':item['facts']['global_batch_size'][1]=255
        else:
            row=next(q for q in reversed(item['events'])if q[1]=='eval_accuracy')
            if k=='target':row[-1]=.799
            else:row[3]+=1
        reject(k,lambda:audit(item))
    return dict(runs=runs,windows=windows,checks=tests,negative=bad)
if __name__=='__main__':
    answer=report(load(base/'public.json'))
    if len(sys.argv)>1:save(sys.argv[1],answer)
    print(answer['windows']['official'])
