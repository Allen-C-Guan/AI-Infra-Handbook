"""Two-stage retrospective decision. Select using dev only then report the selected path on held-out observations."""
from pathlib import Path
import sys,json,math,statistics
S=Path(__file__).resolve().parents[2]/'results/advanced'
P=S/'L49-review.json'
def measurements(data,m,split):
    score=[r['modes'][m] for r in data['scores'] if (r['key'][0]<4)==(split=='dev')]
    trials=[r for r in data['trials'] if r[0]==split]
    times={label:{tuple(row[1:4]):row[-1] for row in trials if row[4]==label} for label in ('original',m)}
    assert times['original'].keys()==times[m].keys() and len(times[m])==2*len(score)
    def summarize(d):
        v=sorted(d.values())
        return [statistics.median(v),v[math.ceil(.95*len(v))-1]]
    base=summarize(times['original'])
    cand=summarize(times[m])
    delta=[times['original'][k]-times[m][k] for k in times[m]]
    return dict(original=base,candidate=cand,memory=data['memory'][m],baseline_memory=data['memory']['original'],
        savings=1-cand[0]/base[0],pairs=len(delta),wins=sum(v>0 for v in delta),median_pair=statistics.median(delta),
        flips=sum(r['flip'] for r in score),changed=sum(r['flip']>0 for r in score),
        **{k:max(abs(r[k]) for r in score) for k in ('action','logp','sum','tv')})
def qualified(a):
    return not any(a[k] for k in ('flips','action','logp','tv')) and a['memory']<=a['baseline_memory'] and a['candidate'][1]<=a['original'][1]
def select(dev,threshold=.02):
    feasible=[(min(a['savings'] for a in results),m) for m,results in dev.items()
               if all(qualified(a) and a['savings']>=threshold for a in results)]
    return max(feasible,default=(0.,'original'))[1]
def runtime(plan,known,shape,dtype,inference,mask_kind):
    if known and tuple(shape)==(1,32,440,128) and dtype=='bf16' and inference and mask_kind=='same_nonempty_padding_row':
        return plan
    return 'original'
def run():
    samples={}
    for m in ['explicit','fused','hoist','traced','compact']:
        stem='L49-compact' if m in ('traced','compact') else 'L49'
        samples[m]=[json.loads((S/(stem+tail+'.json')).read_text()) for tail in ('','-repeat')]
    splits={name:{m:[measurements(d,m,name) for d in ds] for m,ds in samples.items()} for name in ('dev','hold')}
    chosen=select(splits['dev'])
    release=chosen if chosen!='original' and all(qualified(a) and a['savings']>=.02 for a in splits['hold'][chosen]) else 'original'
    case=[True,(1,32,440,128),'bf16',True,'same_nonempty_padding_row']
    assert runtime(release,*case)==release
    for i,opt in enumerate([False,(1,32,439,128),'fp32',False,'relative_bias']):
        test=case.copy()
        test[i]=opt
        assert runtime(release,*test)=='original'
    return dict(rows=splits,chosen=chosen,release=release)
if __name__=='__main__':
    result=run()
    for split,items in result['rows'].items():
        for name,group in items.items():
            print(split,name,[(round(g['savings']*100,3),g['flips'],g['changed'],g['wins'],round(g['median_pair'],3),qualified(g)) for g in group])
    print('chosen',result['chosen'],'release',result['release'])
    if '--records' in sys.argv:assert result==json.loads(P.read_text())
    else:P.write_text(json.dumps(result,indent=2)+'\n')
