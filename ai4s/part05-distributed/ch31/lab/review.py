"""Audit within a common output contract. Compare only observed pairs."""
from world import *
def sets(key):
    return [load(Path(__file__).parent.parent/'work'/group/(key+'.json'))for group in ('first','second')]
def paired(ts,key,base):
    diff=[x-y for x,y in zip(ts[key],ts[base],strict=True)]
    return dict(wins=sum(v<0 for v in diff),trials=len(diff),middle=st.median(diff),
                fraction=-st.median(diff)/st.median(ts[base]))
def same_shape(key):
    if key in ('ring','collect'):return 'halo'
    if key in ('reduce','split_sum'):return 'sum'
    return key.split('/')[0]
def assess(pair,case,new,base,mib=512,minimum=.05):
    if len(pair)!=2 or pair[0]['seed']==pair[1]['seed']:raise ValueError('need two independent batches')
    if same_shape(new)!=same_shape(base):return 'different',[]
    report=[]
    for batch in pair:
        rows=[r['cases'].get(case)for r in batch['ranks']]
        if any(not v or not all(k in v['peak']for k in (new,base)) for v in rows):return 'unknown',[]
        if any(v['checks'][new]!=v['checks'][base]for v in rows):return 'wrong',[]
        high=lambda k:max(v['peak'][k][0] for v in rows)
        report.append(dict(new=high(new),base=high(base),**paired(critical(batch,case),new,base)))
    if any(q['new']>mib*2**20 for q in report):return 'over',report
    if any(q['base']>mib*2**20 for q in report):return 'only',report
    if all(z['wins']*3>=z['trials']*2 and z['fraction']>=minimum for z in report):return 'try',report
    return 'keep',report

def spans(ranks,tag):
    rows=[v['sums']for r in ranks for v in r['windows']if v['name']==tag]
    return dict(n=len(rows),positive=sum(float(r['overlap'])>0 for r in rows),
          **{k:st.median(float(r[k]) for r in rows)for k in ('comm','compute','overlap')})
if __name__=='__main__':
    for c in ('1','4096','65536','524288'):
        print(c,assess(sets('device_moves'),c,'collect','ring'))
