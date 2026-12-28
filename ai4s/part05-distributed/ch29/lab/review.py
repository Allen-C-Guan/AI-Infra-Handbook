"""Screen a measured two-layer inference change. Thresholds are classroom choices."""
from world import load,critical,st,Path
def archived(label):
    return [load(Path(__file__).parent.parent/'work'/z/(label+'.json')) for z in ('first','second')]

def contrast(timing,a,b):
    gaps=[x-y for x,y in zip(timing[a],timing[b],strict=True)]
    return dict(middle=st.median(gaps),wins=sum(d<0 for d in gaps),n=len(gaps),
        fraction=-st.median(gaps)/st.median(timing[b]))

def gate(pair,shape,baseline='all1',proposal='all2',limit_mib=128,required=0.05):
    """time, memory and accuracy, never extrapolate a missing shape"""
    if len(pair)!=2 or pair[0]['seed']==pair[1]['seed']:raise ValueError('need two distinct seeds')
    evidence=[]
    for trial in pair:
        rows=[r['cases'].get(shape)for r in trial['ranks']]
        if not all(rows):return 'unmeasured',[]
        for z in rows:
            if not all(k in z['peak'] for k in (baseline,proposal)):return 'unmeasured',[]
            m=z['match']
            if len(m[baseline])!=2 or m[baseline]!=m[proposal]:return 'mismatch',[]
        peaks=[max(z['peak'][k][0]for z in rows)for k in (baseline,proposal)]
        evidence.append(dict(peaks=peaks,**contrast(critical(trial,shape),proposal,baseline)))
    if any(x['peaks'][1]>limit_mib*2**20 for x in evidence):return 'over',evidence
    if any(x['peaks'][0]>limit_mib*2**20 for x in evidence):return 'baseline-over',evidence
    if all(x['wins']*3>=x['n']*2 and x['fraction']>=required for x in evidence):
        return 'review',evidence
    return 'retain',evidence

if __name__=='__main__':
    pair=archived('device_layer')
    for key in pair[0]['ranks'][0]['cases']:
        print(key,gate(pair,key))
