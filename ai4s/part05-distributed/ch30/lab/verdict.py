"""Compare like-for-like paired samples, with explicit eligibility and memory conditions."""
from world import *
def sets(k):
    return [load(Path(__file__).parent.parent/'work'/v/(k+'.json'))for v in ('first','second')]
def paired(tab,k,base):
    ds=[x-y for x,y in zip(tab[k],tab[base],strict=True)]
    return dict(delta=st.median(ds),count=len(ds),wins=sum(x<0 for x in ds),saving=-st.median(ds)/st.median(tab[base]))
def extra(rs,case,k):
    return max(v['cases'][case]['peak'][k][0]for v in rs)
def screen(data,q,k,base,cap_mib=128,floor=.05):
    """Screen paired route tests. Cost cap is incremental after plan setup."""
    if len(data)!=2 or data[0]['seed']==data[1]['seed']:raise ValueError('two independent runs')
    result=[]
    for z in data:
        rs=z['ranks']
        if any(q not in v['cases']for v in rs):return 'unknown',[]
        for v in rs:
            c=v['cases'][q]
            if not all(h in c.get('peak',{})for h in (k,base)):return 'unknown',[]
            if not all(len(c['checks'][h])==(3 if c.get('grad') else 1)and
                all(a['error']<.003 for a in c['checks'][h]) for h in (k,base)):return 'recheck',[]
        result.append(dict(candidate=extra(rs,q,k),old=extra(rs,q,base),**paired(critical(z,q),k,base)))
    if any(r['candidate']>cap_mib*2**20 for r in result):return 'over',result
    if any(r['old']>cap_mib*2**20 for r in result):return 'compare-cap',result
    if all(r['wins']*3>=r['count']*2 and r['saving']>=floor for r in result):return 'review',result
    return 'retain',result
def payload(d,ranks,case,method):
    return sum(a['remote']for r in ranks for a in d['ranks'][r]['cases'][case]['itineraries'][method])
def cold(d,q):
    ts=[r['cases'][q]['cold']for r in d['ranks']]
    assert all(v and v['orders']==ts[0]['orders']for v in ts)
    return {k:[max(z[1]for z in s)for s in zip(*(v['samples'][k]for v in ts),strict=True)]for k in ts[0]['samples']}
if __name__=='__main__':
    for k,q,h,j in [('device_operator30','64x96x128','pencil','separate'),
             ('device_packed','32x48x126','pad_packed','pad')]:
        print(k,q,screen(sets(k),q,h,j))
