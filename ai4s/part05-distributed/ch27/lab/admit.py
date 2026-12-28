"""A review aid over the two independent NPU samples, never a universal cost model."""
from world import critical,st,Path,load,MiB
pool={('single','root'):['original','local','tiled'],
      ('replicated','half'):['feature','scatter'],
      ('half','half'):['rebuild','wide','slim','panel'],
      ('half','all'):['everyone']}
def decide(records,size,entry,exit_at,limit,can_move=True):
    if type(limit)!=int or limit<0:raise ValueError('nonnegative byte budget')
    candidates=pool.get((entry,exit_at),[])
    rejected={};table={}
    if len(records)!=2 or not candidates or any(size not in v['ranks'][0]['cases']for v in records):
        return dict(choice=None,reason='no matching trial')
    for k in candidates:
        if not can_move and k not in ('original','wide'):
            rejected[k]='needs legal reordering';continue
        peak=max(q['memory'][k][0]+q['checks'][k]['stored']for d in records
                 for rank in d['ranks']for q in [rank['cases'][size]])
        if peak>limit:rejected[k]=peak;continue
        times=[st.median(critical(d,size)[k])for d in records]
        table[k]=dict(peak=peak,runs=times)
    winners=[min(table,key=lambda k:table[k]['runs'][j])for j in range(len(records))]if table else []
    same=len(set(winners))==1
    return dict(choice=winners[0] if same else None,reason='recheck margin' if same else 'different winners'if table else 'none fit',
                table=table,rejected=rejected)
def inputs():
    folder=Path(__file__).resolve().parent
    return [load(folder.parent/'work'/p/'device_slabs.json')for p in ('first','second')]
if __name__=='__main__':
    for size in ['medium','dense','deep']:
        for v in (28,29,72,73,96):print(size,v,decide(inputs(),size,'half','half',v*MiB)['choice'])
