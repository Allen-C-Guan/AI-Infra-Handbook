"""Audit real camera gating and proposal assembly using only Python's standard library."""
from pathlib import Path
import json,statistics,sys
S=Path(__file__).resolve().parents[2]/'results/series'
OUT=S/'L19.json'


def get(x):return json.loads((S/(x+'.json')).read_text())


def audit():
    scores=[]
    totals=dict(both=0.,steady=0.,online_original=0.,online_new=0.)
    for i in range(8):
        ref=get(f'libero/member{i}')
        new=get(f'online/member{i}')
        a,b=[get('render/'+m+'-'+str(i)) for m in ['both','steady']]
        assert ref['member']==a['member']==b['member']==new['member']==i
        assert new['seed']==ref['seed'] and new['success']==ref['success'] and ref['steps']==new['steps']
        assert new['steps']==sum(row['m'] for row in new['blocks'])
        for old,active,gold,candidate in zip(ref['blocks'],new['blocks'],a['blocks'],b['blocks'],strict=True):
            assert all(active['same_'+s] for s in ['tokens','image','state','cmd','feedback'])
            assert old['j']==active['j']==gold['j']==candidate['j']
            assert old['m']==active['m']==gold['m']==candidate['m']
            for t in (gold,candidate):
                assert t['events_equal'] and max(t['max_pixel_diff'],t['state_error'],t['eef_error'])==0
            totals['online_original']+=old['pred_s']+old['env_s']
            totals['online_new']+=active['pred_s']+active['env_s']
        totals['both']+=a['seconds']
        totals['steady']+=b['seconds']
        scores.append(dict(i=i,steps=ref['steps'],blocks=len(ref['blocks']),a=a['seconds'],b=b['seconds'],
                          speedup=a['seconds']/b['seconds'],draws=b['draws'],skips=b['skips']))
    assert sum(x['blocks'] for x in scores)==95 and sum(x['steps'] for x in scores)==729
    assert get("render/probe-block")['pixel']==249 and get("render/probe-steady")['pixel']==0
    return dict(pairs=scores,totals=totals,trace_ratio=totals['online_original']/totals['online_new'],
                paired_ratio=totals['both']/totals['steady'],median_ratio=statistics.median(x['speedup'] for x in scores),
                draws=sum(x['draws'] for x in scores),skips=sum(x['skips'] for x in scores),
                image_ms={k:statistics.median(v) for k,v in get('L19-gather')['raw_ms'].items()})


if __name__=='__main__':
    data=audit()
    if '--records' in sys.argv:
        assert data==get('L19')
    else:OUT.write_text(json.dumps(data,indent=2)+'\n')
    print({k:v for k,v in data.items() if k!='pairs'})
