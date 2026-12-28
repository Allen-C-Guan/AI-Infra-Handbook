"""Read-only independent arithmetic on delivered logs. No training or simulator imports."""
from pathlib import Path
import json,sys
from fractions import Fraction
from collections import Counter
S=Path(__file__).resolve().parents[2]/'results/advanced'
def read(name):return json.loads((S/(name+'.json')).read_text())
def review():
    a,b,c,e=map(read,['L65','L66','L67','L68'])
    rows=e['rows']
    by_stage=[[l[2]['data']['record'] for l in a['logs']],
        [r['physical'] for r in b['learn']],
        [r['physical'] for rs in b['rows'].values() for r in rs],
        [r['row']['physical'] for r in read('L67-pairs')['pairs']],
        [r['physical'] for rs in c['rows'].values() for r in rs]+[r['physical'] for r in c['retry'] if r],
        [r['result']['physical'] for rs in rows.values() for r in rs]]
    size=[(len(g),sum(i['steps'] for i in g)) for g in by_stage]
    assert size==[(12,6776),(80,45782),(192,110939),(40,24496),(152,89558),(384,225101)]
    print('attempts / steps',size,tuple(map(sum,zip(*size))))
    sol=read('L68-report')
    for k,items in rows.items():
        cells={}
        for w in items:
            t=w['result']
            i,h=t['key']
            assert (i,h) not in cells
            r=t['physical']
            y=int(t['result']['success'])
            cells[i,h]=(y,r['steps'])
        assert set(cells)=={(i,j) for i in range(28,52) for j in range(4)}
        rate=Fraction()
        cost=Fraction()
        for (i,j),(y,u) in cells.items():
            weight=Fraction([55,23,14,8][j],2400)
            rate+=weight*y
            cost+=weight*u
        result=sol['methods'][k]
        assert abs(float(rate)-result['weighted'][0])<=.000000051
        assert abs(float(cost)-result['target_steps'])<=.0000051
        assert sum(y for y,u in cells.values() if u<=600)==result['cap600']['pass']
        print(k,rate,float(cost/rate))
if __name__=='__main__':
    assert '--records' in sys.argv
    review()
