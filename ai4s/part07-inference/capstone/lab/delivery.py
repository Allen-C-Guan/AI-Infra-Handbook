"""Exhaust all completion orders of four immutable two-step summaries. No device or database here."""
from itertools import permutations
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def combine(rows,target):
    tag=rows[0][0]
    if any(k!=tag for k,_,_ in rows):raise ValueError('revision')
    return tuple(next((t for _,_,r in rows for t in (r[i],)if t),0)for i in range(len(target)))
def ordered(parts):
    """A summary is a valid answer only once every earlier range has been covered."""
    pending={};prefix=0;hits=[0,0,0];visible=[None]*3;events=[]
    for reply,(_,start,marks) in enumerate(parts,1):
        pending[start]=marks
        while prefix in pending:
            block=pending.pop(prefix)
            for i,v in enumerate(block):
                if not hits[i]and v:
                    hits[i]=v;visible[i]=reply
            prefix+=2
        if prefix==8:
            for i,v in enumerate(visible):
                if v is None:visible[i]=reply
        events.append([start,reply,prefix,hits.copy(),visible.copy()])
    return events
def execute():
    high=[[1,4,2,1,3,6,1,2],[2,3,1,2,1,3,2,1],[1,1,2,2,4.5,2,3,3]]
    def ranges(theta):
        return [(theta,k,[next((i+1 for i in (k,k+1)if v[i]>=theta),0)for v in high])for k in range(0,8,2)]
    items=ranges(4);want=(2,0,5)
    runs=[]
    for batch in permutations(items):
        eager=combine(batch,want);history=ordered(batch)
        assert tuple(history[-1][3])==want
        runs.append(dict(order=[r[1]for r in batch],arrival=eager,history=history))
    assert sum(tuple(r['arrival'])!=want for r in runs)==12
    try:combine([items[0],ranges(5)[1]],want)
    except ValueError as e:assert str(e)=='revision'
    else:raise AssertionError()
    # From chapter 42's first rejected and two accepted estimates.
    points=[(.5,False),(.625,True),(.390625,True)]
    def first(points):return next((i+1 for i,(x,a)in enumerate(points)if x<=.55 and a),0)
    early=first([(v,True)for v,_ in points])
    checked=first(points)
    assert [early,checked]==[1,3]
    # A plateau disambiguates strict comparison from retaining the last sample.
    peak=[5.,4.,1.]
    def select(v):return [next(i for i,x in enumerate(v,1)if x>4),max(i for i,x in enumerate(v,1)if x>=4)]
    assert select(peak)==[1,2]
    return dict(segments=items,runs=runs,steps=[early,checked],plateau=select(peak))
if __name__=='__main__':
    out=execute()
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,separators=(',',':'))
    print('all 24 completion orders')
