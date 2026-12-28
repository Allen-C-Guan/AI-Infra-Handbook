"""Controlled handoff and policy intervention. Run from a clean process. No timing claims."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import *
from ports import *
class SinceReady(Choose):
    def select(self,ready,states,desk,now,capacity=2):
        for k in ready:self.waiting.setdefault(k,now)
        return super().select(ready,states,desk,now,capacity)

def solve(cls,seed):
    rt=Runtime(jobs(seed)+(extra(seed),),{'two-field':Weather('cpu'),'pair':Force('cpu')})
    rt.choose=cls('step')
    try:
        q=overlap(rt,Key('F',0))
        accepted={}
        for e in q['log']:
            if e['op']=='choose':tick=e['tick']
            if e['op']=='accept':accepted[e['key']+'/'+str(e['version'])]=tick+1
        return dict(waves=q['waves'],end=accepted,checks=[e for e in q['log']if e['op']=='choose'],
                    output=digest(q['frames']))
    finally:rt.close()

if __name__=='__main__':
    out={k:solve(fn,391)for k,fn in [('old',Choose),('fixed',SinceReady)]}
    assert out['old']['output']==out['fixed']['output']
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,indent=1)
    print([(k,v['waves'],v['end'])for k,v in out.items()])
