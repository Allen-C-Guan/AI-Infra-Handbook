"""Calibrate only after full-window checks. No extrapolation to uncovered requirements."""
from rows import *
def pair(data,a,b):
    x=data['samples'][a];y=data['samples'][b]
    z=[u[1]-v[1]for u,v in zip(x,y,strict=True)]
    return dict(delta=st.median(z),faster=sum(v<0 for v in z),rounds=len(z))
def fits(r,goal,names,cap):
    return [k for k in names if r['memory'][goal+'_'+k][0]<=cap]
def shortlist(data,goal,limit):
    if goal not in ('train','learn'):raise ValueError('invalid objective')
    tm=data['times'][goal];speeds=tm['median']
    def valid(k):
        label=goal+'_'+k
        errs=data['errors'].get(label,[])
        return len(errs)==(4 if goal=='train' else 5) and all(e[0]<.0001 for e in errs)
    names=sorted(fits(data,goal,filter(valid,speeds),limit),key=speeds.get)
    if not names:return dict(route=None,reason='budget',eligible=[])
    # Prefer the standard path when it already fits. Require a repeatable improvement.
    pick=names[0]
    if 'sdpa' not in names:return dict(route=pick,reason='fit',eligible=names)
    if pick=='sdpa':return dict(route=pick,reason='standard',eligible=names)
    p=pair(tm,pick,'sdpa')
    if p['faster']*3>=p['rounds']*2 and p['delta']<-.05*speeds['sdpa']:
        return dict(route=pick,reason='cost',pair=p,eligible=names)
    return dict(route='sdpa',reason='uncertain',pair=p,eligible=names)

def spec(a):
    return all(x.is_contiguous()for x in a) and a.q.dtype==t.float32 and a.keep.dtype==t.bool and all(
      x.dtype==a.q.dtype and x.shape==a.q.shape for x in (a.k,a.v,a.upstream)) and a.b.dtype==a.q.dtype and (
      a.q.shape==(a.q.size(0),4,a.q.size(0),32) and a.keep.shape==(a.q.size(0),1,1,a.q.size(0))
      and a.b.shape==(1,4,a.q.size(0),a.q.size(0)))
class Pick:
    """Process-local table. The caller must audit the device, data contract and workload family."""
    def __init__(self,data,dev,cap=None):
        from ascend import restored
        if dev=='cpu' or data['about']['device']!=t.npu.get_device_name(0):
            raise ValueError('requires local device calibration')
        if data['about']['torch']!=t.__version__ or data['about']['ext']!=sys.modules['torch_npu'].__version__:
            raise ValueError('software changed')
        self.limit=cap
        self.options=dict(explicit=explicit,sdpa=sdpa,stream=stream(32),fixed=restored(0),
                          repair32=restored(32),repair96=restored(96))
        self.table={(int(n),goal):shortlist(v,goal,cap if cap is not None else math.inf)
                  for n,v in data['cases'].items()for goal in ('train','learn')}
    def select(self,a,goal):
        if a.q.device.type!='npu' or goal not in ('train','learn'):raise ValueError('request outside table')
        entry=self.table.get((a.q.size(0),goal))if spec(a)else None
        if entry is None:
            if self.limit is not None:raise MemoryError('unmeasured size')
            return 'explicit'
        if entry['route'] is None:raise MemoryError('no measured candidate fits')
        return entry['route']
    def issue(self,a,goal):
        return run(self.options[self.select(a,goal)],a,goal)

def replay(data):
    return {n:{goal:{str(cap):shortlist(d,goal,cap*2**20)for cap in (16,32,56,64,80,128,224,320)}
                   for goal in ('train','learn')}for n,d in data['cases'].items()}

def main(root,dev,wait,seed):
    here=Path(__file__).resolve().parent
    first,second=[load(here.parent/'work'/d/'device.json')for d in ('first','second')]
    decisions=replay(first);holdout={}
    for n,case in decisions.items():
        for goal,caps in case.items():
            for cap,selection in caps.items():
                name=selection['route']
                if name is None:continue
                check2=second['cases'][n]
                holdout[f'{n}_{goal}_{cap}']=dict(name=name,
                    fits=check2['memory'][goal+'_'+name][0]<=int(cap)*2**20,
                    against_sdpa=pair(check2['times'][goal],name,'sdpa'))
    return dict(plan=decisions,validation=holdout)
if __name__=='__main__':serial(main)
