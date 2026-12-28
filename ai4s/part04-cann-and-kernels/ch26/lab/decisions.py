"""Policies only cover the measured template. An unfilled row never licenses a device fallback."""
from plan import *

def paired(tm,candidate,other):
    u=tm['samples']
    delta=[a[1]-b[1]for a,b in zip(u[candidate],u[other],strict=True)]
    return dict(delta=st.median(delta),wins=sum(z<0 for z in delta),rounds=len(delta))
def choose(record,task,finite,budget):
    if task not in ('train','front'):raise ValueError('unsupported objective')
    if type(finite)!=bool or type(budget)!=int or budget<0:raise ValueError('policy input')
    tm=record['times'][task]
    pool=tm['median']
    # Eligible only for synthetic, contiguous, static, repeated and prevalidated pattern inputs.
    candidates=['index','scatter','whole','rotate','split','page']+(['matrix'] if finite else [])
    allowed=sorted([k for k in candidates if record['peak'][task][k][0]<=budget],key=pool.get)
    if not allowed:return dict(method=None,reason='budget')
    base=next((k for k in allowed if k in ('matrix','index','scatter')),None)
    if base is None:return dict(method=allowed[0],reason='space')
    if base==allowed[0]:return dict(method=base,reason='baseline')
    p=paired(tm,allowed[0],base)
    switch=p['wins']*3>=2*p['rounds'] and p['delta']<-.05*pool[base]
    return dict(method=allowed[0] if switch else base,reason='time'if switch else'margin',
                rival=base,first=allowed[0],comparison=p)

def report(a,b):
    plan={}
    for key,r in a['records'].items():
        for mode in ('front','train'):
            for finite in (True,False):
                for cap in (0,16,128):
                    budget=cap*2**20
                    item=choose(r,mode,finite,budget)
                    name=item['method']
                    if name:
                        second=b['records'][key];mem=second['peak'][mode][name][0]
                        item['fits']=mem<=budget
                        item['check']=paired(second['times'][mode],name,'matrix'if finite else'scatter')
                    plan[f'{key}/{mode}/{finite}/{cap}']=item
    return plan

class CallFailure(RuntimeError):pass
def submit(op,context):
    try:return op()
    except RuntimeError as ex:
        raise CallFailure(f"{context}: {ex}")from ex
def negative():
    log=[]
    def interrupted():
        log.append('entered')
        raise RuntimeError('controlled failure after admission')
    try:submit(interrupted,'mode=tree split=5 copies=3 request=20')
    except CallFailure as e:
        assert len(log)==1 and isinstance(e.__cause__,RuntimeError)
        return dict(calls=log,why=str(e),cause=type(e.__cause__).__name__)
    raise AssertionError('unexpected retry')
def main(root,dev,wait,seed):
    base=Path(__file__).resolve().parent
    first,second=[load(base.parent/'work'/p/'trials.json')for p in ('first','second')]
    return dict(policy=report(first,second),stop=negative())
if __name__=='__main__':serial(main)
