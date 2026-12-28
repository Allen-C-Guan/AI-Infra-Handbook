"""Run acceptance tests on complete route contracts, auditing both false and true branches."""
import sys,os
from pathlib import Path
import torch as t
from sample import batch,VALID,BAD,UP,ROWS,oracle,write,validate_shape,metadata
from routes import Layout,reduce_rows,pack,finish,bad_but_safe,ALTERNATIVES,opaque
from capture import Backend,describe,flat
def attempt(fn):
    try:return dict(result=flat(fn()))
    except Exception as e:return dict(error=describe(e))
def situation(key,name,grad):
    x,i,p=batch(key);x.requires_grad_(grad)
    validate_shape(x,i,p,ROWS)
    if name=='bucket':args=pack(x,i,p,ROWS,4)
    else:args=(x,i,p)
    return x,args
def invoke(exe,key,name,learn=False):
    x,args=situation(key,name,learn)
    if name=='plan':
        def call():
            plan=Layout(*args,ROWS,key)
            return plan.apply(x,key,exe)
        if key in BAD:
            return attempt(call)
        y=call()
        ok=True
    else:
        status,y=exe(*args)
        ok=bool(status)
        if not ok:
            assert t.count_nonzero(y).item()==0
            return dict(ok=False,values=y.tolist(),**attempt(lambda:finish((status,y))))
    data=dict(ok=ok,values=y.tolist())
    if learn:
        try:
            grad=t.autograd.grad(y,x,t.tensor(UP))[0]
            data['grad']=grad.tolist()
        except Exception as e:data['grad_error']=describe(e)
    return data

def experiment(name,mode):
    t._dynamo.reset()
    fn=reduce_rows if name=='plan'else ALTERNATIVES[name]
    spy=Backend(mode)
    op=fn if mode=='eager'else t.compile(fn,backend=spy,fullgraph=True,dynamic=False)
    records=[]
    for learn,keys in [(False,('tail','last')+BAD+('one','zero','empty')),(True,VALID)]:
        for key in keys:
            spy.request=len(records)
            try:r=invoke(op,key,name,learn)
            except Exception as e:r=dict(failure=describe(e))
            records.append(dict(key=key,train=learn,**r))
            if 'failure'in r:break
    print(name,mode,len(spy.graphs),[(d['key'],d.get('failure',d.get('grad_error',{})).get('reason','')[:45])for d in records if 'failure'in d or 'grad_error'in d],flush=True)
    return dict(results=records,graphs=spy.graphs,executions=spy.executions)

def versioned():
    x,i,p=batch()
    v=Layout(x,i,p,ROWS,1)
    old=v.apply(x,1)
    ci,cp=v.inputs();ci[0]=3;cp[-1]=777
    i[-1]=3;p[-2]=2
    after=v.apply(x,1)
    new=Layout(x,i,p,ROWS,2)
    fail=attempt(lambda:v.apply(x,2))
    xx,ii,pp=batch('past')
    invalid=attempt(lambda:Layout(xx,ii,pp,ROWS,3))
    ci,cp=v.inputs()
    assert t.equal(old,after)
    return dict(ids=ci.tolist(),boundaries=cp.tolist(),new_ids=i.tolist(),old=old.tolist(),
        new=new.apply(x,2).tolist(),stale=fail,refused=invalid,clamped=bad_but_safe(xx,ii,pp).tolist())
def main(path,mode):
    path=path.resolve();t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(path.parent/('cache-'+path.stem))
    data={k:experiment(k,mode) for k in ('plan',*ALTERNATIVES)}
    if mode=='eager':
        data['versioned']=versioned()
        x,i,p=batch()
        data['opcheck']=t.library.opcheck(opaque,(x.requires_grad_(),i,p))
        from first_status import comparison
        data['status_first']=comparison(x,i,p)
    write(path,data)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
