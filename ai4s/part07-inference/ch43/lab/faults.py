"""Directed collisions plus durable cuts. Only the child runs os._exit."""
import sys,subprocess,os
from pathlib import Path
from dataclasses import replace
from runtime import *
from ports import *
from resources import Plans

def blocked(call,kind=ValueError):
    try:call()
    except kind as e:return str(e)
    raise AssertionError('negative control passed')
def exercise(port,seed):
    r=jobs(seed)[0];k,j=r.keys();d={r.model:port}
    rt=Runtime([r],d)
    db=rt.store;mem=rt.mem
    item=rt.issue([k])
    adapter,p,steps,tok=item
    s,y,last=adapter.run(p,steps,rt.log)[0]
    l=s.lease;msg=envelope(s,y)
    results={}
    def check(name,q,input=s):
        results[name]=db.decide(input,q,mem)
    check('body',msg._replace(input_hash='stale'))
    check('address',msg._replace(address=('A',1,1)))
    check('plan',msg,s._replace(plan=('other',)))
    check('nan',envelope(s,y._replace(values=(0.,float('nan')))))
    check('reject_out',envelope(s,y._replace(verdict='reject',advance=0.)))
    pending=Stamp(l,'produced').record()
    check('not_ready',envelope(s,y._replace(event=pending)))
    check('wrong_event',envelope(s,y._replace(event=last)))
    assert db.state(k)==s.state and not db.pending()
    assert not mem.give(l,y.event)
    assert db.revoke(l)==1
    check('revoked',msg)
    delayed=Stamp(l,'last-read').record()
    assert not mem.give(l,delayed)
    results['in_use']=blocked(lambda:mem.claim(j,0,1,0),RuntimeError)
    assert not rt.plans.put(tok,[l],[delayed])
    assert mem.give(l,last)and rt.plans.put(tok,[l],[last])
    b=rt.issue([j]);other=b[2][0]
    check('late',msg)
    assert not mem.give(l,last) and mem.owns(other.lease)
    assert db.revoke(l,True)==0
    _,_,group,_=b
    rt.finish(b,port.run(b[1],group,rt.log))
    retry=rt.issue([k]);z=retry[2][0]
    assert z.input_hash==s.input_hash and z.lease.generation==l.generation+1
    candidate=port.run(retry[1],retry[2],rt.log)[0]
    # A completed kernel can still be rejected by a subsequent application check.
    failed=StepResult(z.state.values,0.,'failed',z.span,(),candidate[1].event,'application refused')
    rt.finish(retry,[(z,failed,candidate[2])])
    assert db.state(k).version==0
    ok=rt.issue([k]);step,res,read=port.run(ok[1],ok[2],rt.log)[0]
    assert step.input_hash==z.input_hash
    okmsg=envelope(step,res)
    check('old_attempt',msg)
    check('accept',okmsg,step)
    check('duplicate',okmsg,step)
    assert mem.give(step.lease,read)and rt.plans.put(ok[3],[step.lease],[read])
    row=db.pending()[0]
    assert db.send_one(row)==1 and db.send_one(row)==0
    results['conflict']=blocked(lambda:db.send_one((*row[:3],'{}')))
    cancel=rt.issue([j])
    t0,candidate,reply=port.run(cancel[1],cancel[2],rt.log)[0]
    assert db.revoke(t0.lease,True)==1
    check('cancel',envelope(t0,candidate),t0)
    assert mem.give(t0.lease,reply)and rt.plans.put(cancel[3],[t0.lease],[reply])
    assert db.state(j).version==1 and rt.complete()=={'A':'cancelled'}
    evidence=rt.report()
    rt.close()
    plans=Plans(rt.log,1)
    token=plans.take(p,[l])
    another=replace(p,signature=(r.model,'r2',*p.signature[2:]))
    assert plans.take(another,[other.lease])is None
    assert not plans.put(token,[other.lease],[immediate(other.lease,'last-read')])
    assert plans.put(token,[l],[last])
    new=plans.take(another,[other.lease])
    assert new and plans.put(new,[other.lease],[immediate(other.lease,'last-read')])
    results['invalid']=blocked(lambda:Requests([replace(r,derivative='path')],d))
    results['repeat']=blocked(lambda:Requests([r,r],d))
    return dict(checks=results,events=evidence,unchanged=s.input_hash,
                generations=[l.generation,z.lease.generation,step.lease.generation])

def version(port,seed):
    r=jobs(seed)[0];a=replace(r,members=(0,),frames=1)
    b=replace(a,rid='D',version='r2')
    rt=Runtime([a,b],{a.model:port});rt.execute()
    info=rt.report();rt.close()
    assert info['waves']==[['A0'],['D0']]
    q=info['frames']['D0/1']
    v=sum(q['draw'])/4
    assert q['values']==[8.+v,v]
    return info

def restart(seed,expected):
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    trials={}
    for n,cut in enumerate(('inside','stored','remote'),71):
        path=Path(cut)
        run=subprocess.run([sys.executable,Path(__file__).resolve(),path,str(seed)],env=env,timeout=120)
        assert run.returncode==n
        jobs0=jobs(seed)
        ports={'two-field':Weather('cpu')}
        rejected=blocked(lambda:Runtime(jobs(seed+1),ports,path=path))
        rt=Runtime(jobs0,ports,path=path)
        db=rt.store
        before=dict(states={k.name:s._asdict()for k,s in db.all().items()},pending=len(db.pending()),
                    acknowledged=len(db.acked()),visible=len(db.frames()),round=db.tick)
        rt.execute()
        q=rt.report()
        assert q['frames']==expected and set(q['status'].values())=={'delivered'}
        trials[cut]=dict(code=n,before=before,after=q,rejected=rejected)
        rt.close()
    return trials
if __name__=='__main__':
    path=Path(sys.argv[1])
    rt=Runtime(jobs(int(sys.argv[2])),{'two-field':Weather('cpu')},path=path)
    rt.execute(path.name)
    raise AssertionError('missed cut')
