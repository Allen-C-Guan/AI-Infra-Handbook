"""Break numerical, authority, accounting and restart assumptions one at a time."""
from benchmark import *
import subprocess,sys
def blocked(f,exc=ValueError):
    try:f()
    except exc as e:return str(e)
    raise AssertionError('expected refusal')
def ticket_test(worker,seed):
    a=weather('A',1,2,seed)
    k=Key('A',0)
    q=Service((a,),worker,'budget',trace=True)
    arrived=Event();allow=Event()
    try:
        q.start([k],gate=(arrived,allow));assert arrived.wait(60)
        old=q.tickets[worker.uid][0][0].lease
        assert q.db.revoke(old)==1
        forbidden=blocked(lambda:q.start([k]),RuntimeError)
        assert q.mem.owns(old)
        q.start([None,k])
        pressure=[q.budget.used,len(worker.pending),q.db.state(k).attempt]
    finally:allow.set()
    packets,x,_=q.finish()
    assert x==['obsolete']
    _,y,_=q.finish()
    assert y==['accept']
    q.db.end_round();q.start([k])
    s,m,e=packets[0]
    stale=q.db.decide(s,m,q.mem)
    assert stale=='slot'
    q.finish();truth0=oracle((a,))['records']
    verify((a,),q.db.frames(),truth0)
    assert not q.mem.now and q.budget.used==0
    r=dict(forbidden=forbidden,held=pressure,peak=q.budget.peak,
           late=x,retry=y,replay=stale,log=q.log.items,answers=q.db.frames())
    q.close()
    return r
def safety(worker,seed):
    work=(weather('A',1,1,seed),);k=Key('A',0)
    q=Service(work,worker,'budget',cap=136,trace=True)
    low=blocked(lambda:q.start([k,None]),MemoryError)
    assert q.db.state(k).attempt==0
    underestimate=blocked(lambda:q.start([k],under=8),MemoryError)
    assert q.budget.used==0 and not q.mem.now and q.db.state(k).attempt==1
    q.start([k]);l=q.tickets[worker.uid][0][0].lease
    assert q.db.revoke(l,cancel=True)
    _,verdict,_=q.finish()
    assert verdict==['obsolete']and not q.db.frames()and not q.mem.now and q.budget.used==0
    terminal=q.desk.complete('A',q.db.acked(),[k])
    assert terminal=='cancelled'
    result=dict(cap=low,estimate=underestimate,log=q.log.items,status=terminal,peak=q.budget.peak)
    q.close()
    return result
def negatives(worker,seed):
    r=force_req(seed)
    refusals={}
    for k,a in [('full',replace(r,derivative='trajectory')),('none',replace(r,derivative='none')),
                ('units',replace(r,outputs=('force','energy'))),('dtype',replace(r,precision='bf16')),
                ('version',replace(r,version='e2'))]:
        refusals[k]=blocked(lambda:Requests((a,),catalog_ports()))
    outages={}
    for which in ['slot','neighbor','geometry']:
        work=streams(seed)['known' if which=='slot' else 'mixed']
        q=Service(work,worker,'budget',trace=True,stale=which)
        q.execute()
        out=q.db.frames();ref=oracle(work)['records']
        v=next(k for k,p in out.items()if p['draw']!=ref[k]['draw']or max(abs(a-b)for a,b in zip(p['values'],ref[k]['values']))>2e-5)
        blocked(lambda:verify(work,out,ref),AssertionError)
        outages[which]=dict(first=v,truth=ref[v],wrong=out[v],materials=q.inputs.stats())
        q.close()
    return dict(refusals=refusals,errors=outages)
def diagnose(dev,seed):
    w=Executor(dev)
    try:
        q=dict(tickets=ticket_test(w,seed),safety=safety(w,seed),negative=negatives(w,seed))
    finally:w.close()
    # A separate owner with room for one stable stage instead of two.
    w=Executor(dev,144)
    try:
        work=(weather('A',2,2,seed),)
        q['replace']=[]
        for mode in ['budget','accelerated','budget','accelerated']:
            v=serve(w,mode,work,oracle(work)['records'],True)
            q['replace'].append([v['workspaces'],v['steps'][0]['meta'],v['frames']])
    finally:w.close()
    return q
def crashwork(seed):
    return tuple(replace(mesh_req(k,seed),arrival=0)for k in 'CD')
def break_child(folder,seed,cut):
    # Kill on frame 2 of the left member after a successful two-row round.
    assert cut in ('candidate','inside','stored','remote')
    worker=Executor('cpu');work=crashwork(seed)
    s=Service(work,worker,'fixed',path=folder)
    s.start([Key('C',0),Key('D',0)])
    s.finish();s.db.end_round()
    s.execute(cut)
    raise AssertionError('child did not exit')
def restart(folder,seed):
    folder.mkdir()
    work=crashwork(seed)
    q={};ref=oracle(work)['records']
    for i,cut in enumerate(['candidate','inside','stored','remote']):
        p=folder/cut
        call=[sys.executable,str(Path(__file__).resolve()),str(p),str(seed),cut]
        child=subprocess.run(call,timeout=90)
        assert child.returncode==70+i
        worker=Executor('cpu')
        try:
            v=Service(work,worker,'fixed',path=p,trace=True)
            pre=dict(states={k.name:s for k,s in v.db.all().items()},pending=[sent_address(x)for x in v.db.pending()],
                 remote=list(v.db.frames()),acks=sorted(sent_address(x)for x in v.db.acked()),round=v.db.tick)
            v.execute()
            frames=v.db.frames()
            verify(work,frames,ref)
            assert len(v.db.acked())==6 and len(frames)==6
            # A second sender with the same key but a different value must fail.
            row=v.db.db.execute('SELECT rid,member,frame,body FROM outbox ORDER BY rowid LIMIT 1').fetchone()
            conflict=blocked(lambda:v.db.send_one((*row[:3],'{}')))
            assert v.db.frames()==frames
            q[cut]=dict(returncode=child.returncode,pre=pre,log=v.log.items,final=frames,conflict=conflict)
            v.close()
        finally:worker.close()
    return q
if __name__=='__main__':
    t.set_num_threads(1)
    break_child(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
