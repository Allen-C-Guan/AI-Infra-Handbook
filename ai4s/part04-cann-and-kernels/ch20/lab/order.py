"""Isolated negative example. No data leaves the test buffer until a final wait."""
from device import *
def main(root,seed):
    dev,wait,meta=setup(True);root=Path(root).resolve()
    lib=library(root)
    host=make('skew')
    src=host[0].to(dev)
    truth=reference(host)[0]
    box=Bound(lib,'skew','cut32',src,1)
    wait()
    def cached():
        # Intentional submission-order bug. The cached pointer bypasses queue draining.
        box.y.zero_()
        if box.launch(*box.args,1,0):raise RuntimeError('cached')
    def get():
        box.run(1)
    def barrier():
        box.y.zero_();wait()
        if box.launch(*box.args,1,0):raise RuntimeError('after wait')
    jobs=dict(cached=cached,property=get,barrier=barrier)
    keys=list(jobs);rng=random.Random(seed);samples=[]
    def run(k):
        box.y.fill_(17.);wait()
        jobs[k]();wait()
        z=box.y.cpu()
        return 'correct' if t.equal(z,truth)else 'zero' if not z.any()else 'other'
    # The first zero_ is deliberately before warmup.
    cold=run('cached')
    print('COLD',cold,flush=True)
    for _ in range(100):
        rng.shuffle(keys)
        for k in keys:samples.append([k,run(k)])
    from collections import Counter
    stats={k:dict(Counter(status for tag,status in samples if tag==k)) for k in keys}
    print('OUTCOMES',stats,flush=True)
    assert all(stats[k]==dict(correct=100)for k in ['property','barrier'])
    # Place an independent burst of host work before each zero. Look for a reordered pair.
    aux=t.full_like(box.y,1.)
    def stress(k):
        for _ in range(12):aux.add_(1.)
        jobs[k]()
    stress_cases={k:(lambda tag=k:stress(tag))for k in keys}
    stressed=[]
    for _ in range(40):
        rng.shuffle(keys)
        for k in keys:
            box.y.fill_(17.);wait()
            stress_cases[k]();wait()
            z=box.y.cpu()
            status='correct' if t.equal(z,truth)else 'zero' if not z.any()else 'other'
            stressed.append([k,status])
            if k!='cached':assert status=='correct'
    print('STRESS',Counter((k,v)for k,v in stressed),flush=True)
    capture=profile(stress_cases,root/'order',20,seed)
    for k in keys:
        print('WINDOWS',k,Counter(tuple(v['Type']for v in w['tasks'] if v['Type'] in ('ZerosLike','parcel_sum'))for w in capture['windows'] if w['case']==k),flush=True)
    # Keep the same object alive even when observing a wrong order. Check the final known-good write.
    assert run('barrier')=='correct'
    accept(box.box,truth)
    save(root/'order.json',dict(about=meta,queue=os.getenv('TASK_QUEUE_ENABLE','unset'),stats=stats,
          trials=samples,seed=seed,cold=cold,stressed=stressed,profile=capture))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
