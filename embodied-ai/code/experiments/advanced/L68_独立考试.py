"""One sealed cohort, deterministic protocol. Timings are from the local serial harness only."""
from bowl_protocol import *
from L67_接管与更新 import read,options,check_fit
from time import perf_counter_ns
from collections import Counter
from statistics import mean
LOCK=S/'L68-lock.json'
SCORE=S/'L68.json'
REPORT=S/'L68-report.json'
def new(path,obj):
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2 if path!=SCORE else None);f.write('\n')
def setup():
    c=read(S/'L65-contract.json')
    assert c==contract()
    w=read(S/'L67-weights.json')
    assert read(S/'L67.json')['weights']==sha(w)
    assert len(set.union(*(set(x) for x in DOMAINS.values())))==sum(map(len,DOMAINS.values()))
    return dict(protocol=sha(c),weights=sha(w),candidates={k:options(w,k) for k in [c['baseline']]+c['alternatives']},
                sources={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                         for name in [Path(__file__).name,'bowl_protocol.py','bowl_scene.py','L67_接管与更新.py']},
                dev=sha(read(S/'L67.json')),engine='3.5.0',review='one batch after development only',
                order='rotate four methods by row index',interval='paired family percentile .025,.975 linear interpolation',
                main='fit+skill minus none',controls='skill minus none; fit+skill minus skill; fit+skill minus all+skill',
                rule='lower endpoint >= required_gain vs none AND observed layer drops <= respective limits vs none',
                report_cost='capped physical steps, including failures; wall from act only; no wall-time gate',
                extra='diagnostic cap of 600 steps, no reselection')
def collect(lock):
    import mujoco
    assert mujoco.__version__==lock['engine']
    ks=list(lock['candidates'])
    rows={k:[] for k in ks}
    for j,case in enumerate(bank('exam')):
        for k in ks[j%4:]+ks[:j%4]:
            start=perf_counter_ns()
            r=act(case,lock['candidates'][k])
            wall=perf_counter_ns()-start
            rows[k].append(dict(result=r,wall_ns=wall,digest=sha(r)))
    return dict(lock=sha(lock),rows=rows)
def q(v,a):
    v=sorted(v)
    z=(len(v)-1)*a
    i=int(z)
    return v[i]+(z-i)*(v[min(i+1,len(v)-1)]-v[i])
def boot(scores,indices):
    def avg(v):return sum(v)/len(v)
    vals=[avg([scores[i] for i in idx]) for idx in indices]
    return [round(v,7) for v in [avg(scores),q(vals,.025),q(vals,.975)]]
def weighted(v):return sum(w*x for w,x in zip(RATES,v))
def check(d):
    lock=read(LOCK)
    assert setup()==lock and d['lock']==sha(lock)
    c=contract()
    rows=d['rows']
    assert list(lock['candidates'])==list(rows)
    n=len(DOMAINS['exam'])
    rng=random.Random(c['bootstrap_seed'])
    indices=[[rng.randrange(n) for _ in range(n)] for _ in range(c['resamples'])]
    summary={}
    matrix={}
    for k,items in rows.items():
        r=[t['result'] for t in items]
        assert [t['key'] for t in r]==[[a['family'],a['layer']] for a in bank('exam')]
        assert len(r)==4*n
        for t,a in zip(r,items):
            verify(t)
            assert a['wall_ns']>0 and a['digest']==sha(t)
            assert t['request']==dict(observation=t['request']['observation'],**lock['candidates'][k])
            # Independent expression of the joint predicate on measured evidence.
            u=t['physical']
            assert u['released']==(not u['states'][-1][-1]) and u['grasp']==u['states'][2][-1]
            assert u['steps']==u['states'][-1][1]+80
            assert all(math.isfinite(x) for x in u['end'])
            ok=(u['steps']<=720 and u['grasp'] and u['lifted'] and not u['contact'] and u['released']
                and abs(u['end'][0]*1000-u['target'])<=12 and abs(u['end'][2]-.02)<=.002)
            assert ok==t['result']['success']
        y=[int(t['result']['success']) for t in r]
        matrix[k]=[y[j:j+4] for j in range(0,len(r),4)]
        cost=[min(LIMIT,t['physical']['steps']) for t in r]
        rate=boot([weighted(v) for v in matrix[k]],indices)
        small=[judge(t['physical'],600) for t in r]
        summary[k]=dict(layers=list(map(sum,zip(*matrix[k]))),passed=sum(y),weighted=rate,
                        reasons=dict(Counter(t['result']['reason'] for t in r)),
                        steps=sum(cost),success_steps=sum(a*b for a,b in zip(cost,y)),max_steps=max(cost),
                        target_steps=round(mean(weighted(cost[j:j+4]) for j in range(0,len(r),4)),5),
                        cap600=dict(Counter(t['reason'] for t in small)),wall_ms=round(sum(t['wall_ns'] for t in items)/1e6,3))
    def compare(ka,kb):
        diffs=[[a-b for a,b in zip(x,y)] for x,y in zip(matrix[ka],matrix[kb])]
        effects=[weighted(v) for v in diffs]
        interval=boot(effects,indices)
        layers=[boot(v,indices) for v in zip(*diffs)]
        return dict(gains=sum(x.count(1) for x in diffs),losses=sum(x.count(-1) for x in diffs),
                    weighted=interval,by_layer=layers,family=sorted(Counter(round(x,6) for x in effects).items()))
    contrasts={a+' vs '+b:compare(a,b) for a,b in [('fit+skill','none'),('skill','none'),('fit+skill','skill'),('fit+skill','all+skill')]}
    t=contrasts['fit+skill vs none']
    gates=[t['weighted'][1]>=c['required_gain'],t['by_layer'][0][0]>=-c['max_clean_loss'],
           all(v[0]>=-c['max_layer_loss'] for v in t['by_layer'])]
    return dict(lock=sha(lock),records=sha(d),family_count=n,methods=summary,contrasts=contrasts,gates=gates,passes=all(gates))
if __name__=='__main__':
    if 'lock' in sys.argv:
        assert not SCORE.exists()
        check_fit(read(S/'L67-weights.json'))
        new(LOCK,setup())
        print('frozen',sha(read(LOCK)))
    elif 'run' in sys.argv:
        assert not SCORE.exists() and not REPORT.exists()
        lock=read(LOCK)
        assert lock==setup()
        new(SCORE,collect(lock))
        report=check(read(SCORE))
        new(REPORT,report)
        print('complete',report['gates'])
    elif '--records' in sys.argv:
        assert json.loads(json.dumps(check(read(SCORE))))==read(REPORT)
        print('recomputed',read(REPORT)['gates'])
    else:raise SystemExit('lock / run / --records')

