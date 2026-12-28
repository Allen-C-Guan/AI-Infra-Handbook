"""Developer-only interventions. Measurements after a training failure are privileged."""
from bowl_protocol import *
from statistics import median
from time import perf_counter_ns
P=S/'L66.json'
RULE='按标记先纠偏十毫米'
METHODS=['none','prompt','note','skill','reversed','note+skill']
def canonical_bytes(obj):return len(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def build(learn):
    notes=[]
    assert [t['key'] for t in learn]==[[c['family'],c['layer']] for c in bank('learn')]
    for t in learn:
        verify(t)
        if t['result']['reason']!='miss':continue
        obs=t['request']['observation']
        inspected=t['physical']['states'][1][5]*1000
        notes.append(dict(source=t['key'],camera=obs['camera'],mark=obs['mark'],revision=1,
                          value=round(inspected-t['action']['pick'],6)))
    return notes
def retrieve(notes,o,ver=1):
    subset={}
    for t in notes:
        if (t['revision'],t['camera'],t['mark'])!=(ver,o['camera'],o['mark']):continue
        src=tuple(t['source'])
        if src in subset and t!=subset[src]:return None,'conflict'
        subset[src]=t
    if len(subset)<4:return None,'sparse'
    return median(t['value'] for t in subset.values()),'hit'
def opts(notes,obs,k):
    a={}
    if 'skill' in k:a['skill']=True
    if k=='prompt':a['prompt']=RULE
    if k.startswith('note') or k=='reversed':
        value,status=retrieve(notes,obs)
        if value is not None:a['note']=(-1 if k=='reversed' else 1)*value
    return a
def work():
    import mujoco
    learn=[act(c,{}) for c in bank('learn')]
    notes=build(learn)
    cases=bank('dev')
    obs=[public(c,'stub') for c in cases]
    rows={}
    for k in METHODS:
        rows[k]=[act(c,opts(notes,o,k)) for c,o in zip(cases,obs)]
    # Balanced host timing, measuring just selection of request options, not a model.
    times={k:[] for k in METHODS}
    for j in range(32):
        for k in METHODS[j%6:]+METHODS[:j%6]:
            t0=perf_counter_ns()
            for _ in range(10):
                for o in obs:opts(notes,o,k)
            times[k].append((perf_counter_ns()-t0)/(10*len(obs)))
    return dict(engine=mujoco.__version__,contract=sha(contract()),learn=learn,notes=notes,rows=rows,host_ns=times)
def wins(rows):return [int(t['result']['success']) for t in rows]
def test(d):
    notes=build(d['learn'])
    assert notes==d['notes'] and d['contract']==sha(contract())
    assert all(set(t['request'])=={'observation'} for t in d['learn'])
    assert set(d['rows'])==set(METHODS)
    a=notes[0]
    o=dict(camera=a['camera'],mark=a['mark'])
    assert retrieve(notes+[a],o)==retrieve(notes,o)
    assert retrieve(notes+[dict(a,value=a['value']+1)],o)[1]=='conflict'
    for v,cam in [(2,'rev1'),(1,'rev2')]:
        assert retrieve(notes,dict(o,camera=cam),v)[0] is None
    assert retrieve(notes,o)[1]=='hit'
    try:build(d['learn'][:-1]+d['rows']['none'][:1])
    except AssertionError:pass
    else:raise AssertionError('development leaked into memories')
    for m in [-1,0,1]:
        rows=[n for n in notes if n['mark']==m]
        print('mark',m,len(rows),'notes',retrieve(notes,dict(o,mark=m)),sorted(t['value'] for t in rows))
    base=d['rows']['none']
    for k,rows in d['rows'].items():
        assert [t['key'] for t in rows]==[[c['family'],c['layer']] for c in bank('dev')]
        for r in rows:
            verify(r)
            ob=r['request']['observation']
            assert r['request']==dict(observation=ob,**opts(notes,ob,k))
        assert len(d['host_ns'][k])==32 and min(d['host_ns'][k])>0
        s=wins(rows)
        delta=[u-v for u,v in zip(s,wins(base))]
        print(k,[sum(s[i::4]) for i in range(4)],sum(s),'+',delta.count(1),'-',delta.count(-1),
              'bytes+',sum(canonical_bytes(b['request'])-canonical_bytes(a['request']) for a,b in zip(base,rows)),
              'ns',median(d['host_ns'][k]),'steps',sum(t['physical']['steps'] for t in rows))
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else work()
    test(d)
    if not records:P.write_text(json.dumps(d,ensure_ascii=False)+'\n')
