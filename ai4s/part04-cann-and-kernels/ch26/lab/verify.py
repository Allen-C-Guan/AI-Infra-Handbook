import os,sys,re,collections
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
trial=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root/'lab'))
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
from ops import *
from exam import catalogue,full_case
from metrics import mapping
from decisions import report,paired
from run import base,board
from direct import snapshot
t.set_num_threads(1)
names=set(base)|set(board)|{'twins'}
def read_all(d):return {p.stem:load(p)for p in d.glob('*.json')if p.name!='ge_check_op.json'}
assert len(names)==22
def sig(name):return sha(Path('lab',name).read_bytes())
def build(data):
    assert len(data['build'])==6
    assert all(sig(k)==v for k,v in data['source'].items())
def compare_metrics(g):
    for kind,table in g.items():
        assert kind in ('pipe','memory')
        assert len(table['records'])==168 and len(table['order']['sequence'])==168
        last=0;counts=collections.Counter()
        for seq,row in zip(table['order']['sequence'],table['records'],strict=True):
            assert seq==[row['turn'],row['pattern'],row['tag']]
            counts[(row['turn'],row['pattern'],row['tag'])]+=1
            assert [z['OP Type']for z in row['tasks']]==mapping[seq[2]]
            for u in row['tasks']:
                assert D(u['Task Start Time(us)'])>=last and D(u['Task Duration(us)'])>0
                last=D(u['Task Start Time(us)'])
                assert int(u['Block Num'])==64
                for c in (['aiv_mte2_ratio','aiv_mte3_ratio','aiv_vec_ratio']if kind=='pipe'else ['aiv_main_mem_read_bw(GB/s)']):
                    assert math.isfinite(float(u[c]))
        assert len(counts)==168
        assert sum(len(v['tasks'])for v in table['records'])==189
def timing_check(v,reps):
    assert v['warm']>0 and v['repeat']==1 and len(v['orders'])==reps
    keys=sorted(v['median'])
    assert sorted(v['first'])==keys==sorted(v['samples'])
    for order in v['orders']:assert sorted(order)==keys
    for k,u in v['samples'].items():
        assert len(u)==reps and v['median'][k]==st.median(t1 for t0,t1 in u)
        assert all(0<=t0<=t1 and math.isfinite(t1)for t0,t1 in [*u,v['first'][k]])
def trace(v,n):
    windows=v['windows']
    assert set(collections.Counter(w['case']for w in windows).values())=={n}
    for i,u in enumerate(windows):
        if i:assert D(u['left'])>=D(windows[i-1]['right'])
        for op in u['tasks']:
            assert D(u['left'])<=D(op['start'])and D(op['start'])+D(op['Duration(us)'])<=D(u['right'])+D('.02')
    return windows
def check_direct(d):
    build(d['build'])
    for label,items in d['cases'].items():
        assert len(items)==33
        p=Plan(boundaries(label)).split()
        for c in [1,3,17]:
            data=make(label,c,1);y,dx=reference(data)
            unfilled=y.clone();unfilled[p.cut::8]=-4093.
            partial=t.stack([sample[start:end].sum(0)for sample in data[0].view(c,E,F)
                      for block in p.assign()for r,start,end,j in block if j>=0])
            for case,r in items.items():
                copies,tag,row=case.split('/')
                if int(copies)!=c:continue
                assert r['y']==digest(y) and r['dx']==digest(dx)and r['protected']==320
                if int(row)==-1:
                    assert r['initial'] is None and r['tmp']==digest(t.full_like(partial,-4093.))
                else:
                    assert int(row)==p.cut and r['initial']==digest(unfilled)and r['tmp']==digest(partial)
def timings(z,count):
    for k,tm in z.items():timing_check(tm,count)
def inspection(d,book):
    if 'schedule'in d:
        r=d['schedule']
        for k,v in plan_checks().items():assert json.loads(json.dumps(v))==r[k]
        assert r['plans']['skew']['hex']=='8c8a892808030100'
        assert r['plans']['skew']['sweep']['64']['peak']==[392,140,140]
    if 'direct'in d:check_direct(d['direct'])
    if 'twins'in d:
        r=d['twins']['targets'];assert len(r)==2
        for label,v in r.items():
            assert len(v['cases'])==33 and len({str(u['args'])for u in v['cases']})==33
            for u in v['cases']:
                a=u['args'];c=a[3]
                assert list(map(int,u['match'][:8]))==[*a,c*296,c*5180,320]
    if 'inventory'in d:
        v=d['inventory'];build(v['build'])
        assert all(sig(k)==s for k,s in v['src'].items())
        assert '950DT'in v['about']['device']and not v['hf32']
        if 'twins'in d:
            for target,key in [('Ascend910B1','ascend910B1'),('Ascend950PR_9599','ascend950pr_9599')]:
                assert d['twins']['targets'][target]['binary']==v['build']['build']['cpu/cpu_'+key]
        if 'ge_call'in d:assert d['ge_call']['binary']==v['libs']['ge_bridge.so']
    for src in ['board_exam','host_exam']:
        if src not in d:continue
        r=d[src]
        assert len(r['errors'])==20
        assert r['table']['recv26::reduce']['PrivateUse1']==(src=='board_exam')
        for case in catalogue():
            for kind in ([t.float32]if src=='board_exam'else[t.float32,t.float64]):
                for st0 in [False,True]:
                    sample=full_case(case,'cpu',st0,kind)
                    hit=r['fixtures'][f"{case['name']}/{kind}/{int(st0)}"]
                    for key in ('loss','outputs','route'):assert sample[key]==hit[key]
        assert len(r['derivatives']['results'])==6
        assert r['derivatives']['previous']!=r['derivatives']['next']
        for v in r['derivatives']['results'].values():
            assert v['slope']==v['finite']==-39.
            assert v['hvp']==r['fixtures']['device37/torch.float32/0']['outputs'][-1]
        for report0 in r['checks'].values():
            for k,v in report0.items():
                if k=='test_autograd_registration'and src=='board_exam'and v!='SUCCESS':assert v[0]=='NotImplementedError'
                else:assert v=='SUCCESS'
    for name in ['board','host']:
        if name not in d:continue
        r=d[name]
        for c,v in r['records'].items():
            gold=[digest(x)for x in reference(make('skew',int(c)))]
            assert all(item['answer']==gold for item in v['cold'].values())
            timings(v['times'],19)
        if name=='board':
            for w in trace(r['events'],3):
                if book:
                    k=w['case']
                    kinds=[z['Type']for z in w['tasks']]
                    if k in ('lengths','offsets'):
                        assert not kinds and sum(z[0]=='AscendCL@aclrtMemcpy'for z in w['host'])==8
                    if k=='index':assert 'InplaceIndexAdd'in kinds
                    if k=='scatter':assert 'ScatterAdd'in kinds
                    if k=='own':assert kinds==['ReceiverTree','JoinFour','ReturnPage']
    if 'metrics'in d:compare_metrics(d['metrics'])
    if 'trials'in d:
        r=d['trials'];assert len(r['records'])==7
        for label,v in r['records'].items():
            timings(v['times'],31)
            name,c=label.split('_')
            assert [digest(x)for x in reference(make(name,int(c),2))]==v['answers']
            for z in v['peak'].values():
                assert len(z)==11
                for top,held,end in z.values():assert top>=held>0 and end==0
        for w in trace(r['events'],5):
            if w['case']in mapping:
                assert [q['Type']for q in w['tasks']]==mapping[w['case']]
    if 'choice'in d:
        z=d['choice']
        runs=[load(root/'work'/name/'trials.json') for name in ('first','second')]
        assert z['policy']==report(*runs)
        assert z['stop']['calls']==['entered']
    if 'reverse'in d:
        r=d['reverse']
        for name,v in r['cases'].items():
            timing_check(v['times'],31);timing_check(v['standalone'],31)
            assert len({i['sha'] for i in v['hvp'].values()})==1
        for w in trace(r['events'],5):
            if w['case']in ('line','fan','take'):
                assert [x['Type'] for x in w['tasks']]==['ReceiverPage',dict(line='ReturnPage',fan='FanBack',take='GatherV2')[w['case']]]
    if 'streams'in d:
        r=d['streams'];timing_check(r['times'],23);s=r['stress']
        assert s['gap']==45 and len(s['tested'])==12 and s['separate'] and s['stream_ids'][0]!=s['stream_ids'][1]
        for u in s['tested']:assert u['result']==digest(reference(make('skew',128,u['i']+8))[0]+1)
        for w in trace(r['events'],3):
            assert len({a['Stream ID']for a in w['tasks']})==1
    if 'retire'in d:
        r=d['retire']['records'];assert len(r)==6
        for v in r:
            assert not (v['same']and not v['event'][0])
            if book and v['repetitions']:assert v['event']==[False,False]and v['later']
    if 'replay'in d:
        for c,q in d['replay']['cases'].items():
            for k,v in q.items():
                if k=='events':trace(v,2);continue
                timing_check(v['times'],23)
                assert v['count']==4 and v['aliases'] and v['stale']==v['second'] and v['first']!=v['second']
                assert 'topology'in v['refusal']
            if c=='512' and book:
                for w in q['events']['windows']:
                    if w['case']=='fan_owned':assert sum(z['Type']=='TensorMove' for z in w['tasks'])==4
    if 'arrival'in d:
        r=d['arrival'];trace(r['events'],3)
        for k,v in r['cases'].items():
            for tag in ['host','resident','permuted']:timings(v[tag],23)
            assert v['bad']>0
        assert r['cases']['2048']['bad']==71.375
    if 'graphs'in d:
        r=d['graphs']['cases']
        if book:assert r['raw']['failure']=='forward'
        for k in ['aot','native','mapping']:
            v=r[k]
            assert len(v['front'])and v['outputs']!=v['new']
            timing_check(v['clock'],19)
            if k=='mapping':assert v['hit']==['reduce','pull']
            for w in trace(v['events'],2):
                if book and w['case']=='compiled':
                    types=[u['Type']for u in w['tasks']]
                    if k=='mapping':assert 'InplaceIndexAdd'in types and 'GatherV2'in types and 'ReceiverTree'not in types
                    if k=='aot':assert types==['ReceiverTree','JoinFour','ReturnPage']
    if 'inside'in d:
        r=d['inside']
        if book:
            assert r['failure']=='RuntimeError'and [v[0]for v in r['launches']]==[1,3]
        elif 'failure'in r:print('isolated diagnostic',r['reason'][:100])
    if 'ge_call'in d:
        r=d['ge_call'];assert r['paths']==['cpp','cpp']and len(r['programs'])==2 and len(r['cases'])==3
        timing_check(r['clock'],19)
        for tag,v in zip([0,51,27],r['cases']):
            assert v['results']==[digest(x)for x in reference(make('skew',1,tag))]
        for w in trace(r['events'],3):
            if book:assert [z['Type']for z in w['tasks']]==['recv26graph__page','recv26graph__adj']
        if book:
            assert len(r['generated'])==2 and all(any('callBoxed'in l for l in v['evidence'])for v in r['generated'].values())
    if 'step'in d:
        r=d['step'];trace(r['events'],2)
        for v in r['cases'].values():
            j,grad,slope=v['derivative']
            assert abs(grad-slope)<1e-8
            timings(v['times'],19)
            for k,e in v['errors'].items():assert len(e)==5 and max(x[0]for x in e)<5e-5
    if 'accuracy'in d:
        r=d['accuracy']
        assert r['nonfinite']['matrix']==list(range(8))and r['nonfinite']['page']==[1]
        assert r['cancel']['135']['by_row'][5:7]==[2**24,-(2**24)]
        assert r['cancel']['134']['expected']==1.0
        assert r['deterministic']=='native'
        if book:
            row=r['cancel']['40']['values'];assert row['serial']==0 and row['page']==1
    if 'industry'in d:
        r=d['industry'];assert len(r['cases'])==5
        for k,v in r['cases'].items():
            if 'trials'in d:assert v['inputs']==d['trials']['records'][k]['input']
            timings(v['times'],23)
            if book:assert not any(g['natural_grad'] for g in v['grad'].values())
        for w in trace(r['events'],3):
            if book:assert any('SegmentCsrKernelEntry'in z['Type']for z in w['tasks'])

if trial:
    fresh=read_all(trial)
    assert fresh and fresh.keys()<=names
    for f in trial.glob('*-detail'):
        assert f.name[:-7]in fresh and load(f/'result.json')==fresh[f.name[:-7]]
    inspection(fresh,False)
    if (trial/'binary').is_dir()and 'inventory'in fresh:
        assert fresh['inventory']['build']==snapshot(trial/'binary')
else:raise SystemExit('python lab/verify.py OUTPUT_DIR')
print('Verified',trial)
