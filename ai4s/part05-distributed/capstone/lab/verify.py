"""Inspect a fresh output directory. No device or torch needed."""
import hashlib,sys,re
from collections import Counter
from evidence import *

if not __debug__:raise RuntimeError("enable assertions")
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def programs():
    return {p.name:sha(p)for p in [root/(k+'.py')for k in ('check','bench','window','observe','reference','transport','layer','run')]+[root.parents[1]/'ch31/lab/world.py']}
def audit_clock(cases,board,kind):
    times=cases[0]['times']; keys=set(times['first'])
    reps=7 if not board else (13 if kind=='bench' else 21)
    for a in cases:
        z=a['times']
        assert z['orders']==times['orders'] and len(z['orders'])==reps
        assert all(set(v)==keys and len(v)==len(keys)for v in z['orders'])
        assert set(z['first'])==set(z['samples'])==keys==set(a['checks'])
        assert z['warm']==(3 if kind=='bench'else 4)
        for k in keys:
            assert len(z['samples'][k])==reps
            assert all(0<=x<=y<math.inf for x,y in [z['first'][k],*z['samples'][k]])
            if board and kind=='bench':
                peak,held,left=a['peak'][k]
                assert peak>=held>=0 and peak>=left
    return keys
def numeric(rec,shapes,valid=True):
    assert len(rec['errors'])==len(rec['values'])==len(shapes)
    assert [v['shape']for v in rec['values']]==shapes
    assert all(0<=v<math.inf and (not valid or v<2e-5)for v in rec['errors'])
    for v in rec['values']:
        assert v['bytes']==4*math.prod(v['shape']) and v['dtype']=='torch.float32'
        assert len(v['sha'])==64 and all(math.isfinite(m)for m in v['head'])
def splits(n):return [n//4+int(i<n%4)for i in range(4)]
def geometry(p,summary):
    h,w,c,k,n=[p[q]for q in ['h','w','c','k','n']]
    x,y=splits(w),splits(h)
    m=[[a*b*c for b in y]for a in x]
    a=sum(sum(v)-v[i]for i,v in enumerate(m))
    f=1+(n if p['every']else 1)
    assert summary['one']==a and summary['rows']==m
    assert summary['horizontal']==8*c*h and summary['vertical']==6*w*c
    b=None
    if c>=4:
        z=[[a*b*h for b in splits(c)]for a in x]
        assert z==summary['channels']
        b=f*(h*w*c-sum(v[i]for i,v in enumerate(z)))
    assert summary['offrank']=={'return':n*(2*a+8*c*h),'each':n*(2*a+6*c*w),
                               'stay':f*a+n*6*c*w,'partial':n*8*c*h,'channel':b}
    assert summary['reduced_input_per_rank']=={'partial':n*h*c*(2*k-1),'channel':n*h*w if c>=4 and p['cross'] else 0}
def inspect_cases(rs,kind,board):
    assert len(rs[0]['cases'])=={'check':5,'bench':14,'window':2}[kind]
    for label in rs[0]['cases']:
        group=records(rs,label)
        p=group[0]['case']
        h,w,c,k,n=[p[q]for q in ['h','w','c','k','n']]
        assert all(v['case']==p for v in group)
        keys=audit_clock(group,board,kind)if kind!='check' else None
        for i,v in enumerate(group):
            if kind=='window':
                assert len(keys)==9
                for name,z in v['checks'].items():
                    shape=[c,h//4,w]if name!='comm'else [2 if i in (1,2)else 1,c,w]
                    numeric(z,[shape])
                continue
            geometry(p,v['overview' if kind=='check'else 'account'])
            shape=[c,h,splits(w)[i]]
            count=n if p['every']else 1
            train=not p['every'] if kind=='check'else v['train']
            shapes=[shape]*count+([[],shape,[4],[4]]if train else [])
            results=v['good' if kind=='check'else 'checks']
            for rec in results.values():
                numeric(rec,shapes)
                if train:
                    wt=[.5,.125,-.0625,.25]
                    for a,b,z in zip(wt,rec['values'][-2]['head'],rec['values'][-1]['head']):
                        assert abs(a-.25*b-z)<1e-6
            if kind=='check':
                assert len(results)==(23 if c>=4 else 21)
                if train:assert abs(v['direction']['ad']-v['direction']['finite'])<1e-8
                if label in ('first','two'):
                    assert v['weight']==[195,195,189,201][i]
                    for item in v['bad'].values():numeric(item,shapes,False)
                    neg={q:z['errors']for q,z in v['bad'].items()}
                    assert neg['offset'][0]>.001 and neg['average'][1]>1e-6
                    assert (neg['lag'][0]<2e-5)==(n==1)
                    assert max(neg['detach'][:2])<2e-5 and neg['detach'][2]>1e-5
                    assert (neg['detach'][3]<2e-5)==(n==1)
            else:
                assert len(keys)==(15 if c>=4 else 13)
                assert v['tables']==dict(partial=8*shape[-1]*(2*k-1),full=8*w*(2*k-1),mask=4*(w//2+1))
                assert [t['shape']for t in v['inputs']]==[shape]*3+[[4]]
        if kind=='bench' and train:
            for name in keys:
                for index in (1,3,4):
                    assert len({q['checks'][name]['values'][index]['sha'] for q in group})==1
def audit_trace(rs,exact):
    for i,r in enumerate(rs):
        assert len(r['windows'])==69 and set(Counter(w['job']for w in r['windows']).values())=={3}
        if not exact:continue
        h=4096*(1+(i in (1,2)))
        z=('alltoall',32768);v=('alltoallv',h);x=('alltoallv',2048)
        expected={'return_gemm':[x,z,z]*2,'each_gemm':[z,v,z]*2,'stay_gemm':[z,v,v,z],
                  'partial':[x,('allReduce',9216)]*2,'channel_gemm':[z,('allReduce',65536),('allReduce',65536),z]}
        for q in r['windows']:
            size,name=q['job'].split('/',1)
            if size=='two':assert wire(q)==expected[name]
            elif name in ('project','dense'):assert not comm(q)
            else:
                direct=name.startswith('direct')
                assert wire(q)==[('batchSendRecv' if direct else 'alltoallv',h*(1+direct)*(1+(size=='large')))]
    if exact:
        for size in ('small','large'):
            m=analyse(rs,size)
            assert len(m)==9
            for name,items in m.items():
                assert len(items)==12
                assert all(0<=q['overlap']<=min(q['project'],q['comm'])for q in items)
def validate(source,kind,board,author=False):
    rs=source['ranks'];assert source['n']==len(rs)==4
    for i,r in enumerate(rs):
        info=r['environment']
        assert r['rank']==i and info['backend']==('hccl'if board else 'gloo')
        if board and author:
            assert info['physical']==i and not info['hf32']
            a=[304,328,112,136][i];assert info['cpus']==list(range(a,a+24))
        if not board and author:assert info['cpus']==[48+i]
    if kind=='observe':audit_trace(rs,author)
    else:inspect_cases(rs,kind,board)
def verify_fresh(path):
    assert read(path/'programs.txt')==programs()
    names=sorted(path.glob('*.json'));assert names
    for f in names:
        data=read(f);board=data['ranks'][0]['environment']['backend']=='hccl'
        validate(data,f.stem,board)
        for i,r in enumerate(data['ranks']):
            work=path/(f.stem+'-work')
            assert r==read(work/f'rank{i}.json')
            if f.stem=='observe':
                a,=(work/f'work{i}').rglob('trace_view.json')
                assert sha(a)==r['trace'] and sha(a.with_name('kernel_details.csv'))==r['table']
    print('verified',path.name,','.join(z.stem for z in names))
