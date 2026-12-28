"""An independent replay checker. Does not call Choose, Storage, Memory or Runtime."""
import sys,os,hashlib,json,statistics as st,random,re
from pathlib import Path
from decimal import Decimal
from collections import Counter
import numpy as np
if not __debug__:raise RuntimeError('keep assertions enabled')
fresh=[Path(x).resolve()for x in sys.argv[1:]]
root=Path(__file__).resolve().parents[1];lab=root/'lab'
sys.path.insert(0,str(lab))
import run
def load(f):return json.loads(Path(f).read_text())
def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(x):return sha(json.dumps(x,separators=(',',':'),allow_nan=False,sort_keys=True).encode())
known=load(lab/'known.json')
def replay(q):
    slots={};seen=Counter();turn=Counter();frame=Counter();accepted={};previous={};active={}
    delivered=set();peak=0
    for j,e in enumerate(q['log']):
        assert j==e['seq']
        op=e['op']
        if op=='ack':
            a=e['address']
            assert a in accepted and a not in delivered and e['new']==1
            delivered.add(a)
        if op=='choose':
            assert all(k not in active for k in e['ready'])
            assert set(filter(None,e['rows']))<=set(e['ready'])
        if 'key'not in e:continue
        k=e['key'];i=e['slot']
        ident=(k,e['base'],e['turn'],i,e['allocation'])
        if op=='lease':
            assert k not in active and i not in slots
            seen[i]+=1;turn[k]+=1
            assert (seen[i],turn[k],frame[k])==(e['allocation'],e['turn'],e['base'])
            if k in previous:assert previous[k]==e['source']
            slots[i]=ident;active[k]=[ident,'lease',e['source']]
            peak=max(peak,len(slots))
            continue
        assert slots[i]==active[k][0]==ident
        a=active[k]
        if op=='read':
            assert a[1]=='lease'
            h=digest([[k[0],int(k[1:])],frame[k],e['clock'],e['values'],a[2],e['draw'],e['span'],e['plan']])
            assert h==e['input']
            a.extend([h,e['draw'],e['values'],e['clock']])
        elif op=='private':
            assert a[1]=='read'
            continue
        elif op=='candidate':
            assert a[1]=='read'and a[3]==e['input']and e['ready']and e['isolated']
            a.append(e['decision'])
        elif op=='reject':
            assert a[1]=='candidate'and a[-1]==op and k=='F0'
            assert (e['values'],e['clock'],e['version'],e['history'],e['span'])==(a[5],a[6],0,a[2],.125)and not e['output']
            previous[k]=e['history']
        elif op=='accept':
            assert a[1]=='candidate'and a[-1]==op
            frame[k]+=1
            assert frame[k]==e['version']
            h=digest([a[2],frame[k],*a[4],*e['values']])
            assert h==e['history']
            tag=f'{k}/{frame[k]}'
            accepted[tag]=dict(history=h,draw=a[4],values=e['values'],output=e['output'],clock=e['clock'])
            previous[k]=h
        elif op=='free':
            assert a[1]in ('accept','reject')
            del active[k],slots[i]
        else:raise AssertionError(op)
        a[1]=op
    assert not slots and not active and peak==q['peak']
    assert delivered==set(accepted)and q['frames']==accepted
    for k,v in q['states'].items():
        assert v['version']==frame[k]and not v['active']and v['history']==previous[k]and not v['cancelled']
    assert set(q['status'].values())=={'delivered'}
def damage(q):
    for op,k,v in [('lease','allocation',0),('accept','version',0),('candidate','ready',False),('ack','address','B0/8'),
                   ('read','draw',[3,-4]),('free','turn',0)]:
        r=json.loads(json.dumps(q))
        next(e for e in r['log']if e['op']==op)[k]=v
        try:replay(r)
        except AssertionError:continue
        raise AssertionError(op)

def ref(seed,one=False):
    rows={}
    for rid,members,n,x0,due in [('A',[0,1],1 if one else 4,8.,9),('B',[0],1,3.,2)]:
        if one and rid=='B':continue
        config=dict(rid=rid,model='two-field',version='r1',initial=[x0,0.],members=members,
                    frames=n,seed=seed,outputs=['field'],precision='fp32',derivative='none',deadline=due)
        for m in members:
            h=digest([config,m]);v=0.;x=x0
            for j in range(1,n+1):
                rng=[int(np.random.default_rng([seed,ord(rid),m,j,i,0]).integers(-4,5))for i in range(2)]
                v=(v+rng[0]+rng[1])/2;x+=v
                h=digest([h,j,*rng,x,v])
                rows[f'{rid}{m}/{j}']=dict(history=h,values=[x,v],output=[x],draw=rng,clock=float(j))
    return rows
for k,r in ref(391).items():
    assert known['frames'][k]==dict(draw=r['draw'],history=r['history'],x=r['values'][0],v=r['values'][1])

def verify(folder,tag=''):
    get=lambda k:load(folder/(tag+k+'.json'))
    env=get('config');card=env['device']!='cpu';seed=env['seed']
    assert run.versions()==env['versions']
    cases=get('cases')
    assert set(cases)==({'eager','graph'}if card else {'eager'})
    for mode,group in cases.items():
        for name,q in group.items():
            replay(q)
            copies=[e for e in q['log']if e['op']=='copy']
            for e in copies:
                assert e['mode']==mode and all(e['after'])and len(e['before'])==2*e['live']
                if card:assert len(set(e['streams']))==2
                if mode=='graph':assert e['calls']==4 and e['replays']>0
            if name=='gap':
                assert q['waves']==[['A0','B0'],[None,'B0'],[None,'B0']]
                continue
            assert {k:v for k,v in q['frames'].items()if not k.startswith('F')}==ref(391)
            if name=='mixed':
                assert q['peak']==3 and q['frames']['F0/1']['output']==[1.5,2.5,4,-4,4]
                assert q['frames']['F0/2']['output']==[1.75,2.25,2,-2,1]
                assert q['states']['F0']['attempt']==3
                assert digest(q['frames'])=='a25ad5f47b14a599090ff82b1a202f02a5257287a86144dfcad142a1af84d1f0'
        s=group['step']
        assert [[e['key'],e['base']+1,e['slot']]for e in s['log']if e['op']=='lease']==known['order']
        damage(s)
    f=get('unsafe');alias=f['alias']
    assert alias['stale']==[[6,3],[12,1]]and alias['fresh']==[[3,0],[11.5,.5]]
    assert alias['reused']==card and alias['held']==alias['fresh'if card else 'first']
    assert f['rows']==f['wide']=='eager'
    assert [e['mode']for e in f['versions']['log']if e['op']=='copy']==['graph'if card else 'eager','eager']
    assert f['probe']['generations']==[1,2,3]
    p=f['probe']['checks']
    assert p==dict(body='message',address='message',plan='input',nan='payload',reject_out='invalid retry',
       not_ready='event',wrong_event='event',revoked='obsolete',in_use='no free row',late='slot',
       old_attempt='slot',accept='accept',duplicate='obsolete',conflict='conflicting replay',cancel='obsolete',
       invalid='weather contract',repeat='duplicate or missing identity')
    if not card:
        for i,v in enumerate(get('restart').values()):
            b=v['before'];a=v['after']
            assert v['code']==71+i and [b['pending'],b['acknowledged'],b['visible'],b['round']]==[i,0,int(i==2),0]
            assert [s['version']for s in b['states'].values()]==[int(i>0),int(i==2),0]
            assert a['frames']==ref(seed) and len(a['frames'])==9
            assert sum(1-e['new']for e in a['log']if e['op']=='ack')==int(i==2)
            assert sum(1 for e in a['log']if e['op']=='accept')==9-i
    for one in [False,True]:
        z=get('one'if one else 'nine');rng=random.Random(seed)
        names=['loop','serial','fixed','step']+(['fixed-graph','step-graph']if card else [])
        assert list(z['samples'])==names
        for row in z['order']:
            rng.shuffle(names);assert row==names
        assert len(z['order'])==20 and z['warm']==3
        target=ref(seed,one)
        for k,values in z['samples'].items():
            assert len(values)==17
            for j,r in enumerate([z['cold'][k],*values]):
                assert r['hash']==digest(target)and set(r['acks'])==set(target)
                assert 0<r['first']==min(r['acks'].values())<=max(r['acks'].values())==r['last']<=r['end']
                if not one:assert abs(r['short']-r['acks']['B0/1']+r['arrivals']['B'])<1e-6
                assert r['rows']==(1 if k=='serial'else 2)
                if k!='loop':assert len(r['select'])==len(r['batches'])+1
                if card and tag and j:assert r['delta']>0 and r['retained']==0
    print('verified',folder.name,tag,seed)

if not fresh:raise SystemExit('python lab/verify.py OUTPUT_DIR ...')
for path in fresh:verify(path)
