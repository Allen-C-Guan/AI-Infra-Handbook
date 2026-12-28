"""A supervised update on paired attempts. Training supervision never enters the tested policy."""
from bowl_protocol import *
from L66_局部经验 import test as check66, wins, RULE
P=S/'L67.json'
R=S/'L67-pairs.json'
W=S/'L67-weights.json'
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False)+'\n')
def sources():
    d=read(S/'L66.json')
    return d,[t for t in d['learn'] if t['result']['reason']=='miss']
def recover(old):
    i,h=old['key']
    z=old['physical']['states'][1][5]*1000
    return dict(parent=sha(old),old='baseline',trigger='miss',teacher='measured reset',
                boundary='new episode from identical start',row=act(family(i)[h],dict(note=round(z-old['action']['pick'],6),skill=True)))
def prepare():
    import mujoco
    d,miss=sources()
    write(R,dict(engine=mujoco.__version__,data=sha(d['learn']),pairs=[recover(t) for t in miss]))
def dataset(f):
    d,miss=sources()
    assert [t['key'] for t in d['learn']]==[[c['family'],c['layer']] for c in bank('learn')]
    assert sha(d['learn'])==f['data'] and len(f['pairs'])==len(miss)
    labels=[]
    for a,t in zip(f['pairs'],miss):
        old=policy(t['request'])
        r=a['row']
        verify(t);verify(r)
        assert a['parent']==sha(t) and r['key']==t['key']
        assert a['trigger']=='miss' and a['teacher']=='measured reset' and a['old']=='baseline'
        obs=t['request']['observation']
        assert obs==r['request']['observation'] and old['pick']==obs['loc']
        correct=round(t['physical']['states'][1][5]*1000-old['pick'],6)
        assert r['request']==dict(observation=obs,note=correct,skill=True)
        if r['result']['success']:
            labels.append([obs['mark'],correct])
    return labels
def samples(labels,name):
    return labels+([[m,0.] for m,d in labels] if name=='all' else [])
def ref(x,w):
    return (sum((w*m-y)**2 for m,y in x)/(2*len(x)),sum((w*m-y)*m for m,y in x)/len(x))
def fit():
    import torch,torch_npu
    torch.npu.set_device(0)
    f=read(R)
    labels=dataset(f)
    out=dict(contract=sha(contract()),pairs=sha(f),labels=sha(labels),lr=.5,iters=10,
             torch=str(torch.__version__),npu=str(torch_npu.__version__),device=torch.npu.get_device_name(0),runs={})
    for k in ['fit','all']:
        vs=samples(labels,k)
        out['runs'][k]={}
        for dev in ['cpu','npu:0']:
            x,y=torch.tensor(vs,dtype=torch.float32,device=dev).unbind(1)
            w=torch.zeros((),dtype=torch.float32,device=dev,requires_grad=True)
            history=[]
            for _ in range(out['iters']):
                loss=((x*w-y).square()).mean()*.5
                loss.backward()
                history.append([w.item(),loss.item(),w.grad.item()])
                with torch.no_grad():w-=out['lr']*w.grad
                w.grad=None
            out['runs'][k][dev]=dict(history=history,weight=w.item())
    check_fit(out)
    if W.exists() and (S/'L68.json').exists():
        assert read(W)==out,'sealed edition, keep the published weights'
    else:write(W,out)
def check_fit(out):
    f=read(R)
    labels=dataset(f)
    assert sha(f)==out['pairs'] and sha(labels)==out['labels'] and out['contract']==sha(contract())
    assert out['lr']==.5 and out['iters']==10
    print('recovered',len(labels),len(f['pairs']),'label sum',sum(m*y for m,y in labels),'teacher steps',sum(t['row']['physical']['steps'] for t in f['pairs']))
    for k in ['fit','all']:
        vs=samples(labels,k)
        assert all(abs(m)==1 for m,y in vs)
        for dev in ['cpu','npu:0']:
            t=out['runs'][k][dev]
            w=0.
            assert len(t['history'])==out['iters']
            for u,l,g in t['history']:
                e,b=ref(vs,w)
                fd=(ref(vs,w+.001)[0]-ref(vs,w-.001)[0])/.002
                assert abs(b-fd)<1e-6
                assert abs(u-w)<1e-4 and abs(l-e)<.002 and abs(b-g)<1e-4
                w-=out['lr']*b
            assert abs(w-t['weight'])<1e-4
            print(k,dev,t['history'][0],t['history'][-1],t['weight'])
def options(out,k):
    if k=='none':return {}
    if k=='skill':return dict(skill=True)
    base=k.split('+')[0]
    return dict(slope=out['runs'][base]['npu:0']['weight'],**({'skill':True} if '+' in k else {}))
KEYS=['fit','all','fit+skill','all+skill']
def evaluate():
    import mujoco
    w=read(W)
    d,_=sources()
    rows={k:[act(c,options(w,k)) for c in bank('dev')] for k in KEYS}
    # Separate diagnostic ONLY, allows another full reset and uses a different rule.
    retry=[None if a['result']['success'] else act(c,dict(prompt=RULE,skill=True))
           for c,a in zip(bank('dev'),d['rows']['none'])]
    return dict(engine=mujoco.__version__,weights=sha(w),rows=rows,retry=retry)
def check(d):
    w=read(W)
    check_fit(w)
    assert sha(w)==d['weights']
    old,_=sources()
    for k in KEYS:
        rows=d['rows'][k]
        assert [r['key'] for r in rows]==[[c['family'],c['layer']] for c in bank('dev')]
        for r in rows:
            verify(r)
            assert r['request']==dict(observation=r['request']['observation'],**options(w,k))
        s=wins(rows)
        print(k,[sum(s[i::4]) for i in range(4)],sum(s),sum(t['physical']['steps'] for t in rows))
    base=old['rows']['none']
    assert len(d['retry'])==len(base)
    for a,t in zip(base,d['retry']):
        if a['result']['success']:assert t is None
        else:
            verify(t)
            assert t['key']==a['key'] and t['request']==dict(observation=a['request']['observation'],prompt=RULE,skill=True)
    attempts=base+[t for t in d['retry'] if t]
    print('two chances',len(attempts),sum(wins(attempts)),sum(t['physical']['steps'] for t in attempts))
if __name__=='__main__':
    if '--records' in sys.argv:check(read(P))
    elif 'prepare' in sys.argv:prepare()
    elif 'fit' in sys.argv:fit()
    elif 'evaluate' in sys.argv:
        d=evaluate()
        check(d)
        write(P,d)
    else:raise SystemExit('prepare / fit / evaluate / --records')

