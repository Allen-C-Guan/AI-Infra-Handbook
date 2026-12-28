"""Purposeful challenge sampling. Physical rollouts of the L60 bench, and analytic strata."""
from pathlib import Path
import sys,json,math,random,collections,hashlib
import bowl_scene as scene
P=Path(__file__).resolve().parents[2]/'results/advanced/L61.json'
PROBS=[.70,.20,.08,.02]
SCALES=[6,12,18,24]
def condition(layer,seed):
    r=random.Random(seed)
    x=r.randint(-191,-115)
    y=r.randint(112,205)
    wall=r.choice([55,95,130,171])
    bias=r.randint(-SCALES[layer],SCALES[layer])
    return x,y,wall,bias
def run():
    rows=[]
    for k,p in enumerate(PROBS):
        for i in range(32):
            seed=61000+k*100+i
            x,y,wall,bias=condition(k,seed)
            pick=(x+bias)/1000.
            high=.22 if wall>=115 else .14
            assert scene.check_path(pick,y/1000.,high,wall/1000.)=='ok'
            result=scene.run(x/1000.,y/1000.,wall/1000.,pick,y/1000.,high)
            rows.append(dict(k=k,seed=seed,scene=[x,y,wall,bias],grasp=result['accepted'],success=result['success'],
                             steps=result['steps'],error=result['error'],peak=result['lifted'],hit=result['hit']))
    probes=[]
    lo,hi=8.,20.
    for i in range(10):
        bias=(lo+hi)/2
        pick=(-138.+bias)/1000
        trial=scene.run(-.138,.172,.171,pick,.172,.22)
        probes.append([bias,abs(pick-trial['path'][1][5]),trial['accepted'],trial['success']])
        if trial['success']:lo=bias
        else:hi=bias
    equal=[]
    for r in rows:
        x,y,wall,bias=r['scene']
        if abs(bias)==12:
            goal=(x+bias)/1000
            t=scene.run(x/1000,y/1000,wall/1000,goal,y/1000,.22 if wall>=115 else .14)
            equal.append([r['seed'],goal,t['path'][1][5],abs(goal-t['path'][1][5]),t['accepted']])
    return dict(probes=probes,equal=equal,rows=rows,model=hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest())
def rare(seed):
    r=random.Random(seed)
    return [i for i in range(10000) if (r.randrange(50),r.randrange(20),r.randrange(10))==(0,0,0)]
def stress():
    allowed=[(x,y,h) for x in [-.19,-.08,-.04] for y in [.15,.22,.26] for h in [.06,.165]
             if scene.check_path(x,y,.22,h)=='ok']
    return allowed
def check(d):
    assert d['model']==hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest()
    print(d['equal'],d['probes'][-2:])
    assert all((dist<=.012)==ok for seed,tip,x,dist,ok in d['equal'])
    lo,hi=8.,20.
    for bias,dist,hit,success in d['probes']:
        assert bias==(lo+hi)/2 and hit==(dist<=.012)
        if success:lo=bias
        else:hi=bias
    assert hi-lo<.012
    rates=[];var=0.
    for k,p in enumerate(PROBS):
        batch=[r for r in d['rows'] if r['k']==k]
        assert len(batch)==32
        for r in batch:
            assert tuple(r['scene'])==condition(k,r['seed'])
            assert r['success']==(r['grasp'] and r['peak'] and not r['hit'] and r['error']<=.012)
        rate=sum(r['success'] for r in batch)/32
        var+=p*p*rate*(1-rate)/31
        rates.append(rate)
        print(k,round(p,2),sum(r['grasp'] for r in batch),rate,collections.Counter(r['scene'][-1] for r in batch if not r['success']))
    print('pooled',sum(rates)/4,'weighted',sum(p*v for p,v in zip(PROBS,rates)),'se',math.sqrt(var))
    print('grid',len(stress()),'rare',rare(61),sum(not rare(k) for k in range(64)))
    hard=[r for r in d['rows'] if not r['success']]
    assert hard
    repeated=hard*3
    print('with failures repeated',len(d['rows'])+len(repeated),sum(r['success'] for r in d['rows'])/(len(d['rows'])+len(repeated)))
if __name__=='__main__':
    records='--records' in sys.argv
    data=json.loads(P.read_text()) if records else run()
    check(data)
    if not records:P.write_text(json.dumps(data,indent=2)+'\n')
