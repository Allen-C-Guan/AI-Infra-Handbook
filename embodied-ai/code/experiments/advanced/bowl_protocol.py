"""A small fixed task protocol. SI in physics, millimetres in request records."""
from pathlib import Path
import random,math,json,hashlib,sys,subprocess
import bowl_scene
S=Path(__file__).resolve().parents[2]/'results/advanced'
FIELDS={'handle','loc','plate','mark','top','camera'}
DOMAINS={'learn':range(20),'dev':range(20,28),'exam':range(28,52)}
RATES=[.55,.23,.14,.08]
LIMIT=720
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def family(idx):
    # No family number is visible to the policy. Independently sampled geometry; four matched tests.
    rng=random.Random(90600+idx)
    left=-191+idx
    plate=rng.randint(117,185)
    high=rng.randint(152,177)
    low=rng.randint(57,96)
    sign=rng.choice([-1,1])
    mag=rng.randint(14,34)
    z=rng.randint(-5,5)
    cases=[]
    for h in range(4):
        adverse=h in (1,3)
        tall=h in (2,3)
        bias=sign*mag if adverse else z
        # A calibration mark may be misleading. Do not give the actor the true offset.
        mark=sign if adverse else 0
        if rng.randrange(10)==0:mark=-sign if adverse else sign
        cases.append(dict(family=idx,layer=h,start=left,target=plate,wall=high if tall else low,
                          bias=bias,mark=mark,camera='rev1',seed=90600+idx))
    return cases
def bank(domain):return [c for idx in DOMAINS[domain] for c in family(idx)]
def contract():
    return dict(version=1,hashes={k:sha(bank(k)) for k in DOMAINS},layers=['ordinary','bias','wall','both'],
                weights=RATES,max_physics_steps=LIMIT,max_attempts=1,review_after='lock development',
                baseline='none',alternatives=['skill','fit+skill','all+skill'],candidate='fit+skill',
                resamples=4000,bootstrap_seed=681,required_gain=.05,max_clean_loss=.10,max_layer_loss=.15,
                metric='weighted success by family; capped duration; failed episodes stay in denominator',
                engine=hashlib.sha256(Path(bowl_scene.__file__).read_bytes()).hexdigest())
def public(case,handle):
    return dict(handle=handle,loc=case['start']+case['bias'],plate=case['target'],mark=case['mark'],
                top=case['wall'],camera=case['camera'])
def policy(request):
    obs=request['observation']
    if set(obs)!=FIELDS:raise ValueError('observation schema')
    mark=obs['mark']
    correction=float(request.get('slope',0.))*mark
    if request.get('prompt','')=='按标记先纠偏十毫米':correction=-10.*mark
    note=request.get('note')
    if note is not None:correction=float(note)
    return dict(handle=obs['handle'],pick=round(obs['loc']+correction,6),place=obs['plate'],
                high=220 if request.get('skill') and obs['top']>115 else 140,reported='complete')
def run_case(case,cmd):
    args=(case['start']/1000.,case['target']/1000.,case['wall']/1000.,
          cmd['pick']/1000.,cmd['place']/1000.,cmd['high']/1000.)
    trial=bowl_scene.run(*args)
    return dict(target=case['target'],end=trial['end'],contact=trial['hit'],lifted=trial['lifted'],
                released=not trial['path'][-1][-1],grasp=trial['accepted'],steps=trial['steps'],
                states=trial['path'])
def judge(measurements,limit=LIMIT):
    v=measurements
    good=all(math.isfinite(x) for x in v['end'])
    drift=abs(v['end'][0]*1000-v['target'])
    checks=[('invalid',good),('budget',v['steps']<=limit),('miss',v['grasp']),('no_lift',v['lifted']),
            ('obstacle',not v['contact']),('release',v['released']),('goal',drift<=12 and abs(v['end'][2]-.02)<=.002)]
    reason=next((k for k,test in checks if not test),'pass')
    return dict(reason=reason,success=reason=='pass',distance=drift)
def child(op,payload):
    r=subprocess.run([sys.executable,'-B','-S',str(Path(__file__).resolve()),op],input=json.dumps(payload),capture_output=True,text=True,check=True)
    return json.loads(r.stdout)
def act(case,opts):
    obs=public(case,sha([case['seed'],case['layer'],'attempt0'])[:16])
    request=dict(observation=obs,**opts)
    cmd=policy(request)
    physical=run_case(case,cmd)
    return dict(key=[case['family'],case['layer']],request=request,action=cmd,physical=physical,result=judge(physical))
def verify(row):
    i,h=row['key']
    case=family(i)[h]
    assert row['request']['observation']==public(case,sha([case['seed'],case['layer'],'attempt0'])[:16])
    assert row['action']==policy(row['request']) and row['result']==judge(row['physical'])
    assert row['physical']['target']==case['target']
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        dst=S/'L65-contract.json'
        if dst.is_file():assert json.loads(dst.read_text())==contract()
        else:dst.write_text(json.dumps(contract(),indent=2)+'\n')
        print(dst,sha(contract()))
    else:
        payload=json.load(sys.stdin)
        print(json.dumps((policy if sys.argv[1]=='infer' else judge)(payload)))

