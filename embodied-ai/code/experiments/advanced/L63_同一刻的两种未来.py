"""Fit a small action-conditioned dynamics predictor on MuJoCo rollouts and test matched counterfactuals."""
from pathlib import Path
import math,json,sys,statistics,random,hashlib
import bowl_scene as scene
P=Path(__file__).resolve().parents[2]/'results/advanced/L63.json'
def feature(s,a):
    x,z,v,w=s
    return [1.,x,z,v,w,a[0]-x,a[1]-z]
def calc(W,s,a):
    return [y+sum(v*c for v,c in zip(feature(s,a),col)) for y,col in zip(s,W[a[2]])]
def predict(W,rec):
    state=rec['data'][0]
    out=[state]
    local=[]
    for s,a,y in zip(rec['data'],rec['commands'],rec['data'][1:]):
        local.append(math.dist(calc(W,s,a)[:2],y[:2]))
        state=calc(W,state,a)
        out.append(state)
    return out,local
def collect(k,height,stop,wall):
    import mujoco as mj
    start=-.12-.01*(k%6)
    target=.13+.01*(k%4)
    m=scene.model(start,wall)
    d=mj.MjData(m)
    d.qpos[2]=height
    d.mocap_pos[0]=[start,0.,height]
    d.eq_active[0]=1
    mj.mj_forward(m,d)
    def obs():return [float(d.qpos[0]),float(d.qpos[2]),float(d.qvel[0]),float(d.qvel[2])]
    data=[obs()]
    ctrl=[]
    hit=None
    for j in range(60):
        x=start+(target-start)*min(1.,(j+1)/40.)
        z=height+.008*math.sin(math.pi*(j+1)/40.) if j<40 else height
        if j>=40:z=height+(.023-height)*min((j-39)/10.,1.)
        on=int(j<stop)
        ctrl.append([x,z,on])
        d.mocap_pos[0]=[x,0.,z]
        d.eq_active[0]=on
        for _ in range(5):
            mj.mj_step(m,d)
            if any(1 in c.geom for c in d.contact) and hit is None:hit=j
        data.append(obs())
    return dict(k=k,height=height,wall=wall,stop=stop,target=target,commands=ctrl,data=data,hit=hit)
def verdict(path,target):
    x,z,v,w=path[-1]
    return abs(x-target)<.012 and abs(z-.02)<.003
def run():
    import numpy as np,mujoco
    samples=[collect(i,.13+.015*(i%7),stop,.055) for i in range(14) for stop in (16,50)]
    W=[]
    for group in (0,1):
        data=[(feature(s,a),np.asarray(y)-s) for r in samples for s,a,y in zip(r['data'],r['commands'],r['data'][1:]) if a[2]==group]
        x,y=map(np.asarray,zip(*data))
        W.append(np.linalg.lstsq(x,y,rcond=1e-9)[0].T.tolist())
    paths=[]
    for i in range(4):
        for h in (.055,.165):
            for release in (16,50):
                paths.append(collect(i+17,.14+.005*i,release,h))
    return dict(version=mujoco.__version__,W=W,train=len(samples),paths=paths,source=hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest())
def check(d):
    assert d['source']==hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest()
    for a,b in zip(d['paths'][::2],d['paths'][1::2]):
        assert a['data'][:17]==b['data'][:17] and a['commands'][:16]==b['commands'][:16]
    verdicts=[0]*4
    for r in d['paths']:
        pred=predict(d['W'],r)[0]
        hit=any(abs(x)<=.046 and z<r['wall']+.02 for x,z,*_ in pred)
        ok=verdict(pred,r['target'])
        true=verdict(r['data'],r['target']) and r['hit'] is None
        verdicts=[c+int(b) for c,b in zip(verdicts,[ok,ok and not true,ok and not hit,ok and not hit and not true])]
        print('test',r['k'],r['stop'],r['wall'],r['hit'],hit,[round(x,5) for x in pred[-1][:2]],ok)
    print('predicted, wrong, filtered, still wrong',verdicts)
    for wall in [.055,.165]:
        for stop in (16,50):
            sub=[r for r in d['paths'] if r['wall']==wall and r['stop']==stop]
            preds=[predict(d['W'],r) for r in sub]
            errors=[[math.dist(p[:2],y[:2])*1000 for p,y in zip(pr,r['data'])] for (pr,_),r in zip(preds,sub)]
            local=[e*1000 for p,err in preds for e in err]
            counts=[sum(verdict(r['data'],r['target']) and r['hit'] is None for r in sub),
                    sum(verdict(pr,r['target']) for (pr,err),r in zip(preds,sub)),sum(r['hit']!=None for r in sub)]
            print(wall,stop,*counts,'local mm',round(statistics.mean(local),5),'rollout',*[round(max(r[i] for r in errors),4) for i in (10,16,20,30,40,50,60)],
                'first>5',next((i for i in range(61) if max(r[i] for r in errors)>5),None))
            assert all(math.isfinite(err) for row in errors for err in row)
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,separators=(',',':'))+'\n')
