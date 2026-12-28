"""A fixed articulated balance test. Host threads maintain disjoint MuJoCo data and controller queues."""
from pathlib import Path
import sys,json,hashlib,time,math,concurrent.futures,statistics,random
import upright as u
P=Path(__file__).resolve().parents[2]/'results/advanced/L57.json'
CASES={'flat':(0,0,0),'mild':(0,80,0),'late':(0,80,3),'hard':(0,320,0),'pads':(1,80,0),'pads_late':(1,80,3)}
def run():
    import mujoco as mj
    import numpy as np
    models=[mj.MjModel.from_xml_string(u.xml(k)) for k in (False,True)]
    angles=[0.,.0001,-.0001,.0005,-.0005,.001,-.001,.002]
    def episode(m,data,angle,force,delay,records):
        reset_start=time.perf_counter_ns()
        u.init(m,data,angle)
        queue=[u.observe(data) for _ in range(delay)]
        reset=time.perf_counter_ns()-reset_start
        states=[]
        steps=[]
        for j in range(200):
            start=time.perf_counter_ns()
            u.progress(m,data,j,force,queue)
            steps.append(time.perf_counter_ns()-start)
            if records:
                mj.mj_kinematics(m,data)
                mj.mj_comPos(m,data)
                w,x,y,z=data.qpos[3:7]
                states.append([int(data.ncon),float(data.qpos[2]),float(1.-2.*(x*x+y*y)),float(data.subtree_com[1,0]),int(data.solver_niter.sum())])
            if u.halt(data):break
        return dict(n=len(steps),fall=bool(u.halt(data)),state=states,reset_ns=reset,step_ns=steps,
                    end=hashlib.sha256(data.qpos.tobytes()+data.qvel.tobytes()).hexdigest())
    samples={}
    for key,(kind,force,delay) in CASES.items():
        m=models[kind]
        samples[key]=[episode(m,mj.MjData(m),a,force,delay,True) for a in angles]
    bench=[]
    rng=random.Random(3157)
    for threads in (1,4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            buffers=[[mj.MjData(m) for a in angles] for m in models]
            for r in range(4):
                order=list(CASES)
                rng.shuffle(order)
                for key in order:
                    kind,force,delay=CASES[key]
                    m=models[kind]
                    start=time.perf_counter_ns()
                    futures=[pool.submit(episode,m,buffers[kind][i],a,force,delay,False) for i,a in enumerate(angles)]
                    paths=[future.result() for future in futures]
                    duration=time.perf_counter_ns()-start
                    assert [p['end'] for p in paths]==[p['end'] for p in samples[key]]
                    if r:bench.append(dict(threads=threads,rep=r,name=key,ns=duration,resets=[p['reset_ns'] for p in paths]))
    return dict(version=mj.__version__,nq=models[0].nq,nv=models[0].nv,mass=float(models[0].body_mass.sum()),angles=angles,
        trials=samples,benchmark=bench,source=hashlib.sha256(Path(u.__file__).read_bytes()).hexdigest())
def summary(d):
    out={}
    for name,rows in d['trials'].items():
        n=sum(r['n'] for r in rows)
        valid=sum(s[0]>0 and s[1]>=.8 and s[2]>=math.cos(math.radians(12)) for r in rows for s in r['state'])
        passed=sum(not r['fall'] for r in rows)
        contacts=[s[0] for r in rows for s in r['state']]
        bythread={}
        for k in [1,4]:
            ss=[r['ns'] for r in d['benchmark'] if r['name']==name and r['threads']==k]
            assert len(ss)==3
            t=statistics.median(ss)*1e-9
            bythread[k]=[t*1000,n*5/t,valid*.01/t,passed*2/t,8/t]
        out[name]=dict(done=passed,mean=sum(contacts)/n,peak=max(contacts),n=n,valid=valid,rates=bythread)
    return out
def check(d):
    assert d['source']==hashlib.sha256(Path(u.__file__).read_bytes()).hexdigest()
    assert d['nq']==17 and d['nv']==16 and d['mass']==50.
    for key,a in summary(d).items():
        assert all(r['n']==len(r['state'])<=200 for r in d['trials'][key])
        print(key,a['done'],a['n'],a['valid'],round(a['mean'],2),a['peak'],*[list(map(lambda v:round(v,3),r)) for r in a['rates'].values()])
if __name__=='__main__':
    records='--records' in sys.argv
    data=json.loads(P.read_text()) if records else run()
    check(data)
    if not records:P.write_text(json.dumps(data,separators=(',',':'))+'\n')
