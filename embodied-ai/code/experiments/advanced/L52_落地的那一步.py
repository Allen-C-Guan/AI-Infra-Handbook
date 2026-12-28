"""Separate hard impulse exercise and MuJoCo's soft constraint response."""
from pathlib import Path
import sys,json,math,time,statistics,random
P=Path(__file__).resolve().parents[2]/'results/advanced/L52.json'
def pgs():
    # u=(-1,-1) + [[2,-1],[-1,2]]p
    a=b=0.
    out=[]
    for _ in range(10):
        a=max(0.,(1+b)/2)
        b=max(0.,(1+a)/2)
        v,w=2*a-b-1,2*b-a-1
        out.append([a,b,v,w,max(abs(min(v,a)),abs(min(w,b)))])
    return out
def run():
    import mujoco as mj,numpy as np
    cases=[]
    for scene in ['ball','slide','foot','stack']:
        for step,tc,itr in [(.002,.02,1),(.002,.02,5),(.002,.02,30),(.001,.02,30),(.002,.01,30),(.002,.04,30)]:
            def body(z,t,extra=''):
                geom='type="sphere" size=".05"' if t=='sphere' else 'type="box" size=".1 .05 .025"'
                return f'<body pos="0 0 {z}" {extra}><freejoint/><geom {geom} mass="1"/></body>'
            objs={'ball':body(.25,'sphere'),'slide':body(.0249,'box'),'foot':body(.12,'box','euler="0 .10 0"'),
                'stack':''.join(body(.03+.055*i,'box') for i in range(5))}[scene]
            xml=f"""<mujoco><compiler angle="radian"/><option solver="PGS" timestep="{step}" iterations="{itr}" tolerance="1e-10" cone="pyramidal"/>
            <default><geom friction=".55 .005 .0001" solref="{tc} 1"/></default>
            <worldbody><geom type="plane" size="0 0 .1"/>{objs}</worldbody></mujoco>"""
            m=mj.MjModel.from_xml_string(xml)
            d=mj.MjData(m)
            if scene in ('slide','foot'):d.qvel[0]=1.5 if scene=='slide' else .35
            history=[]
            for tick in range(round(.6/step)):
                t0=d.time
                vz=d.qvel[2]
                mj.mj_step(m,d)
                n=int(d.ncon)
                history.append([round(t0,6),n,int(d.solver_niter.sum()),
                                max(0.,-min(d.contact.dist,default=0.)),
                                vz,float(d.qvel[2]),float(d.qpos[0]),float(d.qpos[-5])])
            assert abs(d.time-.6)<1e-10
            costs=[]
            for _ in range(7):
                mj.mj_resetData(m,d)
                if scene in ('slide','foot'):d.qvel[0]=1.5 if scene=='slide' else .35
                start=time.perf_counter_ns()
                mj.mj_step(m,d,nstep=round(.6/step))
                costs.append((time.perf_counter_ns()-start)/1e6)
                assert abs(d.qpos[-5]-history[-1][-1])<1.e-9
            cases.append(dict(scene=scene,dt=step,timeconst=tc,iters=itr,path=history,ms=costs))
    return dict(version=mj.__version__,pgs=pgs(),cases=cases)
def summarize(r):
    h=r['path']
    touch=[v for v in h if v[1]]
    return [touch[0][0],max(v[1] for v in h),max(v[2] for v in h),max(v[3] for v in h)*1000,
            h[-1][6],h[-1][7],statistics.median(r['ms'])]
def check(d):
    assert len(d['cases'])==24 and d['pgs']==pgs()
    for r in d['cases']:
        assert len(r['path'])==round(.6/r['dt']) and len(r['ms'])==7
        assert all(0<=h[2]<=r['iters'] and abs(h[0]-j*r['dt'])<1.e-8 for j,h in enumerate(r['path']))
        print(r['scene'],r['dt'],r['timeconst'],r['iters'],*(round(v,6) for v in summarize(r)))
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,separators=(',',':'))+'\n')
