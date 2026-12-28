"""Compare real MuJoCo steps, sensors and an undamped analytic oscillator. No GUI."""
import json,math,statistics,sys,time
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'results/advanced/L50.json'
def slider(dt,sub,force=(2.,)*5+(-2.,)*3):
    x=v=0.
    for f in force:
        for _ in range(sub):
            v+=f*dt
            x+=v*dt
    return x,v
def oscillator(dt,k=400.,duration=1.,method='semi'):
    x=.1
    v=0.
    result=[[0.,x,v,0.5*k*x*x]]
    for j in range(round(duration/dt)):
        next_v=v-dt*k*x
        x+=dt*(next_v if method=='semi' else v)
        v=next_v
        result.append([(j+1)*dt,x,v,.5*(v*v+k*x*x)])
    return result
XML="""<mujoco><option timestep="{step}" gravity="0 0 0" integrator="{integrator}"/>
<worldbody><body><joint type="slide" axis="1 0 0" name="x" stiffness="{k}"/>
<geom type="sphere" mass="1" size=".01"/><site name="tip"/></body></worldbody>
<actuator><motor joint="x"/></actuator>
<sensor><jointpos joint="x"/><jointvel joint="x"/></sensor></mujoco>"""
def run():
    import mujoco as mj
    def make(dt,k=0,method='Euler'):
        m=mj.MjModel.from_xml_string(XML.format(step=dt,k=k,integrator=method))
        return m,mj.MjData(m)
    paths=[]
    for dt,n in [(.002,25),(.002,5),(.01,5),(.01,25)]:
        m,d=make(dt)
        force=[2.]*5+[-2.]*3
        def loop():
            for f in force:
                d.ctrl[0]=f
                mj.mj_step(m,d,nstep=n)
        loop()
        res=dict(dt=dt,n=n,x=d.qpos.item(),v=d.qvel.item(),t=d.time)
        us=[]
        for j in range(7):
            mj.mj_resetData(m,d)
            t=time.perf_counter_ns()
            for _ in range(100):loop()
            us.append((time.perf_counter_ns()-t)/100000)
        paths.append(dict(**res,us=us))
    m,d=make(.01)
    d.ctrl[0]=2.
    mj.mj_step(m,d)
    def snap():
        return [d.time,d.qpos.item(),d.qvel.item(),d.site_xpos[0,0],*d.sensordata]
    old=snap()
    mj.mj_forward(m,d)
    new=snap()
    comp=[]
    for dt in [.002,.01,.05,.1]:
        for solver in ['Euler','RK4']:
            m,d=make(dt,400,solver)
            d.qpos[0]=.1
            series=[]
            for _ in range(round(1./dt)):
                mj.mj_step(m,d)
                q=d.qpos[0]
                v=d.qvel[0]
                series.append([q,v,(v*v+400*q*q)*.5])
            mj.mj_resetData(m,d)
            d.qpos[0]=.1
            for _ in range(round(1./dt)):
                mj.mj_step1(m,d)
                mj.mj_step2(m,d)
            comp.append(dict(dt=dt,solver=solver,records=series,split=[d.qpos.item(),d.qvel.item()]))
    return dict(mj=mj.__version__,paths=paths,old=old,new=new,osc=comp)
def check(d):
    print('sensors',d['old'],d['new'])
    for v in d['paths']:
        x,w=slider(v['dt'],v['n'])
        assert math.isclose(v['x'],x,abs_tol=1e-10) and math.isclose(v['v'],w,abs_tol=1e-10)
        assert math.isclose(8*v['n']*v['dt'],v['t'])
        m=statistics.median(v['us'])
        print(v['dt'],v['n'],round(v['x'],6),round(v['v'],5),round(v['t'],3),round(m,3),round(v['t']*1e6/m,1))
    assert d['old'][:3]==d['new'][:3] and d['old'][3:]!=d['new'][3:] and d['new'][1:3]==d['new'][-2:]
    for r in d['osc']:
        steps=oscillator(r['dt'])[1:]
        if r['solver']=='Euler':
            assert max(abs(a-b) for row,y in zip(steps,r['records']) for a,b in zip(row[1:],y))<1e-8
        assert max(abs(a-b) for a,b in zip(steps[-1][1:3],r['split']))<1.e-8
        print(r['dt'],r['solver'],*(round(t,6) for t in r['records'][-1]),round(max(abs(s[-1]-2.) for s in r['records']),6))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
