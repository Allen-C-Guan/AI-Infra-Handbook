"""Check analytical kinematics, kinetic energy, virtual power and quaternion stepping."""
import sys,math,json
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'results/advanced/L51.json'
XML="""<mujoco><compiler angle="radian"/><option gravity="0 0 0"/>
<worldbody><body name="arm"><joint type="hinge" axis="0 0 1"/>
<inertial pos=".2 0 0" mass="2" diaginertia=".02 .02 .03"/>
<body pos=".4 0 0" name="forearm"><joint type="hinge" axis="0 0 1"/>
<inertial pos=".15 0 0" mass="1" diaginertia=".007 .007 .01"/>
<site name="finger" pos=".3 0 0"/></body></body></worldbody></mujoco>"""
def exact(a,b):
    x=.4*math.cos(a)+.3*math.cos(a+b)
    y=.4*math.sin(a)+.3*math.sin(a+b)
    J=[[-y,-.3*math.sin(a+b)],[x,.3*math.cos(a+b)]]
    M=[[.3025+.12*math.cos(b),.0325+.06*math.cos(b)],[.0325+.06*math.cos(b),.0325]]
    return [x,y],J,M
def run():
    import mujoco as mj,numpy as np
    m=mj.MjModel.from_xml_string(XML)
    d=mj.MjData(m)
    result=[]
    for a,b in [(0.,math.pi/2),(.5,-.4),(0.,.1),(0.,.01),(0.,.001),(0.,0.)]:
        d.qpos[:]=[a,b]
        d.qvel[:]=0
        d.qfrc_applied[:]=[1.,0.]
        mj.mj_forward(m,d)
        J=np.empty((3,m.nv))
        mj.mj_jacSite(m,d,J,None,0)
        M=np.empty((2,2))
        mj.mj_fullM(m,M,d.qM)
        v=np.array([.5,-.25])
        f=np.array([3.,4.])
        sample=d.site_xpos[0,:2].copy()
        acc=d.qacc.copy()
        jac=J[:2].copy()
        delta=1.e-6
        fd=[]
        for i in [0,1]:
            ys=[]
            for sign in (1.,-1.):
                d.qpos[:]=[a,b]
                d.qpos[i]+=sign*delta
                mj.mj_forward(m,d)
                ys.append(d.site_xpos[0,:2].copy())
            fd.append((ys[0]-ys[1])/(2*delta))
        result.append(dict(q=[a,b],p=sample.tolist(),J=jac.tolist(),M=M.tolist(),fd=np.array(fd).T.tolist(),
                           torque=(jac.T@f).tolist(),speed=(jac@v).tolist(),power=float((jac@v)@f),energy=float(v@M@v*.5),
                           acc=acc.tolist(),move=np.linalg.solve(jac,[.01,0.]).tolist() if b!=0 else None))
    free=mj.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    start=free.qpos0.copy()
    rate=np.array([.1,-.2,.3,0.,0.,math.pi])
    end=start.copy()
    mj.mj_integratePos(free,end,rate,.5)
    actual=np.empty(6)
    mj.mj_differentiatePos(free,actual,.5,start,end)
    return dict(version=mj.__version__,rows=result,free=dict(nq=free.nq,nv=free.nv,start=start.tolist(),end=end.tolist(),rate=actual.tolist()))
def check(d):
    for r in d['rows']:
        p,j,m=exact(*r['q'])
        def diff(a,b):return max(abs(i-k) for i,k in zip(a,b))
        assert diff(p,r['p'])<1e-12
        assert max(diff(j[i],r['fd'][i]) for i in range(2))<1.e-8
        for field,x in [('M',m),('J',j)]:
            assert max(diff(row,y) for row,y in zip(r[field],x))<1.e-12
        assert abs(r['power']-(.5*r['torque'][0]-.25*r['torque'][1]))<1.e-12
        assert diff([sum(x*y for x,y in zip(row,r['acc'])) for row in m],[1.,0.])<1.e-12
        if r['move']:assert diff([sum(x*y for x,y in zip(row,r['move'])) for row in j],[.01,0.])<1.e-12
        print(r['q'],r['M'][0],r['move'],r['energy'])
    f=d['free']
    assert (f['nq'],f['nv'])==(7,6) and diff(f['rate'],[.1,-.2,.3,0.,0.,math.pi])<1.e-12
    assert diff(f['end'],[.05,-.1,.15,math.sqrt(.5),0.,0.,math.sqrt(.5)])<1.e-12
    print(d['rows'][0],f)
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
