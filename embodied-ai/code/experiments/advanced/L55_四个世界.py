"""Four CPU worlds. Distinguish reference physics, MJWarp, and Newton's own XPBD integration."""
import sys,json,time,statistics,math
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'results/advanced/L55.json'
Z=[.25,.22,.28,.31]
H=.002
N=160
XML="""<mujoco><option timestep=".002" gravity="0 0 -9.81" iterations="10"/>
<worldbody><geom type="plane" size="0 0 .1"/>
<body pos="0 0 .25"><freejoint/><geom type="sphere" size=".05" mass="1"/></body>
</worldbody></mujoco>"""
def run():
    import numpy as np,warp as wp,mujoco as mj,mujoco_warp as mw,newton as nt
    wp.init()
    wp.set_device('cpu')
    model=mj.MjModel.from_xml_string(XML)
    def make_mj():
        states=[mj.MjData(model) for _ in Z]
        for z,s in zip(Z,states):s.qpos[2]=z
        def tick():
            for s in states:mj.mj_step(model,s)
        return tick,lambda:([s.qpos[2] for s in states],sum(s.ncon for s in states))
    wm=mw.put_model(model)
    def make_mw():
        d=mw.make_data(model,nworld=len(Z),nconmax=4,njmax=16)
        a=d.qpos.numpy().copy()
        a[:,2]=Z
        d.qpos.assign(a)
        def tick():mw.step(wm,d)
        def read():
            n=int(d.nacon.numpy()[0])
            assert n<=d.naconmax and max(d.nefc.numpy())<=16 and not any(d.overflow.numpy())
            if n:assert min(d.contact.worldid.numpy()[:n])>=0
            return d.qpos.numpy()[:,2].tolist(),n
        return tick,read
    def build_nt(gap):
        builder=nt.ModelBuilder()
        if gap is not None:builder.rigid_gap=gap
        coeff=nt.ModelBuilder.ShapeConfig(density=1./(4./3.*math.pi*.05**3))
        for z in Z:
            builder.begin_world()
            sphere=builder.add_body(xform=wp.transform(wp.vec3(0.,0.,z),wp.quat_identity()))
            builder.add_shape_sphere(body=sphere,radius=.05,cfg=coeff)
            builder.end_world()
        builder.add_ground_plane()
        nm=builder.finalize(device='cpu')
        assert np.allclose(nm.body_mass.numpy(),1.)
        solver=nt.solvers.SolverXPBD(nm,iterations=4)
        pipeline=nt.CollisionPipeline(nm)
        def make_nt():
            s,t=nm.state(),nm.state()
            contacts=pipeline.contacts()
            ctrl=nm.control()
            def tick():
                nonlocal s,t
                s.clear_forces()
                pipeline.collide(s,contacts)
                solver.step(s,t,ctrl,contacts,H)
                s,t=t,s
            def read():return s.body_q.numpy()[:,2].tolist(),int(contacts.rigid_contact_count.numpy()[0])
            return tick,read
        return nm,make_nt
    nm,make_nt=build_nt(None)
    strict_model,strict_nt=build_nt(0.)
    record=dict(versions=[mj.__version__,nt.__version__,wp.__version__],mass=nm.body_mass.numpy().tolist(),gaps=[m.shape_gap.numpy().tolist() for m in (nm,strict_model)])
    for label,f in [('host',make_mj),('mjwarp',make_mw),('xpbd',make_nt),('zero',strict_nt)]:
        tick,read=f()
        path=[]
        for _ in range(N):
            tick()
            path.append(read())
        print(label,path[0],path[-1],flush=True)
        costs=[]
        for rep in range(5):
            tick,read=f()
            wp.synchronize()
            start=time.perf_counter_ns()
            for i in range(N):tick()
            wp.synchronize()
            costs.append((time.perf_counter_ns()-start)/1e6)
            assert np.allclose(read()[0],path[-1][0],atol=1e-7)
        record[label]=dict(z=[r[0] for r in path],contacts=[r[1] for r in path],ms=costs)
    limits=[]
    for cap in (1,2,4,8):
        d=mw.make_data(model,nworld=4,naconmax=cap,njmax=16)
        q=d.qpos.numpy().copy()
        q[:,2]=.049
        d.qpos.assign(q)
        mw.forward(wm,d)
        wp.synchronize()
        total=int(d.nacon.numpy()[0])
        who=d.contact.worldid.numpy()[:min(total,cap)].tolist()
        limits.append(dict(cap=cap,count=total,stored=sorted(who),would_miss_if_only_counted=(total<=cap and len(who)<4),
                           broad=int(d.ncollision.numpy()[0]),flags=d.overflow.numpy().tolist(),efc=d.nefc.numpy().tolist()))
    record['limits']=limits
    return record
def check(d):
    print(d['versions'],d['mass'],d['gaps'],d['limits'])
    for r in d['limits']:
        print('capacity',r)
        assert (r['cap']<4)==(r['stored']!=[0,1,2,3])
    assert max(abs(f-1.) for f in d['mass'])<1e-6
    for label in ('host','mjwarp','xpbd','zero'):
        r=d[label]
        assert len(r['z'])==N and len(r['ms'])==5 and len(r['contacts'])==N
        e=max(abs(x-(z-9.81*H**2*j*(j+1)/2)) for j,row in enumerate(r['z'][:60],1) for z,x in zip(Z,row))
        assert e<1.e-4
        m=statistics.median(r['ms'])
        print(label,e,round(m,4),round(N*H*4/m*1000,3),min(row[0] for row in r['z']),r['z'][-1],next(i for i,t in enumerate(r['contacts']) if t),max(r['contacts']))
    for k in ('mjwarp','xpbd','zero'):
        print(k,max(abs(a-b) for row,ref in zip(d[k]['z'],d['host']['z']) for a,b in zip(row,ref)))
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
