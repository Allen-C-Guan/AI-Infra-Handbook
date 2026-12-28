"""Teaching bench: a Cartesian target, a conditional grasp weld and a free cylindrical proxy.
No claim of a simulated finger grasp. Coordinates in m. The release region is a marked point."""
import math
def targets(pick,place,high):
    return [(-.16,.19,0),(pick,.19,0),(pick,.02,0),(pick,.02,1),
            (pick,high,1),(place,high,1),(place,.022,1),(place,.022,0),(place,.19,0)]
def check_path(pick,place,high,wall):
    if max(abs(pick),abs(place))>.245 or high>.25:return 'reach'
    if min(abs(pick),abs(place))<.055 or high-.02<=wall+.004:return 'wall'
    return 'ok'
def model(start,wall):
    import mujoco as mj
    xml=f"""<mujoco><option timestep=".002" gravity="0 0 -9.81" iterations="15"/>
    <worldbody><geom name="floor" type="plane" size="0 0 .1"/>
    <geom name="wall" type="box" pos="0 0 {wall/2}" size=".02 .08 {wall/2}"/>
    <body name="tool" mocap="true" pos="-.16 0 .19"><site size=".004"/></body>
    <body name="bowl" pos="{start} 0 .02"><freejoint/>
    <geom name="object" type="cylinder" size=".026 .02" mass=".12" rgba=".1 .1 .1 1"/></body></worldbody>
    <equality><weld body1="tool" body2="bowl" active="false" relpose="0 0 0 1 0 0 0" solref=".006 1"/></equality>
    </mujoco>"""
    return mj.MjModel.from_xml_string(xml)
def run(start,target,wall,pick,place,high):
    import mujoco as mj
    import numpy as np
    m=model(start,wall)
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    last=targets(pick,place,high)[0]
    p0=0.
    steps=0
    hit=False
    lifted=False
    accepted=False
    records=[]
    for j,goal in enumerate(targets(pick,place,high)[1:],1):
        travel=math.dist(last[:2],goal[:2])
        length=max(12,math.ceil(travel/.002))
        if goal[2] and not last[2]:
            accepted=abs(goal[0]-d.qpos[0])<=.012 and abs(goal[1]-d.qpos[2])<=.006
            if accepted:
                d.eq_active[0]=1
                p0=d.qpos[0]-goal[0]
        if last[2] and not goal[2]:d.eq_active[0]=0
        for j0 in range(1,length+1):
            u=j0/length
            x,z=[last[k]+(goal[k]-last[k])*u for k in range(2)]
            d.mocap_pos[0]=[x+p0,0.,z]
            mj.mj_step(m,d)
            hit=hit or any(1 in c.geom for c in d.contact)
            lifted=lifted or d.qpos[2]>.08
            steps+=1
        records.append([j,steps,*goal,float(d.qpos[0]),float(d.qpos[2]),bool(d.eq_active[0])])
        last=goal
    mj.mj_step(m,d,nstep=80)
    end=d.qpos[:3].tolist()
    drift=abs(end[0]-target)
    success=accepted and lifted and not hit and not d.eq_active[0] and drift<=.012 and abs(end[2]-.02)<=.002
    return dict(steps=steps+80,accepted=bool(accepted),lifted=bool(lifted),hit=bool(hit),
                end=end,error=drift,success=bool(success),path=records)

