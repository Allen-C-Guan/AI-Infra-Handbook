"""Synthetic, untrained jointed figure. CoM and contact metrics are in simulator units."""
import math
def xml(dense=False):
    limbs=''
    for side,sign in [('left',1),('right',-1)]:
        if dense:
            feet=''.join(f'<geom type="box" pos="{x} {y} -.065" size=".038 .024 .025"/>' for x in (-.08,0,.08) for y in (-.026,.026))
        else:
            feet='<geom type="box" pos="0 0 -.065" size=".118 .05 .025"/>'
        limbs+=f"""
        <body name="{side}_thigh" pos="0 {sign*.11} 0">
            <joint name="{side}_hip" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".047" mass="5"/>
            <body name="{side}_knee" pos="0 0 -.4">
                <joint name="{side}_knee" axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".041" mass="3"/>
                <body name="{side}_foot" pos="0 0 -.4">
                    <joint name="{side}_ankle" axis="0 1 0"/>
                    <joint name="{side}_roll" axis="1 0 0"/>
                    <inertial pos="0 0 -.065" mass="1" diaginertia=".0012 .005 .0055"/>
                    {feet}
                </body>
            </body>
        </body>
        <body name="{side}_arm" pos="0 {sign*.24} .39">
            <joint name="{side}_shoulder" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".038" mass="2"/>
        </body>"""
    return f"""<mujoco><compiler angle="radian"/><option timestep=".002" solver="Newton" iterations="8" tolerance="1e-8"/>
    <default><joint type="hinge" damping="2" armature=".2"/>
    <geom friction=".9 .005 .0001" contype="2" conaffinity="1" solref=".01 1"/></default>
    <worldbody><geom type="plane" size="0 0 .1" contype="1" conaffinity="2"/>
    <body name="pelvis" pos="0 0 .895"><freejoint/>
    <geom type="box" size=".09 .155 .065" mass="6"/>
    <geom type="box" pos="0 0 .26" size=".1 .17 .19" mass="18"/>
    <geom type="sphere" pos="0 0 .56" size=".095" mass="4"/>
    {limbs}</body></worldbody></mujoco>"""
def init(m,d,angle):
    import mujoco as mj
    mj.mj_resetData(m,d)
    d.qpos[3:7]=[math.cos(angle/2),0.,math.sin(angle/2),0.]
    mj.mj_forward(m,d)
def observe(d):return d.qpos[7:].copy(),d.qvel[6:].copy()
def feedback(d,obs):
    import numpy as np
    q,v=obs
    d.qfrc_applied[6:]=np.clip(-640*q-21*v,-110.,110.)
def progress(m,d,j,force,queue):
    import mujoco as mj
    queue.append(observe(d))
    feedback(d,queue.pop(0))
    d.xfrc_applied[1,0]=force if 20<=j<30 else 0.
    mj.mj_step(m,d,nstep=5)
def halt(d):
    w,x,y,z=d.qpos[3:7]
    return d.qpos[2]<.68 or 1.-2.*(x*x+y*y)<math.cos(math.radians(40))

