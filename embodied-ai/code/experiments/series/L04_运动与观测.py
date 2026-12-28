"""Run a one-dimensional slide in MuJoCo 3.5.0; recheck older independent logs."""
import json
from pathlib import Path
from statistics import median
import csv

ROOT=Path(__file__).resolve().parents[2]/"results"


def integrate(h, n, method):
    x,v=1.,0.
    for _ in range(n):
        if method=="explicit":
            x,v=x+h*v,v-h*x
        else:
            v-=h*x
            x+=h*v
    return (x*x+v*v)/2


def repeat_with_action(action):
    import mujoco
    model=mujoco.MjModel.from_xml_string("""
    <mujoco>
    <option timestep="0.002" gravity="0 0 0" integrator="Euler"/>
    <worldbody><body name="block">
        <joint name="x" type="slide" axis="1 0 0" damping="0"/>
        <geom type="box" size="0.02 0.02 0.02" mass="0.1"/>
    </body></worldbody>
    <actuator><motor joint="x" gear="1"/></actuator></mujoco>""")
    d=mujoco.MjData(model)
    d.ctrl[0]=action
    for _ in range(10):
        mujoco.mj_step(model,d)
    assert abs(d.qvel[0]-.2*action)<1e-10 and abs(d.qpos[0]-.0022*action)<1e-10
    return dict(version=mujoco.__version__,force_N=action,x_m=d.qpos[0],v_mps=d.qvel[0],time_s=d.time)


def medians(file,group,key,skip=0):
    with (ROOT/(file+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        if int(r["rep"]) < skip:
            continue
        groups.setdefault('/'.join(r[k] for k in group),[]).append(float(r[key]))
    return {label:median(values) for label,values in groups.items()}


if __name__=="__main__":
    import sys
    out=ROOT/'series/L04.json'
    out.parent.mkdir(exist_ok=True)
    if '--records' in sys.argv:
        slides=json.loads(out.read_text())['slides']
    else:
        slides=[repeat_with_action(a) for a in (1,0,-1)]
    result=dict(slides=slides,oscillator={method:integrate(.1,100,method) for method in ['explicit','semi']},
            step_us=medians("e03_step",["balls","gravity"],"us_per_step"),
            wall_s=medians("e04_pipeline",["period"],"seconds",skip=1),
            roundtrip_ms=medians("e03_parallel",["n","device","group"],"policy_roundtrip_ms"))
    if '--records' in sys.argv:
        assert result==json.loads(out.read_text())
    else:
        out.write_text(json.dumps(result,indent=2)+"\n")
    print(result['oscillator'],result['wall_s'],slides[0])
