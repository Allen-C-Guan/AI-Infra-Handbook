"""Navigation control subset, collision checked at every substep. MuJoCo metric units."""
from pathlib import Path
import json,random,time,math,statistics,sys
P=Path(__file__).resolve().parents[2]/'results/advanced/L58-nav.json'
def route(i):
    sign=1 if i%2==0 else -1
    rng=random.Random(5800+i)
    return (.02*rng.uniform(-1,1),.14*sign,0. if i in (2,5) else -.19*sign)
def run():
    import mujoco as mj
    rows=[]
    for i in range(8):
        start,obstacle,goal=route(i)
        xml=f"""<mujoco><option timestep=".005" gravity="0 0 0"/><worldbody>
        <geom type="box" size=".04 .16 .10" pos=".55 {obstacle} .10"/>
        <body pos="0 0 .1"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
        <geom type="cylinder" size=".06 .07" mass="1"/></body></worldbody></mujoco>"""
        m=mj.MjModel.from_xml_string(xml)
        d=mj.MjData(m)
        def episode():
            mj.mj_resetData(m,d)
            d.qpos[1]=start
            history=[]
            ticks=0
            reason='timeout'
            for j in range(64):
                x,y=d.qpos
                target=goal if x<.72 else 0.
                force=[10*(.48-d.qvel[0]),10*(min(.55,max(-.55,4*(target-y)))-d.qvel[1])]
                d.qfrc_applied[:]=force
                for count in range(1,11):
                    mj.mj_step(m,d)
                    ticks+=1
                    if d.ncon:
                        reason='collision'
                        break
                if reason!='collision' and d.qpos[0]>=1. and abs(d.qpos[1])<.09:reason='goal'
                history.append(dict(j=j,cmd=force,x=d.qpos.tolist(),ticks=count,time=round(d.time,6),contacts=d.ncon))
                if reason!='timeout':break
            return dict(result=reason,records=history,ticks=ticks)
        ref=episode()
        times=[]
        for _ in range(7):
            start_ns=time.perf_counter_ns()
            y=episode()
            times.append((time.perf_counter_ns()-start_ns)/1e6)
            assert ref==y
        rows.append(dict(i=i,seed=5800+i,start=start,obstacle=obstacle,goal=goal,ms=times,**ref))
    return dict(version=mj.__version__,rows=rows)
def check(d):
    for r in d['rows']:
        assert route(r['i'])==(r['start'],r['obstacle'],r['goal'])
        assert r['ticks']==sum(p['ticks'] for p in r['records'])
        s=r['records'][-1]
        assert s['time']==round(r['ticks']*.005,6)
        assert bool(s['contacts'])==(r['result']=='collision')
        print(r['i'],r['result'],len(r['records']),s['ticks'],s['time'],round(statistics.median(r['ms']),3))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
