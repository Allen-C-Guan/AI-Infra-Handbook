"""True MuJoCo state branching, one limited solver iteration, replayed closed-loop driver state."""
from pathlib import Path
import math,hashlib,sys,json,random
P=Path(__file__).resolve().parents[2]/'results/advanced/L53.json'
def sha(b):return hashlib.sha256(b).hexdigest()
def wrapper(seed,restore,cycle=17):
    rng=random.Random(seed)
    trace=[]
    held=[0.,0.]
    frames=[]
    for i in range(49):
        if i==cycle:
            snapshot=(rng.getstate(),held.copy(),i%5)
            if restore in ('exact','no_rng','no_queue','no_clock'):
                rng=random.Random(seed)
                if restore!='no_rng':rng.setstate(snapshot[0])
                held=snapshot[1] if restore!='no_queue' else [0.,0.]
        action=held.pop(0)
        held.append(rng.choice([-3,-2,-1,1,2,3]))
        if (i-(cycle if restore=='no_clock' and i>=cycle else 0))%5==0:frames.append(i)
        trace.append(action)
    return trace,frames
def run():
    import mujoco as mj,numpy as np
    bodies=''.join(f'<body pos="0 0 {.026+.051*i}"><freejoint/><geom type="box" size=".1 .05 .025" mass="1"/></body>' for i in range(3))
    xml=f"""<mujoco><option solver="CG" iterations="1" tolerance="1e-12" timestep=".002"/>
    <worldbody><light pos="0 0 1"/><camera name="eye" pos="0 -.7 .42" xyaxes="1 0 0 0 .4 .9"/>
    <geom type="plane" size="0 0 .1"/>{bodies}</worldbody></mujoco>"""
    m=mj.MjModel.from_xml_string(xml)
    sig=mj.mjtState.mjSTATE_INTEGRATION
    drop=int(sig)^int(mj.mjtState.mjSTATE_WARMSTART)
    def dump(d,flags=sig):
        arr=np.empty(mj.mj_stateSize(m,flags))
        mj.mj_getState(m,d,arr,flags)
        return arr
    def restore(arr,flags):
        d=mj.MjData(m)
        mj.mj_setState(m,d,arr,flags)
        return d
    d=mj.MjData(m)
    d.qvel[12]=.42
    d.qfrc_applied[12]=.4
    d.xfrc_applied[1,1]=.05
    groups=[]
    for step in [8,32,96,161]:
        mj.mj_resetData(m,d)
        d.qvel[12]=.42
        d.qfrc_applied[12]=.4
        d.xfrc_applied[1,1]=.05
        mj.mj_step(m,d,nstep=step)
        saved=dump(d)
        variants={'full':restore(saved,sig),'cold':restore(dump(d,drop),drop),
                  'force':restore(dump(d,int(sig)^128^256),int(sig)^128^256),
                  'motion':restore(dump(d,7),7),'pose':restore(dump(d,3),3)}
        def advance(a):
            seq=[]
            for _ in range(64):
                mj.mj_step(m,a)
                seq.append([a.qpos.copy(),a.qvel.copy(),a.ncon])
            return seq
        true=advance(d)
        end=sha(dump(d).tobytes())
        compare={}
        for name,other in variants.items():
            path=advance(other)
            diffs=[max(abs(x[0]-y[0])) for x,y in zip(path,true)]
            endq,refq=[v[-1][0].reshape(-1,7) for v in (path,true)]
            angle=2*np.arccos(np.minimum(1,np.abs(np.sum(endq[:,3:]*refq[:,3:],axis=1))))
            compare[name]=dict(displacement=float(np.linalg.norm(endq[:,:3]-refq[:,:3],axis=1).max()),
                angle=float(angle.max()),first=diffs[0],end=diffs[-1],vel=float(max(abs(path[-1][1]-true[-1][1]))),
                mismatch=next((j+1 for j,(x,y) in enumerate(zip(path,true)) if x[2]!=y[2]),None),
                digest=sha(dump(other).tobytes()))
        groups.append(dict(step=step,state=saved.tolist(),target=end,compare=compare))
    last=restore(np.array(groups[-1]['state']),sig)
    mj.mj_forward(m,last)
    with mj.Renderer(m,height=96,width=128) as renderer:
        def shot(d):
            renderer.update_scene(d,camera='eye')
            return renderer.render().copy()
        old=shot(last)
        mj.mj_resetData(m,last)
        mj.mj_forward(m,last)
        new=shot(last)
    return dict(mj=mj.__version__,hash=sha(xml.encode()),fields=dict(full=mj.mj_stateSize(m,sig),cold=mj.mj_stateSize(m,drop),motion=mj.mj_stateSize(m,7)),
        groups=groups,images=dict(before=sha(old.tobytes()),after=sha(new.tobytes()),changed=int((old!=new).any(-1).sum())))
def check(d):
    print(d['fields'],d['images'])
    assert d['images']['changed']>0 and d['images']['before']!=d['images']['after']
    for r in d['groups']:
        assert r['compare']['full']['digest']==r['target'] and r['compare']['full']['end']==0
        assert len(r['state'])==d['fields']['full']
        print(r['step'],{k:(round(v['first'],9),round(v['end'],7),v['mismatch']) for k,v in r['compare'].items()})
    assert any(r['compare']['cold']['first']>1.e-10 for r in d['groups'])
    base=wrapper(3153,'keep')
    assert wrapper(3153,'exact')==base
    for name in ['no_rng','no_queue','no_clock']:
        q=wrapper(3153,name)
        print(name,next((i for i,(a,b) in enumerate(zip(q[0],base[0])) if a!=b),None),q[1])
        assert q!=base
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
