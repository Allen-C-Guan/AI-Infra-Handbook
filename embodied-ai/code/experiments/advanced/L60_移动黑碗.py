"""Execute a pinned MimicGen relative-pose utility; compare four transfer plans on a MuJoCo proxy."""
import ast,hashlib,json,sys,math,itertools
from pathlib import Path
import bowl_scene as scene
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L60.json'
def upstream(np):
    path='mimicgen/utils/pose_utils.py'
    src=(ROOT/'.cache/follow/mim/src'/path).read_bytes()
    digest=json.loads((ROOT/'fixtures/advanced/mim.json').read_text())['files'][path]['sha256']
    assert hashlib.sha256(src).hexdigest()==digest
    funcs={'pose_inv','pose_in_A_to_pose_in_B','transform_source_data_segment_using_object_pose'}
    ns={'np':np}
    exec(compile(ast.Module(body=[v for v in ast.parse(src).body if isinstance(v,ast.FunctionDef) and v.name in funcs],type_ignores=[]),path,'exec'),ns)
    return ns['transform_source_data_segment_using_object_pose']
def plan(key,dx,dy,wall,bias):
    pick=-.16+dx+bias
    if key=='shift':return pick,.16+dx+bias,.14
    if key=='piece':return pick,.16+dy,.14
    high=.22 if wall>.11 else .14
    if key=='retrieve':return pick,.16+dy,high
    if key=='refine':return -.16+dx,.16+dy,high
    raise KeyError(key)
def run():
    import numpy as np,mujoco
    transfer=upstream(np)
    obj=np.eye(4)
    obj[0,3]=-.16
    nxt=np.eye(4)
    nxt[:2,:2]=[[0.,-1.],[1.,0.]]
    nxt[0,3]=-.13
    pose=np.stack([obj.copy(),obj.copy()])
    pose[0,:3,3]+=[.01,0.,.14]
    pose[1,:3,3]+=[0.,0.,.02]
    moved=transfer(nxt,pose,obj)
    rows=[]
    for i,case in enumerate(itertools.product((0.,.03,-.02,.10),(0.,-.025,.105),(.06,.165),(0.,.018))):
        dx,dy,wall,bias=case
        for key in ('shift','piece','retrieve','refine'):
            pick,place,high=plan(key,*case)
            flag=scene.check_path(pick,place,high,wall)
            actual=scene.run(-.16+dx,.16+dy,wall,pick,place,high) if flag=='ok' else None
            rows.append(dict(i=i,case=case,plan=key,command=(pick,place,high),flag=flag,trial=actual))
    negative=scene.run(-.13,.16,.165,-.13,.16,.14)
    return dict(version=mujoco.__version__,moved=moved.tolist(),cases=rows,negative=negative,
        hash=hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest())
def check(d):
    assert d['hash']==hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest()
    assert len(d['cases'])==192 and d['negative']['hit'] and not d['negative']['success']
    assert math.isclose(d['moved'][0][1][3],.01,abs_tol=1e-9)
    print('pose',d['moved'][0])
    for name in ['shift','piece','retrieve','refine']:
        sub=[r for r in d['cases'] if r['plan']==name]
        done=[r for r in sub if r['trial'] is not None]
        accepted=[r for r in done if r['trial']['accepted']]
        success=[r for r in done if r['trial']['success']]
        for r in sub:
            assert tuple(r['command'])==plan(name,*r['case'])
            assert r['flag']==scene.check_path(*r['command'],r['case'][2])
            if r['trial']:
                t=r['trial']
                passed=t['accepted'] and t['lifted'] and not t['hit'] and not t['path'][-1][-1] and t['error']<=.012 and abs(t['end'][2]-.02)<=.002
                assert t['success']==passed
        print(name,len(sub),len(done),len(accepted),len(success),len({tuple(r['case'][:3]) for r in success}))
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
