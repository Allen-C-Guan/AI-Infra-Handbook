"""Conservative sphere candidates and independent MuJoCo contact Jacobian checks."""
from pathlib import Path
import itertools,math,json,sys
P=Path(__file__).resolve().parents[2]/'results/advanced/L47.json'
def make(n,spacing):
    return [((i%4)*spacing,(i//4%4)*spacing,(i//16)*spacing) for i in range(n)]
def build(n,spacing,capacity):
    centers=make(n,spacing)
    radius=5
    cells={}
    for i,xyz in enumerate(centers):
        for k in itertools.product(*(range((x-radius)//12,(x+radius)//12+1) for x in xyz)):
            cells.setdefault(k,[]).append(i)
    pairs=[pair for lst in cells.values() for pair in itertools.combinations(lst,2)]
    def dif(a,b):return [u-v for u,v in zip(centers[a],centers[b])]
    coarse=sorted(pair for pair in set(pairs) if max(map(abs,dif(*pair)))<=2*radius)
    def touch(a,b):return sum(v*v for v in dif(a,b))<=(2*radius)**2
    ref=[p for p in itertools.combinations(range(n),2) if touch(*p)]
    hits=list(filter(lambda p:touch(*p),coarse))
    assert hits==ref
    counts=[0]*n
    for a,b in hits:counts[a]+=1
    offsets=[0,*itertools.accumulate(counts)]
    slots=[None]*offsets[-1]
    cursor=offsets[:-1]
    for a,b in hits:
        slots[cursor[a]]=[a,b]
        cursor[a]+=1
    assert cursor==offsets[1:] and slots==[list(v) for v in ref]
    lost=sum(touch(*p) for p in coarse[capacity:])
    return dict(n=n,spacing=spacing,capacity=capacity,raw=len(pairs),unique=len(set(pairs)),aabb=len(coarse),
               hits=len(hits),lost=lost,offsets=offsets,pairs=slots,fallback=len(coarse)>capacity)
def real():
    import mujoco as mj,numpy as np
    out={}
    for key in ('plane','sphere','same','box'):
        g={'plane':'<geom type="plane" size="0 0 .1"/>',
           'sphere':'<body><freejoint/><geom type="sphere" size=".12"/></body>',
           'same':'<body><freejoint/><geom type="sphere" size=".12"/></body>',
           'box':'<body><freejoint/><geom type="box" size=".2 .15 .12"/></body>'}[key]
        pos={'plane':'0 0 .09','sphere':'.21 0 0','same':'0 0 0','box':'.29 .08 .04'}[key]
        xml=f"""<mujoco><option jacobian="dense" gravity="0 0 0"/><default><geom condim="1"/></default>
        <worldbody>{g}<body pos="{pos}"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>"""
        model=mj.MjModel.from_xml_string(xml)
        d=mj.MjData(model)
        d.qvel[:]=np.arange(model.nv)*.1+.05
        mj.mj_forward(model,d)
        assert d.ncon==1
        contact=d.contact[0]
        a,b=[model.geom_bodyid[i] for i in contact.geom]
        point=contact.pos.copy()
        unit=contact.frame[:3].copy()
        jac=np.zeros(model.nv)
        for sign,idx in ((-1,a),(1,b)):
            if idx==0:continue
            base=model.jnt_dofadr[model.body_jntadr[idx]]
            jac[base:base+3]=sign*unit
            jac[base+3:base+6]=sign*np.cross(point-d.xpos[idx],unit)
        measured=d.efc_J.reshape(-1,model.nv)[contact.efc_address]
        residual=np.abs(jac-measured).max()
        assert residual<1e-12
        out[key]=dict(distance=float(contact.dist),body=[int(a),int(b)],point=point.tolist(),normal=unit.tolist(),
                      J=measured.tolist(),qvel=d.qvel.tolist(),rate=float(measured@d.qvel),err=float(residual))
    return out
def run():
    rec=real()
    return dict(real=rec,grid=[build(n,spacing,192) for n,spacing in [(32,16),(32,8),(36,8),(48,8),(48,5)]])
def check(d):
    for row in d['grid']:
        assert row==build(row['n'],row['spacing'],row['capacity'])
        print(*(row[k] for k in ['n','spacing','raw','unique','aabb','hits','lost','fallback']))
    for k,s in d['real'].items():
        print(k,s['distance'],s['normal'],s['point'],s['J'],s['rate'])
        assert abs(s['distance']-(-.22 if k=='same' else -.01))<1e-12
        assert abs(math.hypot(*s['normal'])-1)<1e-12
        assert s['err']<1e-12 and abs(sum(a*b for a,b in zip(s['J'],s['qvel']))-s['rate'])<1.e-12
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
