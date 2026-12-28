"""Two true MuJoCo depth views of a box on a plane. No external simulator assets."""
from pathlib import Path
import math,sys,json,gzip,struct,hashlib
BASE=Path(__file__).resolve().parents[2]/'results/advanced'
P=BASE/'L45-view.json'
Z=BASE/'L45-depth.bin.gz'
XML="""<mujoco><statistic extent="2"/><visual><map znear=".02" zfar="3"/>
<quality offsamples="0"/></visual><worldbody>
<geom type="plane" size="0 0 .1"/>
<geom type="box" size=".16 .12 .06" pos=".09 .04 .06"/>
<camera name="top" pos="0 0 1" fovy="48"/>
<camera name="wrist" pos="0 -.6 .8" xyaxes="1 0 0 0 .8 .6" fovy="48"/>
</worldbody></mujoco>"""
H,W=192,256
def run():
    import mujoco as mj,numpy as np
    m=mj.MjModel.from_xml_string(XML)
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    cameras=[]
    raw=b''
    with mj.Renderer(m,height=H,width=W) as rend:
        rend.enable_depth_rendering()
        for i in range(2):
            rend.update_scene(d,camera=i)
            z=rend.render().astype('<f4')
            rot=d.cam_xmat[i].reshape(3,3)@np.diag([1,-1,-1])
            cameras.append(dict(R=rot.tolist(),t=d.cam_xpos[i].tolist(),fovy=float(m.cam_fovy[i])))
            raw+=z.tobytes()
    Z.write_bytes(gzip.compress(raw,mtime=0))
    return dict(version=mj.__version__,shape=[2,H,W],cams=cameras,near=float(m.vis.map.znear*m.stat.extent),
        far=float(m.vis.map.zfar*m.stat.extent),depth=hashlib.sha256(raw).hexdigest(),xml=hashlib.sha256(XML.encode()).hexdigest())
def check(d):
    raw=gzip.decompress(Z.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==d['depth'] and hashlib.sha256(XML.encode()).hexdigest()==d['xml']
    for i,c in enumerate(d['cams']):
        h=H/(2*math.tan(math.radians(c['fovy']/2)))
        z=struct.unpack_from('<%df'%(W*H),raw,i*4*H*W)
        rows=[[],[]]
        for j,value in enumerate(z):
            assert d['near']<value<d['far']
            v,u=divmod(j,W)
            p=[value*(u-(W-1)/2)/h,value*(v-(H-1)/2)/h,value]
            x,y,world_z=[a+sum(q*b for q,b in zip(r,p)) for r,a in zip(c['R'],c['t'])]
            if abs(x-.09)<.14 and abs(y-.04)<.1:rows[0].append(abs(world_z-.12))
            if abs(x-.09)>.20 or abs(y-.04)>.16:rows[1].append(abs(world_z))
        print(i,'f',h,'center',z[96*256+128],[(len(x),max(x)) for x in rows])
        assert min(map(len,rows))>1000 and max(map(max,rows))<1e-5
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
