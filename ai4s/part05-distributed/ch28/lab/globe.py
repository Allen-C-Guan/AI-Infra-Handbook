"""Structural audit of one global graph. No model inference. Single host, Linux."""
from pathlib import Path
from importlib.metadata import version
import sys,json,multiprocessing as mp
import numpy as np
from scipy.spatial import cKDTree
from sources import verify,sha,commit,pins

def dump(p,obj):
    with Path(p).open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
def digest(a):
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha=sha(a.tobytes()))
def degree(i,n):
    b=np.bincount(i,minlength=n)
    assert len(b)==n
    return dict(nodes=n,lo=int(b.min()),maximum=int(b.max()),argmax=int(b.argmax()),
        median=float(np.median(b)),q99=float(np.quantile(b,.99)),
        mean=float(b.mean()),variance=float(b.var()),total=int(b.sum()),
        hist=np.bincount(b).tolist()if b.max()<100 else None)
def info(name,e,counts,steps):
    a,b=e;n,m=counts
    assert len(a)==len(b)
    return dict(name=name,read=degree(a,n),reduce=degree(b,m),steps=steps,
        visits=steps*len(a),send=digest(a),recv=digest(b))
def bands(start):
    rows=lat[start:start+12]
    out,sender=gm.in_mesh_triangle_indices(grid_latitude=rows,grid_longitude=lon,mesh=mesh)
    assert np.array_equal(out,np.repeat(np.arange(len(rows)*len(lon)),3))
    assert (np.diff(np.sort(sender.reshape(-1,3)),axis=1)>0).all()
    return sender
def build(path,cache,workers):
    global lat,lon,mesh,gm
    verify(cache)
    sys.path.insert(0,str(cache))
    from weathernext.utils import icosahedral_mesh as ico
    from weathernext.utils.legacy import grid_mesh_connectivity as gm
    for mod in [ico,gm]:
        assert Path(mod.__file__).resolve().is_relative_to(cache)
    chain=ico.get_hierarchy_of_triangular_meshes_for_sphere(6)
    mesh=chain[-1];v=mesh.vertices;M=len(v);G=721*1440
    levels=[(len(m.vertices),len(m.faces))for m in chain]
    assert levels==[(10*4**i+2,20*4**i)for i in range(7)]
    i,j=ico.faces_to_edges(mesh.faces)
    longest=np.linalg.norm(v[i]-v[j],axis=-1).max()
    radius=float(longest*0.6)
    a,b=ico.faces_to_edges(ico.merge_meshes(chain).faces)
    assert np.array_equal(np.sort(a.astype(np.int64)*M+b),np.sort(b.astype(np.int64)*M+a))
    tree=cKDTree(v)
    coords=[];keys=[];stats=[]
    for t in (np.float32,np.float64):
        lt=np.arange(-90,90.25,.25,dtype=t);ln=np.arange(0,360,.25,dtype=t)
        u,w=gm.radius_query_indices(grid_latitude=lt,grid_longitude=ln,mesh=mesh,radius=radius)
        pts=gm._grid_lat_lon_to_coordinates(lt,ln).reshape(-1,3).astype(np.float64)
        counts=tree.query_ball_point(pts,radius,eps=0,return_length=True)
        assert np.array_equal(counts,np.bincount(u,minlength=G))
        code=u*M+w
        assert len(code)==len(np.unique(code))
        keys.append(code);coords.append(pts)
        stats.append(info('G2M '+t.__name__,(u,w),(G,M),1))
        if t==np.float32:lat,lon=lt,ln;src,dst=u,w
    boundary={}
    for k,tag in enumerate(['only32','only64']):
        code=np.setdiff1d(keys[k],keys[1-k],assume_unique=True)
        i,j=divmod(code,M)
        delta=np.array([np.linalg.norm(x[i]-v[j],axis=1)-radius for x in coords])
        assert np.all(delta[k]<=0) and np.all(delta[1-k]>0)
        boundary[tag]=[[int(x),int(y),float(lat[x//1440]),float(lon[x%1440]),float(f),float(g)]
                    for x,y,f,g in zip(i,j,*delta)]
    # A change in the radius is a different experiment from a change of dtype.
    band=[[q,int(tree.query_ball_point(coords[0],radius+q,eps=0,return_length=True).sum())]
          for q in (-1e-6,-1e-7,-1e-8,0.,1e-8,1e-7,1e-6)]
    with mp.get_context('fork').Pool(workers)as pool:
        end=np.concatenate(pool.map(bands,range(0,len(lat),12)))
    dest=np.repeat(np.arange(G),3)
    edges=[(src,dst),(a,b),(end,dest)]
    graphs=[stats[0],info('M2M',(a,b),(M,M),16),info('M2G',(end,dest),(M,G),1)]
    out=dict(commit=commit,pins=pins,versions={k:version(k)for k in ['numpy','scipy','trimesh','rtree']},
        paper=[1618746,327660,3114720],levels=levels,mesh=digest(v),lat=digest(lat),lon=digest(lon),
        radius=radius,longest=float(longest),graphs=graphs,double=stats[1],delta=boundary,
        band=band,query_eps=0,workers=workers)
    dump(path/'global.json',out)
    # Exact arrays stay in the reader's work directory, not in the published JSON.
    np.savez(path/'edges.npz',g2m=src,g2m_dst=dst,inner=a,inner_dst=b,m2g=end,grid=dest,
             vertex=v,lat=lat,lon=lon,xyz=coords[0])
    print('visits',sum(g['visits']for g in graphs),'FP32',len(src),'FP64',len(keys[1]))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p=Path(sys.argv[1]).resolve();p.mkdir()
    build(p,Path(sys.argv[2]).resolve(),int(sys.argv[3])if len(sys.argv)>3 else 4)
