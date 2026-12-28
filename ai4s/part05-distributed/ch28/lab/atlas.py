"""Four owners, three directed graphs. Counts refer to rows, not link traffic."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from importlib.metadata import version
from sources import sha

def workload(x):
    v=np.asarray(x,dtype=np.float64)
    return dict(by=list(map(int,x)),mean=float(v.mean()),maximum=int(v.max()),
                peak=float(v.max()/v.mean())if v.mean() else 0.,variance=float(v.var()))

def directed(source,target,src_part,dst_part,p):
    # Row index is the source owner. Column index is the receiving owner.
    first=src_part[source].astype(np.int64)
    second=dst_part[target].astype(np.int64)
    total=np.bincount(first*p+second,minlength=p*p).reshape(p,p)
    cut=first!=second
    # One per (global source, receiving rank), not one per undirected link.
    keys=np.unique(source[cut].astype(np.int64)*p+second[cut])
    counts=np.bincount(src_part[keys//p].astype(np.int64)*p+keys%p,minlength=p*p).reshape(p,p)
    assert not counts.trace() and (counts<=total).all()
    return dict(edges=total.tolist(),plan=counts.tolist(),cross=int(cut.sum()),remote=int(len(keys)),
               read=workload(total.sum(1)),merge=workload(total.sum(0)),
               send=workload(counts.sum(1)),recv=workload(counts.sum(0)))

def restrict(source,target,src_part,dst_part,p):
    # Independent counting, this time by receiving rank.
    sends=np.zeros((p,p),dtype=np.int64)
    for dest in range(p):
        src=np.unique(source[dst_part[target]==dest])
        sends[:,dest]=np.bincount(src_part[src],minlength=p)
        sends[dest,dest]=0
    return sends.tolist()

def part_by_work(order,cost,p):
    # Contiguous in supplied order; a target row cannot be split.
    mid=cost[order].cumsum()-cost[order]*.5
    z=np.empty(len(order),dtype=np.int32)
    z[order]=(mid*p/cost.sum()).astype(np.int32)
    return z

def graphcut(a,b,n,p,volume=False,weights=None):
    import pymetis as pm
    key=np.unique(a.astype(np.int64)*n+b)
    assert len(key)==len(a)and not np.any(a==b)
    assert np.array_equal(key,np.sort(b.astype(np.int64)*n+a))
    ptr=np.r_[0,np.bincount(a,minlength=n).cumsum()]
    obj=pm.ObjType.VOL if volume else pm.ObjType.CUT
    cfg=pm.Options(seed=28,objtype=obj)
    gr=pm.CSRAdjacency(ptr,key%n)
    assignment=pm.part_graph(p,adjacency=gr,recursive=False,options=cfg,
                             vweights=None if weights is None else list(map(int,weights)))
    return np.asarray(assignment.vertex_part,dtype=np.int32),int(assignment.edge_cuts)

def summary(A,B,edges,p):
    result=dict(grid=workload(np.bincount(A,minlength=p)),mesh=workload(np.bincount(B,minlength=p)),
        id=[sha(v.astype('<i4').tobytes())for v in (A,B)])
    rows=[];agg=np.zeros(p,dtype=np.int64)
    for key,(u,v),a,b,steps in zip(('in','core','out'),edges,[A,B,B],[B,B,A],[1,16,1]):
        r=directed(u,v,a,b,p)
        assert r['plan']==restrict(u,v,a,b,p)
        result[key]=r
        rows.append(steps*r['remote'])
        agg+=steps*np.array(r['merge']['by'])
    result['row_total']=sum(rows)
    result['row_breakdown']=rows
    result['visits']=workload(agg)
    result['stage_maxima']=sum(result[k]['merge']['maximum']*i for k,i in zip(('in','core','out'),[1,16,1]))
    return result

def main(root,out):
    z=np.load(root/'edges.npz')
    edges=[(z['g2m'],z['g2m_dst']),(z['inner'],z['inner_dst']),(z['m2g'],z['grid'])]
    v=z['vertex'];p=4;M=len(v);G=len(z['xyz'])
    a,b=edges[1]
    x,y=edges[0]
    # A stable nearest incoming mesh point for each grid point.
    dr=((v[y]-z['xyz'][x])**2).sum(axis=1)
    order=np.lexsort((y,dr,x))
    start=np.r_[0,np.bincount(x).cumsum()[:-1]]
    nearest=y[order[start]]
    assert np.array_equal(x[order[start]],np.arange(G))
    choices={}
    def add(k,A,B,meta=None):
        r=summary(A.astype(np.int32),B.astype(np.int32),edges,p)
        if meta:r['backend']=meta
        choices[k]=r
        print(k,r['visits']['maximum'],r['stage_maxima'],r['row_breakdown'],r['row_total'],flush=True)
    add('id',np.arange(G)*p//G,np.arange(M)*p//M)
    def sector(deg):return (np.floor(np.mod(deg,360.)/(360/p)).astype(np.int32)%p)
    B=sector(np.rad2deg(np.arctan2(v[:,1].astype(float),v[:,0].astype(float))))
    A=sector(np.tile(z['lon'],len(z['lat'])))
    add('longitude',A,B)
    add('near',B[nearest],B)
    counts=np.bincount(y,minlength=M)
    inside=np.bincount(b,minlength=M)
    # Sort once by latitude then by the original ID. Compare two balancing objectives.
    orient=np.lexsort((np.arange(M),v[:,2]))
    weights=counts+16*inside+3*np.bincount(nearest,minlength=M)
    for name,cost in [('latitude',np.ones(M,dtype=np.int64)),('entry',counts),('weighted',weights)]:
        B=part_by_work(orient,cost,p)
        add(name,B[nearest],B)
    for name,vol,weight in [('cut',False,None),('volume',True,None),('costcut',False,weights),('costvol',True,weights)]:
        B,obj=graphcut(a,b,M,p,vol,weight)
        add(name,B[nearest],B,dict(objective=obj,volume=vol,weighted=weight is not None))
        q=choices[name]['core']
        assert (obj==q['remote']if vol else 2*obj==q['cross']),(name,obj,q['remote'],q['cross'])
    from constraints import multi
    # Check the adapter by an equivalent one-column call before changing ncon.
    same,objective=multi(a,b,weights[:,None],p,False,None)
    assert sha(same.astype('<i4').tobytes())==choices['costcut']['id'][1]
    assert objective==choices['costcut']['backend']['objective']
    columns=np.stack([counts,inside,3*np.bincount(nearest,minlength=M)],axis=1)
    assert np.array_equal(columns@np.array([1,16,1]),weights)
    for label,vol,limit in [('three',False,30),('threevol',True,30),('tight',False,5)]:
        B,obj=multi(a,b,columns,p,vol,limit)
        add(label,B[nearest],B,dict(objective=obj,volume=vol,constraints=3,ufactor=limit))
        q=choices[label]['core']
        assert (obj==q['remote']if vol else 2*obj==q['cross'])
    totals=dict(p=p,metis=version('pymetis'),seed=28,owners=choices,weight_sum=int(weights.sum()),
                nearest=sha(nearest.astype('<i4').tobytes()))
    with out.open('x')as f:json.dump(totals,f,allow_nan=False,indent=1)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable asserts')
    main(Path(sys.argv[1]),Path(sys.argv[2]))
