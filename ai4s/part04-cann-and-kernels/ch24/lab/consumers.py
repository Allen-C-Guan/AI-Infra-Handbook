"""Separate a resident inner contraction from conversion, producer indexing and repetition."""
from steps import *
from combine import Joined

def main(root,dev,wait,seed):
    assert dev!='cpu'
    t.set_default_dtype(t.float64);dtype=t.float32
    eng=Engine(sys.argv[3]);bundle=Joined(sys.argv[3])
    p=compile_table();ir=compile_table(layout='ir')
    plain=Indexed(p,dev,dtype);per=Indexed(ir,dev,dtype)
    sx,sy,sz=p['segments'][1:]
    a=t.tensor(order(sx,'mul','ir'),device=dev)
    inv=t.tensor(order(sx,'ir','mul'),device=dev)
    b=t.tensor(order(sz,'mul','ir'),device=dev)
    assert order(sy,'ir','mul')==list(range(4))
    lab={};watch={}
    for j,(n,degree) in enumerate(((7,3),(256,6),(4096,6),(8192,16))):
        q0=system(n,degree);q=q0.on(dev,dtype);ids=Sources(q0.src,n)
        raw=edge_values(q0)
        gold=native()(*raw);goal=gold.index_select(1,b.cpu())
        x,y,w=prepare(q);features=x.index_select(0,q.src)
        xi=x.index_select(1,a);edge=xi.index_select(0,q.src)
        def menu(x=x,y=y,w=w,s=q.src,ids=ids,z=features,ui=xi,ei=edge,host=q0.src,n=n):
            return dict(
                raw=lambda:eng(z,y,w),
                raw_x=lambda:eng(z,y,w,4),
                raw_index=lambda:plain(z,y,w),
                gather=lambda:eng(x.index_select(0,s),y,w),
                link=lambda:ids.read(eng,x,y,w),
                rebuild=lambda:Sources(host,n).read(eng,x,y,w),
                gather_index=lambda:plain(x.index_select(0,s),y,w),
                resident_ir=lambda:per(ei,y,w),
                from_nodes=lambda:per(ui.index_select(0,s),y,w),
                around=lambda:eng(ui.index_select(0,s).index_select(1,inv),y,w).index_select(1,b),
                before=lambda:ids.read(eng,ui.index_select(1,inv),y,w).index_select(1,b),
                convert=lambda:ei.index_select(1,inv))
        jobs=menu();err={}
        for k,fn in jobs.items():
            target=raw[0] if k=='convert' else goal if k in ('resident_ir','from_nodes','around','before') else gold
            err[k]=diff(fn(),target,3e-5,3e-5)
        r=lab[n]=dict(degree=degree,errors=err,times=timing(jobs,wait,seed+j,31),
                       memory=memory(jobs,wait))
        print(n,r['times']['median'],flush=True)
        if n==4096:watch=jobs
    # A window of new frames, one shared topology and one new parameter version per frame.
    ids=Sources(system(256,6).src,256)
    host=[system(256,6,frame=j)for j in range(4)]
    host=[q._replace(theta=q.theta*(1+.03*j))for j,q in enumerate(host)]
    assert all(t.equal(q.src,host[0].src) and t.equal(q.dst,host[0].dst)for q in host)
    target=[oracle(q)for q in host]
    seq=[q.on(dev,dtype)for q in host]
    def evaluate(k,stage):
        op={'indexed':plain,'kernel':eng,'joint':bundle}[k]
        if k=='joint'and stage=='energy':
            fn=lambda a:layer(a,None,lambda x,y,w:ids.read(eng,x,y,w))
        else:fn=lambda a:layer(a,op)
        return [request(fn,q,stage)for q in seq]
    series={};errors={}
    for j,tag in enumerate(('energy','force','train')):
        calls={k:lambda k=k:evaluate(k,tag)for k in ('indexed','kernel','joint')}
        errors[tag]={k:max(v[0] for zs,ys in zip(fn(),target,strict=True)for v in check_all(zs,ys[:j+1],.0005))for k,fn in calls.items()}
        series[tag]=timing(calls,wait,seed+10+j,17)
        print(tag,series[tag]['median'],flush=True)
    # Change only the connectivity. An old source list passes bounds but delivers the wrong feature row.
    q=seq[0];moved=q._replace(src=q.src.roll(1))
    src=moved.src.cpu()
    fresh=Sources(src,len(q.pos))
    x,y,w=prepare(moved)
    answer=plain(x.index_select(0,moved.src),y,w)
    stale=diff(ids.read(eng,x,y,w),answer,None)
    assert stale[0]>.01
    renewed=diff(fresh.read(eng,x,y,w),answer)
    tr=profile(watch,root/'trace',3,seed)
    return dict(lab=lab,series=series,checks=errors,topology=dict(old=stale,new=renewed),
                inputs=[q.info()for q in host],events=tr)
if __name__=='__main__':serial(main)
