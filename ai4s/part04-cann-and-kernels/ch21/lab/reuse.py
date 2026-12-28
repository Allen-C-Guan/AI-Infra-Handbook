"""Keep the approved indices unchanged or replace them through normal tensor operations."""
from routes import *
def main(path,seed):
    root=Path(path).resolve();root.mkdir()
    dev,wait,meta=setup(True)
    _,meta['files']=backend('adapter')
    from ops_gnn import torch_sparse_spmm as ad
    a,b,c=[mesh(4096,37,i,1 if i==2 else 0)for i in range(3)]
    z=plan(a.s,a.d,len(a.x));u=plan(c.s,c.d,len(c.x))
    audit(z,a);audit(z,b);audit(u,c)
    assert t.equal(z.ptr,u.ptr) and not t.equal(z.col,u.col)
    org=z.on(dev);copy=Table(*(v.clone()for v in org))
    other=u.on(dev)
    raw=[q.on(dev)for q in (a,b,c)]
    truth=[gold(q) for q in (a,b,c)]
    def step(ii,tab):
        return run(lambda x,w:product(x,w,tab,'adapter'),raw[ii])
    def snapshot():return list(ad.validation_cache_info())
    ad.clear_validation_cache()
    history=[]
    def visit(tag,i,table,action=None):
        if action:action()
        before=snapshot()
        result=step(i,table);wait()
        check(result,truth[i])
        history.append(dict(tag=tag,before=before,after=snapshot(),ptr=info(table.ptr),col=info(table.col),
            version=table.col._version,answer=[info(v)for v in result]))
    visit('initial',0,org)
    visit('new_values',1,org)
    visit('clone',1,copy)
    # Change the values of the column vector at a stable allocation.
    addr=copy.col.data_ptr()
    def replace():
        copy.col.copy_(other.col);copy.edge.copy_(other.edge)
    visit('version',2,copy,replace)
    assert addr==copy.col.data_ptr()
    visit('repeat',2,copy)
    print('HISTORY',[(z['tag'],z['before'],z['after'],z['version'])for z in history],flush=True)
    def hot():return step(1,org)
    def cloned():return step(1,Table(org.ptr.clone(),org.col.clone(),org.row,org.edge))
    def cold():
        ad.clear_validation_cache()
        return step(1,org)
    jobs={'hit':hot,'clone':cloned,'clear':cold}
    def prepare(k):
        if k=='hit':hot()
    clocks=timing(jobs,wait,seed,31,prepare=prepare)
    # Explicitly prime each hit before recording it. Capture hit and forced miss separately.
    hot();wait()
    hit=profile({'hit':hot},root/'hit',n=5,seed=seed)
    coldprof=profile({'clear':cold},root/'clear',n=5,seed=seed)
    record=dict(about=meta,seed=seed,stages=history,clocks=clocks,hit=hit,clear=coldprof)
    print('CACHE',clocks['median'],flush=True)
    save(root/'reuse.json',record)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
