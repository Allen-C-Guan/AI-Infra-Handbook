"""Part I capstone. All inputs synthetic. Only live named tensors inside one CPU call are counted."""
import sys,json,torch
from pathlib import Path
from torch.profiler import profile,ProfilerActivity,record_function

def problem(t):
    i=torch.arange(512);d=i.repeat_interleave(8)
    f=(d+torch.arange(1,9).repeat(512))%512
    ij=torch.stack((f,d))
    if t%2:ij=ij.roll(1,1)
    x=((13*i[:,None]+torch.arange(16)*5+3*t)%29).float()/8
    return x,ij

def amount(*vals):
    assert len({v.untyped_storage().data_ptr()for v in vals})==len(vals)
    return sum(v.untyped_storage().nbytes()for v in vals)

def main_route(x,ij):
    src,dst=ij
    y=x.clone()
    left=x.index_select(0,src);right=x.index_select(0,dst)
    m=left-right
    y.index_add_(0,dst,m,alpha=1/8)
    return y,amount(x,ij,y,left,right,m)

def projected(x,ij,full):
    # Test the two implementations independently. The weight is fixed only to compare identical outputs.
    w=torch.cat((torch.eye(16),-torch.eye(16)),1)
    src,dst=ij
    left=x.index_select(0,src)
    if full:
        right=x.index_select(0,dst)
        both=torch.cat((left,right),dim=1)
        top=amount(x,ij,w,left,right,both)
        del left,right
        m=both@w.t();top=max(top,amount(x,ij,w,both,m))
        del both
    else:
        m=left@w[:,:16].t()
        del left
        right=x.index_select(0,dst)
        other=right@w[:,16:].t()
        top=amount(x,ij,w,m,right,other)
        m.add_(other)
        del right,other
    y=x.clone()
    y.index_add_(0,dst,m,alpha=.125)
    return y,max(top,amount(x,ij,w,y,m))

def grouped(x,ij,order):
    src,dst=ij
    return x+torch.segment_reduce((x[src]-x[dst])[order],'sum',lengths=torch.bincount(dst,minlength=512))/8

def solve():
    torch.set_num_threads(1)
    init=problem(0)[1][1].argsort(stable=True)
    rows=[];clock=[]
    for t in range(1,9):
        x,ij=problem(t)
        # A separate double-precision oracle, based only on position in the ring.
        ref=sum(x.double().roll(-j,0)for j in range(1,9))/8
        y,raw=main_route(x,ij)
        wide,cat=projected(x,ij,True)
        small,split=projected(x,ij,False)
        live=grouped(x,ij,ij[1].argsort(stable=True))
        stale=grouped(x,ij,init)
        for r in (y,wide,small,live):assert torch.equal(r.double(),ref)
        assert (raw,cat,split)==(917504,1148928,886784)
        err=float((stale-ref).abs().max())
        assert (err>0)==bool(t%2)
        rows.append(dict(frame=t,first0=int(ij[1,0]),row185=float(y[185,0]),stale185=float(stale[185,0]),maximum=err))
    x,ij=problem(1)
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True)as p:
        with record_function('delivery'):
            with record_function('prepare'):x,ij=problem(1)
            with record_function('step'):y,raw=main_route(x,ij)
            with record_function('emit'):z=y.clone()
    for e in p.events():
        if e.name in ('delivery','prepare','step','emit','aten::index_add_','aten::scatter_add_','aten::select'):
            clock.append(dict(name=e.name,parent=e.cpu_parent.name if e.cpu_parent else None,begin=e.time_range.start,end=e.time_range.end))
    assert [r['name'] for r in clock if r['parent']=='aten::index_add_']==['aten::select']*2
    return dict(torch=torch.__version__,clock_us=clock,rows=rows,bytes=dict(direct=raw,cat=cat,split=split),
                budget=1048576,unit='named tensors in one path per frame',expected_fail=[r['frame'] for r in rows if r['maximum']>0])
if __name__=='__main__':
    with torch.inference_mode():result=solve()
    with Path(sys.argv[1]).open('x') as h:json.dump(result,h,indent=2)
    print(result['bytes'],result['expected_fail'])
