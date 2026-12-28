"""Directed messages [B,E,F] -> receiver outputs [B,N,F]. Keep dispatch distinct from execution."""
from dataclasses import dataclass
from plate import *
@dataclass(frozen=True)
class Rows:
    n:int
    dst:tuple
    revision:int
    def __post_init__(self):
        if type(self.n)!=int or self.n<=0 or type(self.revision)!=int:raise ValueError('header')
        if not isinstance(self.dst,tuple)or any(type(i)!=int or not 0<=i<self.n for i in self.dst):raise ValueError('endpoints')
    def plan(self):
        groups=[[]for _ in range(self.n)]
        for e,i in enumerate(self.dst):groups[i].append(e)
        sizes=[len(v)for v in groups]
        ids=[i for g in groups for i in g]
        slots=None if max(sizes)>4 else [row+[len(ids)]*(4-len(row))for row in groups]
        import itertools
        ptr=tuple(itertools.accumulate(sizes,initial=0))
        return ptr,tuple(ids),slots

class Router:
    def __init__(self,rows,dev,repeat=1,accelerator=None):
        self.rows=rows
        self.ptr,order,table=rows.plan()
        self.plan_id=digest([rows.revision,rows.n,rows.dst])
        self.target=t.tensor(rows.dst,dtype=t.long,device=dev)
        self.order=t.tensor(order,dtype=t.long,device=dev)
        self.sizes=t.tensor(self.ptr,dtype=t.long).diff().to(dev)
        self.slots=None if table is None else t.tensor(table,dtype=t.long,device=dev)
        self.sorted=all(i==e for i,e in enumerate(order))
        self.repeat=repeat;self.accelerator=accelerator
    def choose(self,x,rows,wanted='auto'):
        if self.rows!=rows:raise ValueError('stale topology')
        if x.ndim!=3 or x.layout!=t.strided or x.device!=self.target.device:raise ValueError('layout or device')
        b,e,f=x.shape
        if e!=len(rows.dst)or b<1 or f<1:raise ValueError('shape')
        if x.dtype not in (t.float32,t.float64):raise TypeError('precision')
        if wanted not in ('auto','index','segment','slots','recv26'):raise ValueError('route')
        if x.device.type=='npu'and x.dtype!=t.float32:raise TypeError('device dtype')
        if e==0:return 'index','empty'
        if wanted=='index':return 'index','requested'
        if self.repeat<2 and wanted=='auto':return 'index','short lifetime'
        if wanted in ('auto','slots')and self.slots is not None:return 'slots','bounded degree'
        if wanted=='slots':return 'index','degree'
        if wanted in ('auto','segment')and x.device.type=='cpu':return 'segment','sorted gather'
        if (wanted in ('auto','recv26')and self.accelerator and self.sorted and
            (e,f,rows.n)==(140,37,8)and b<=4096 and x.is_contiguous()and
            x.storage_offset()%8==0 and not x.is_neg() and x.dtype==t.float32 and
            not t.are_deterministic_algorithms_enabled()):
            return 'recv26','qualified'
        return 'index','uncovered'
    def run(self,x,rows,wanted='auto'):
        method,why=self.choose(x,rows,wanted)
        b,e,f=x.shape
        if method=='index':y=x.new_zeros((b,rows.n,f)).index_add(1,self.target,x)
        elif method=='slots':
            pad=t.cat((x,x.new_zeros((b,1,f))),1)
            y=pad.index_select(1,self.slots.flatten()).view(b,rows.n,4,f).sum(2)
        elif method=='segment':
            y=t.segment_reduce(x.index_select(1,self.order),'sum',axis=1,lengths=self.sizes.expand(b,-1).contiguous())
        else:
            # The bridge performs final format/alignment checks. Never catch errors after launch.
            y=self.accelerator(x.reshape(-1,f),self.ptr).view(b,rows.n,f)
        return y,method,why
def verify_router(dev):
    ids=Rows(4,(1,2,2,0),0)
    x=t.tensor([[[1.,2.],[3.,-1.],[-1.,3.],[4.,1.]]],device=dev).requires_grad_()
    dy=t.tensor([[[1.,0.],[0.,2.],[3.,4.],[9.,9.]]],device=dev)
    routes={}
    r=Router(ids,dev,8)
    for name in ('index','slots','segment','auto'):
        y,path,why=r.run(x,ids,name)
        dx=t.autograd.grad(y,x,dy)[0]
        assert y.tolist()==[[[4,1],[1,2],[2,2],[0,0]]]
        assert dx.tolist()==[[[0,2],[3,4],[3,4],[1,0]]]
        routes[name]=[path,why,y.tolist(),dx.tolist()]
    def refused(call):
        try:call()
        except (ValueError,TypeError,RuntimeError)as e:return str(e)
        raise AssertionError('bad inputs accepted')
    swapped=Rows(4,(1,0,2,2),1)
    tests=[refused(lambda:Rows(4,(1,4),0)),refused(lambda:r.run(x,swapped)),
           refused(lambda:r.run(x[:,:3],ids)),refused(lambda:r.run(x.to(t.int32),ids))]
    new=Router(swapped,dev,8)
    right,_,_=new.run(x,swapped)
    # Deliberate caller mistake. Simulate claiming the old topology while intending the new one.
    stale,_,_=r.run(x,ids)
    zeros=Rows(4,(),1);e=t.empty((1,0,2),device=dev,requires_grad=True)
    z,method,_=Router(zeros,dev).run(e,zeros)
    assert z.count_nonzero()==0 and t.autograd.grad(z.sum(),e)[0].shape==e.shape
    many=Rows(4,(1,)*5,2)
    w=t.ones((1,5,2),device=dev)
    plan=Router(many,dev,4)
    fallback=plan.run(w,many,'slots')
    assert fallback[1]=='index'and fallback[0][0,1,0].item()==5
    return dict(paths=routes,old=r.plan_id,new=new.plan_id,correct=right.tolist(),silent=stale.tolist(),
        invalid=tests,empty=list(z.shape),excess=list(fallback[1:]),short=Router(ids,dev,1).choose(x,ids))
