"""Separate the Python path search from the binary contractions, including a cold LRU."""
from chain import *
from execution import forced_left,forced_right
from collections import OrderedDict

def compile_path(q):
    p,report=oe.contract_path(expr,*q,optimize='optimal')
    return dict(path=[int(j)for pair in p for j in pair],flops=int(report.opt_cost),
                largest=int(report.largest_intermediate),steps=[row[2]for row in report.contraction_list])
def key(q):
    return (expr,tuple((tuple(v.shape),tuple(v.stride()),str(v.dtype),str(v.device))for v in q))
class Planner:
    def __init__(self,size):
        assert size>=0
        self.size=size;self.entries=OrderedDict();self.misses=0
    def __call__(self,q):
        k=key(q)
        if k not in self.entries:
            desc=compile_path(q);self.misses+=1
            if self.size:
                if len(self.entries)>=self.size:self.entries.popitem(False)
                self.entries[k]=desc
        else:
            desc=self.entries[k];self.entries.move_to_end(k)
        return execute(q,desc)
def execute(q,desc):
    return t.ops.aten.einsum(expr,list(q),path=desc['path'])

def single(dims,dev,wait,seed):
    host=make(dims);ref=reference(host);q=move(host,dev)
    p,first_plan=timed(lambda:compile_path(q),wait)
    e,first_expr=timed(lambda:oe.contract_expression(expr,*[tuple(v.shape)for v in q],optimize='optimal'),wait)
    fn={'auto':lambda:all_at_once(*q),'cached':lambda:execute(q,p),'expression':lambda:e(*q,backend='torch'),
        'forceL':lambda:forced_left(*q),'forceR':lambda:forced_right(*q),
        'flatL':lambda:flat_left(*q),'flatR':lambda:flat_right(*q)}
    first={};err={}
    for k,job in fn.items():
        v,first[k]=timed(job,wait);err[k]=diff(v,ref[0])
    trainable={'cached':lambda x,a,w:execute((x,a,w),p),'expression':lambda x,a,w:e(x,a,w,backend='torch')}
    grad={k:errors(train(f,q),ref)for k,f in trainable.items()}
    trials=timing(fn,wait,seed,31)
    planning=timing({'path':lambda:compile_path(q),
        'prepare_expression':lambda:oe.contract_expression(expr,*[tuple(v.shape)for v in q],optimize='optimal')},
        lambda:None,seed+1,31)
    return dict(dims=dims,inputs=params(host),desc=p,plan_us=first_plan,expression_us=first_expr,
                first=first,errors=err,gradient=grad,compute=trials,planning=planning)
def main(root,dev,wait,seed):
    singles={k:single(d,dev,wait,seed+i)for i,(k,d)in enumerate([('small',small),('principal',principal),('thin',thin)])}
    jobs={};counts={};checks={}
    def visit(seq,limit):
        c=Planner(limit);out=[]
        for args in seq:out.append(c(args))
        return out,c.misses
    vals={k:make((2,v,16,64,16),frame=j)for j,(k,v)in enumerate(zip('ABC',(2,5,8)))}
    data={k:move(v,dev)for k,v in vals.items()};ref={k:reference(v)[0] for k,v in vals.items()}
    for label,order in [('cycle','ABC'*4),('group','AAAA'+'BBBB'+'CCCC'),('recent','ABACAB'*2)]:
        seq=[data[k]for k in order]
        for limit in (0,2,3):
            name=label+str(limit)
            job=jobs[name]=lambda seq=seq,c=limit:visit(seq,c)
            result,counts[name]=job()
            checks[name]=max(diff(v,ref[k])[0] for v,k in zip(result,order,strict=True))
    return dict(singles=singles,counts=counts,errors=checks,series=timing(jobs,wait,seed+20,17),
                planner=dict(enabled=planner.enabled,strategy=planner.strategy,version=oe.__version__))
if __name__=='__main__':serial(main)
