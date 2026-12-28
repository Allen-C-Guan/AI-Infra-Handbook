"""A closed, opt-in rewrite. A trusted host has validated the two index domains.
No mutation, tensor subclasses, autocast or hooks in the matched region.
"""
import operator
from query import *
class Reject(Exception):pass
def need(cond,why):
    if not cond:raise Reject(why)
def same(a,b):
    if type(a)is int and type(b)is int:return a==b
    return isinstance(a,t.SymInt)and isinstance(b,t.SymInt)and a.node.expr==b.node.expr
def match(gm):
    graph=list(gm.graph.nodes)
    ops=[v for v in graph if v.op not in ('placeholder','output')]
    need(len(ops)==9,'not the nine-operation program')
    left,pa,u,right,pb,v,mul,reduce,out=ops
    need(graph[-1].op=='output'and graph[-1].args==((out,),),'extra output')
    def branch(read,proj,act):
        need(read.op=='call_function'and read.target is t.index_select and not read.kwargs and
             len(read.args)==3 and read.args[1]==0,'lookup')
        data,_,index=read.args
        need(proj.op=='call_function'and proj.target is operator.matmul and len(proj.args)==2 and proj.args[0]is read and not proj.kwargs,'projection')
        need(act.op=='call_function'and act.target is t.tanh and act.args==(proj,) and not act.kwargs,'not row-local tanh')
        return data,proj.args[1],index
    x,a,i=branch(left,pa,u);y,b,j=branch(right,pb,v)
    need(mul.op=='call_function' and mul.target is operator.mul and mul.args==(u,v) and not mul.kwargs,'pairing')
    need(reduce.op=='call_method'and reduce.target=='sum' and reduce.args==(mul,1) and not reduce.kwargs,'wrong sum')
    need(out.op=='call_function'and out.target is operator.add and len(out.args)==2 and out.args[0]is reduce and not out.kwargs,'bias')
    c=out.args[1]
    args=x,y,a,b,c,i,j
    need(len(set(args))==7 and all(isinstance(k,t.fx.Node)and k.op=='placeholder'for k in args),'parameter identity')
    need(all(len(k.users)==1 for k in (*args,*ops)),'shared reader')
    values=[k.meta.get('example_value') for k in args]
    need(all(isinstance(z,t.Tensor) and z.layout==t.strided for z in values),'unknown layout')
    X,Y,A,B,C,I,J=values
    need(all(v.device==X.device for v in values)and all(v.dtype==t.float32 for v in values[:5]) and
        all(v.dtype==t.long for v in values[-2:]),'type or device')
    need(all(v.ndim==2 for v in values[:4])and C.ndim==0 and I.ndim==J.ndim==1 and same(I.shape[0],J.shape[0]),'pair count or rank')
    need(all(type(d)is int and d>0 for z in values[:4]for d in z.shape),'unknown table size')
    need(X.shape[1]==A.shape[0] and Y.shape[1]==B.shape[0] and A.shape[1]==B.shape[1],'incompatible features')
    need(X.shape[0]*Y.shape[0]<2**63,'int64 domain')
    return args,ops,X.shape[0],Y.shape[0]
def rewrite(gm,policy,validated=False,limit=1<<24):
    if policy=='pairs':return 'original'
    if policy not in ('rows','grid'):raise ValueError(policy)
    if not validated:return 'no bounds proof'
    try:(x,y,a,b,c,i,j),ops,n,q=match(gm)
    except Reject as err:return str(err)
    if policy=='grid'and 4*n*q>limit:return 'grid payload exceeds allowance'
    g=gm.graph
    with g.inserting_before(ops[-1]):
        def call(f,*args):return g.call_function(f,args)
        U=call(t.tanh,call(operator.matmul,x,a))
        V=call(t.tanh,call(operator.matmul,y,b))
        if policy=='rows':
            both=call(operator.mul,call(t.index_select,U,0,i),call(t.index_select,V,0,j))
            y0=g.call_method('sum',(both,1))
        else:
            table=call(operator.matmul,U,call(t.transpose,V,0,1))
            pos=call(operator.add,call(operator.mul,i,q),j)
            y0=call(t.index_select,call(t.flatten,table),0,pos)
        fresh=call(operator.add,y0,c)
    ops[-1].replace_all_uses_with(fresh)
    for k in reversed(ops):g.erase_node(k)
    g.lint();gm.recompile()
    return policy
def backend(records,policy,target=None,detail=False,**kw):
    def receive(gm,values):
        code=gm.code
        row={'before':signature(gm)} if detail else {}
        row.update(decision=rewrite(gm,policy,**kw),unchanged=code==gm.code)
        if detail:row['after']=signature(gm)
        records.append(row)
        return gm if target is None else target(gm,values)
    return receive
def make(records,policy,target=None,detail=False,fn=pairs,**kw):
    return t.compile(fn,backend=backend(records,policy,target,detail,**kw),fullgraph=True,dynamic=False)
