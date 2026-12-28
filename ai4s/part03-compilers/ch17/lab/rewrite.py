"""An opt-in transform for a pure tensor region of a Dynamo FX graph.
The caller supplies finite, scaled features, valid [2,E] endpoints, plain
strided FP32 parameters and no autocast or unrepresented side effects.
Changes the association of FP32 operations. Not a bitwise equivalence rule.
"""
import torch as t
from operator import add,getitem
from torch.nn.functional import linear
from torch.fx import Node
class Reject(Exception):pass
def need(v,reason):
    if not v:raise Reject(reason)
def tensor(n):
    need(isinstance(n,Node),'not a node')
    v=n.meta.get('example_value')
    need(isinstance(v,t.Tensor)and v.layout==t.strided,'missing metadata or layout')
    return v
def same(a,b):
    if type(a)is int and type(b)is int:return a==b
    return isinstance(a,t.SymInt)and isinstance(b,t.SymInt)and a.node.expr==b.node.expr
def key(n):
    if n.op=='call_function':
        return getattr(n.target,'__name__',str(n.target))
    return str(n.target)
def snapshot(gm):
    return dict(code=gm.code,nodes=[dict(name=n.name,op=n.op,key=key(n),parents=[a.name for a in n.all_input_nodes],
          shape=[str(d)for d in n.meta['example_value'].shape]if isinstance(n.meta.get('example_value'),t.Tensor)else None)
        for n in gm.graph.nodes])
def one(n,target):
    return isinstance(n,Node)and n.op=='call_function'and n.target is target
def plan(c,threshold=0):
    need(one(c,t.cat)and len(c.args)in(1,2),'cat signature')
    seq=c.args[0]
    need(isinstance(seq,(list,tuple))and len(seq)==3,'not three fields')
    d=c.kwargs.get('dim',c.args[1]if len(c.args)==2 else 0)
    need(type(d)is int and d in (1,-1)and set(c.kwargs)<={'dim'},'wrong axis or out')
    need(len(c.users)==1,'other cat readers')
    out,=c.users
    need(one(out,linear)and len(out.args)==3 and not out.kwargs and out.args[0]is c,'not adjacent biased linear')
    _,w,b=out.args
    need(isinstance(w,Node)and w.op=='placeholder' and isinstance(b,Node)and b.op=='placeholder','not lifted weight and bias')
    need(len(w.users)==len(b.users)==1,'shared parameter reader')
    e,a,h=seq
    for n in (a,h):
        need(one(n,getitem)and len(n.args)==2 and not n.kwargs,'not two lookups')
        need(len(n.users)==1,'other lookup readers')
    x,i=a.args;y,j=h.args
    need(x is y,'two node tables')
    for n,k in ((i,0),(j,1)):
        need(one(n,getitem)and len(n.args)==2 and type(n.args[1])is int and n.args[1]==k,'endpoint order')
    ix=i.args[0]
    need(ix is j.args[0],'two endpoint lists')
    need(isinstance(ix,Node)and (ix.op=='placeholder'or (
         ix.op=='call_method'and ix.target=='long'and len(ix.args)==1 and not ix.kwargs
         and ix.args[0].op=='placeholder')),'endpoint provenance')
    # No intervening mutation, random op or consumer may be crossed.
    need(a.next is h and h.next is c and c.next is out,'intervening operation')
    u,v,weight,bias,result=[tensor(n)for n in (e,x,w,b,out)]
    ind=tensor(ix)
    need(all(z.dtype==t.float32 and z.device==u.device for z in (u,v,weight,bias,result,tensor(c))),'dtype or device')
    need(ind.device==u.device and ind.dtype==t.long and ind.ndim==2 and same(ind.shape[0],2),'index layout')
    need(u.ndim==v.ndim==weight.ndim==result.ndim==2 and bias.ndim==1,'rank')
    need(same(ind.shape[1],u.shape[0]),'edge count not proved')
    widths=(u.shape[1],v.shape[1],v.shape[1])
    need(all(type(d)is int and d>0 for d in (*widths,*weight.shape,*bias.shape)),'unknown widths')
    need(weight.shape[1]==sum(widths)and weight.shape[0]==bias.shape[0],'columns')
    if threshold:
        n,m=v.shape[0],u.shape[0]
        need(type(n)is int and type(m)is int,'unknown density')
        need(m>=threshold*n,'below threshold')
    return e,x,i,j,a,h,out,w,b,widths
def rewrite(gm,enabled=True,threshold=0):
    log=[];plans=[]
    for c in list(gm.graph.nodes):
        if not one(c,t.cat):continue
        row=dict(name=c.name);log.append(row)
        if not enabled:
            row['decision']='disabled';continue
        try:match=plan(c,threshold)
        except Reject as err:
            row['decision']=str(err);continue
        row.update(decision='rewrite',columns=list(match[-1]))
        plans.append((c,match))
    if not plans:return log
    g=gm.graph
    for c,(e,x,i,j,a,h,out,w,b,widths)in plans:
        # An earlier replacement may itself supply a later input.
        e,x=c.args[0][0],a.args[0]
        with g.inserting_before(out):
            def call(f,*args):return g.call_function(f,args)
            parts=call(t.split,w,list(widths),1)
            we,ws,wd=[call(getitem,parts,k)for k in range(3)]
            edge=call(linear,e,we,None)
            src=call(getitem,call(linear,x,ws,None),i)
            dst=call(getitem,call(linear,x,wd,b),j)
            z=call(add,call(add,edge,src),dst)
        out.replace_all_uses_with(z)
        for old in (out,c,a,h):g.erase_node(old)
    g.lint();gm.recompile()
    return log
def backend(records,enabled=True,target=None,threshold=0,detail=True):
    def receive(gm,examples):
        before=gm.code
        r={'before':snapshot(gm)} if detail else {}
        r['attempts']=rewrite(gm,enabled,threshold)
        r['unchanged']=before==gm.code
        r['rewritten']=sum(t['decision']=='rewrite'for t in r['attempts'])
        if detail:r['after']=snapshot(gm)
        records.append(r)
        return gm if target is None else target(gm,examples)
    return receive
