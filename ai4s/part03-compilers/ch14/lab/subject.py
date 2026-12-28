"""An ordered mesh. The production boundary validates both representations on the host."""
import torch as t
from pathlib import Path
import sys,os,re,json,hashlib
def dump(path,z):
    with Path(path).open('x')as f:json.dump(z,f,allow_nan=False,indent=1)
def load(path):return json.loads(Path(path).read_text())
def canon(s):
    s=re.sub(r'0x[\da-fA-F]{6,}','0xADDR',str(s))
    return re.sub(r'(?:/[\w.\-]+)+/([A-Za-z_][\w.]+\.py)',r'\1',s)
def error(e):
    text=canon(e).split('Set TORCHDYNAMO_VERBOSE')[0].strip()
    return dict(kind=type(e).__name__,reason=text.splitlines()[0][:500] if text else '',detail=text[:1800])
def meta(x):
    if not isinstance(x,t.Tensor):return canon(x)
    return dict(shape=[int(k)for k in x.shape],dtype=str(x.dtype),device=str(x.device),
        stride=list(x.stride()),offset=x.storage_offset(),grad=x.requires_grad,bytes=x.numel()*x.element_size())
def graph(g):
    nodes=[]
    for n in g.graph.nodes:
        v=n.meta.get('val',n.meta.get('example_value'))
        nodes.append(dict(name=n.name,op=n.op,target=canon(n.target),
             args=canon(n.args),kwargs=canon(n.kwargs),inputs=[a.name for a in n.all_input_nodes],
             uses=[a.name for a in n.users],source=canon(n.meta.get('stack_trace','')).strip()[-450:],
             values=[meta(x)for x in t.utils._pytree.tree_leaves(v)]if v is not None else []))
    return dict(code=canon(g.code),nodes=nodes,ops=[z['target']for z in nodes if z['op'].startswith('call')])
def fixture(key='tail',kind=t.long):
    x=t.tensor([[2.,-1.],[3.,4.],[-1.,2.]])
    index=[0,2,2]
    n={'tail':[1,0,2,0],'short':[1,0,1,0],'wrong':[1,0,1,1],
       'last':[1,0,1,1],'empty':[0]*4,'swap':[1,0,2,0]}[key]
    if key=='last':index[-1]=3
    if key=='empty':index=[];x=x[:0].clone()
    if key=='swap':index=[2,2,0]
    return x,t.tensor(index,dtype=kind),t.tensor(n,dtype=kind)
def build(nodes,edges,width,kind=t.long):
    assert nodes>1 and edges>=0 and width>=1
    x=(t.arange(edges*width).reshape(edges,width)%9-4).float()/4
    r=t.arange(nodes)
    n=(edges//nodes+(r<edges%nodes).long()).to(kind)
    return x,t.repeat_interleave(n,output_size=edges),n
def check(x,i,n,rows):
    if any(v.device.type!='cpu' or v.layout!=t.strided for v in (x,i,n)):raise ValueError('host')
    if n.dtype!=i.dtype or i.dtype not in (t.int32,t.int64)or x.dtype!=t.float32:raise ValueError('dtype')
    if rows<1 or n.ndim!=1 or n.numel()!=rows or i.ndim!=1 or x.ndim!=2 or x.shape[1]<1 or len(i)!=len(x):raise ValueError('shape')
    counts=n.tolist()
    if any(c<0 for c in counts):raise ValueError('negative')
    if sum(counts)!=len(x):raise ValueError('length')
    if n.dtype==t.int32 and max(rows,len(i))>=2**31:raise ValueError('capacity')
    if i.tolist()!=[j for j,c in enumerate(counts)for k in range(c)]:raise ValueError('membership')
def reference(x,i,n):
    # Independent of n's contents, including on deliberately inconsistent metadata.
    rows=[[0.]*x.shape[1]for _ in range(len(n))]
    for msg,j in zip(x.tolist(),i.tolist()):
        if not 0<=j<len(n):raise ValueError('invalid destination')
        for k,v in enumerate(msg):rows[j][k]+=v
    return dict(y=rows,loss=sum(v*v for row in rows for v in row),dx=[[2*v for v in rows[j]]for j in i.tolist()])
class Rows(t.autograd.Function):
    """Only on a checked ordered input. CPU fault tests intentionally bypass the boundary."""
    @staticmethod
    def forward(ctx,x,i,n):
        ctx.save_for_backward(n)
        ctx.e=x.size(0)
        return x.new_zeros((n.size(0),x.size(1))).index_add(0,i,x)
    @staticmethod
    def backward(ctx,dy):
        n,=ctx.saved_tensors
        idx=t.repeat_interleave(n,output_size=ctx.e)
        return dy.index_select(0,idx),None,None
def dual(x,i,n):return Rows.apply(x,i,n).square().sum()
def direct(x,i,n):return x.new_zeros((len(n),x.size(1))).index_add(0,i,x).square().sum()
def segmented(x,i,n):return t.segment_reduce(x,'sum',lengths=n).square().sum()
def inplace(x,i,n):
    y=x.new_zeros((len(n),x.size(1)))
    y.index_add_(0,i,x)
    return y.square().sum()
def report(x,i,n,out):
    y=x.new_zeros((len(n),x.size(1))).index_add(0,i,x)
    out.copy_(y)
    return y.square().sum()
def simple(x,i,n):
    # Same explicit two dependencies as dual, but return the row table to the caller.
    y=Rows.apply(x,i,n)
    return y.square().sum(),y
FN={f.__name__:f for f in (dual,direct,segmented,inplace,report,simple)}

def bonus(x,i,n,w):
    return dual(x,i,n)+(n*w).sum()
FN['bonus']=bonus
