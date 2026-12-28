"""Shared signed exchange and a receiver-only operation with a serial oracle."""
import json,hashlib,sys
from pathlib import Path
from dataclasses import dataclass
import torch as t
raw=Path(__file__).with_name('data.json').read_bytes()
digest=hashlib.sha256(raw).hexdigest()
records=json.loads(raw)

def validate(q):
    n,m=len(q['x']),len(q['g']);e=len(q['edge'])
    if not n or not m or len(q['source'])!=n or len(q['target'])!=m:raise ValueError('node domains')
    if any(len(set(q[k]))!=len(q[k])for k in ('source','target','edge')):raise ValueError('duplicate ID')
    if any(len(q[k])!=e for k in ('src','dst','w')):raise ValueError('edge cardinality')
    if any(not 0<=j<n for j in q['src'])or any(not 0<=j<m for j in q['dst']):raise ValueError('index')
    if any(len(v)!=len(q['x'][0]) for v in q['g']+q['x']):raise ValueError('width')

def join(names):
    out={k:[]for k in records['A']}
    for name in names:
        d=records[name];validate(d)
        for label,attr in [('src','x'),('dst','g')]:
            out[label].extend(j+len(out[attr])for j in d[label])
        for k in ('x','g','source','target','w','edge'):out[k].extend(d[k])
    validate(out)
    return out
def inputs(q,dtype=t.float64):
    validate(q)
    x,g,w=[t.tensor(q[k],dtype=dtype)for k in ('x','g','w')]
    i,j=[t.tensor(q[k],dtype=t.long)for k in ('src','dst')]
    return x,i,j,w,g
def reference(q):
    validate(q)
    rows=lambda k:[[0]*len(q['x'][0])for _ in q[k]]
    out,dx,dw=rows('g'),rows('x'),[0]*len(q['w'])
    for e,(u,v,a)in enumerate(zip(q['src'],q['dst'],q['w'])):
        for c,(h,b)in enumerate(zip(q['x'][u],q['g'][v])):
            out[v][c]+=a*h;dx[u][c]+=a*b;dw[e]+=h*b
    loss=sum(sum(a*b for a,b in zip(row,up)) for row,up in zip(out,q['g']))
    return dict(y=out,dx=dx,dw=dw,loss=loss)
def check(q,y,dx,dw):
    g=t.tensor(q['g'],dtype=y.dtype,device=y.device)
    data=dict(y=y.tolist(),dx=dx.tolist(),dw=dw.reshape(-1).tolist(),loss=(g*y).sum().item())
    assert data==reference(q),(data,reference(q))
    return data
def direct(x,i,j,w,m):
    msg=x.index_select(0,i)*w[:,None]
    return x.new_zeros(m,x.size(1)).index_add(0,j,msg)

@dataclass
class Rows:
    perm:t.Tensor
    inverse:t.Tensor
    ptr:t.Tensor
    col:t.Tensor
    group:t.Tensor
    rows:t.Tensor
    n:int
    def values(self,w):
        return w.new_zeros(len(self.col)).index_add(0,self.group,w[self.perm])
    def csr(self,w):
        return t.sparse_csr_tensor(self.ptr,self.col,self.values(w),size=(len(self.ptr)-1,self.n))
    def coo(self,w):
        return t.sparse_coo_tensor(t.stack([self.rows,self.col]),self.values(w),
                                   (len(self.ptr)-1,self.n),is_coalesced=True)
    def lift(self,vals):return vals[self.group][self.inverse]
def prepare(i,j,n,m):
    # Sort by (target, source), group equal pairs, and retain BOTH inverse maps.
    if n*m>2**63-1:raise OverflowError
    order=(j*n+i).argsort(stable=True)
    pairs,group=t.unique_consecutive((j*n+i)[order],return_inverse=True)
    rows=pairs//n
    count=t.bincount(rows,minlength=m)
    ptr=t.cat([count.new_zeros(1),count.cumsum(0)])
    return Rows(order,order.argsort(),ptr,pairs%n,group,rows,n)

def exchange():
    x,i,j,w,g=inputs(records['A']);h=x[:,0]
    msg=w*(h[i]-h[j])
    recv=t.zeros_like(h).index_add(0,j,msg)
    send=t.zeros_like(h).index_add(0,i,-msg)
    pairs=t.cat([i,j]);targets=t.cat([j,i]);a=w.repeat(2)
    both=t.zeros_like(h).index_add(0,targets,a*(h[pairs]-h[targets]))
    assert t.equal(both,recv+send) and both.sum()==0
    sub=t.zeros_like(h).index_add(0,j,w*h[i])-h*t.zeros_like(h).index_add(0,j,w)
    assert t.equal(sub,recv)
    return {k:v.tolist()for k,v in dict(msg=msg,receive=recv,send=send,both=both).items()}

def main(out):
    t.set_num_threads(1)
    info=dict(hash=digest,exchange=exchange(),cases={})
    for name in ('A','B','AB','BA'):
        q=join(name)
        x,i,j,w,g=inputs(q);n,m=len(x),len(g)
        engine=prepare(i,j,n,m)
        d={k:v.tolist()for k,v in vars(engine).items() if t.is_tensor(v)}
        d['values']=engine.values(w).tolist()
        d['input']=q
        for tag in ('direct','coo','csr'):
            x0=x.clone().requires_grad_();w0=w.clone().requires_grad_()
            if tag=='direct':y=direct(x0,i,j,w0,m)
            else:y=t.sparse.mm(getattr(engine,tag)(w0),x0)
            dx,dw=t.autograd.grad(y,(x0,w0),g)
            d[tag]=check(q,y,dx,dw)
        per=(x[engine.col]*g[engine.rows]).sum(1)
        assert engine.lift(per).tolist()==reference(q)['dw']
        if name=='B':
            d['bad_restore']=per[engine.group].tolist()
            assert d['bad_restore']!=d['direct']['dw']
            d['bad_order']=direct(x,i[engine.perm],j[engine.perm],w,m).tolist()
            assert d['bad_order']!=d['direct']['y']
        info['cases'][name]=d
    q=join('B');empty={**q,**{k:[]for k in ('src','dst','w','edge')}}
    x,i,j,w,g=inputs(empty);e=prepare(i,j,len(x),len(g))
    v=direct(x,i,j,w,len(g))
    assert t.equal(v,t.sparse.mm(e.csr(w),x))and not v.any()
    info['empty']=dict(y=v.tolist(),ptr=e.ptr.tolist())
    x,i,j,w,g=inputs(join('A'))
    y=direct(x,i,j,w,len(g));reverse=direct(x,j,i,w,len(g))
    assert not t.equal(y,reverse)
    info['transposed']=reverse.tolist()
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(info['exchange'],info['cases']['A']['direct'],info['cases']['B']['direct'])
if __name__=='__main__':main(Path(sys.argv[1]))
