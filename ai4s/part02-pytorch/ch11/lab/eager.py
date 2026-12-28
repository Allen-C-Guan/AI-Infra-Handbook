"""Which state survives? Keep only immutable values in the diagnostic log."""
import sys,weakref,torch as t
from oracle import start,suite,write

def step(x,a):return x+a*(t.roll(x,1,-1)-x)
def loop(x,a,n):
    for _ in range(n):x=step(x,a)
    return x
def frames(x,weights):
    out=[]
    for a in weights:
        x=step(x,a)
        out.append(x)
    return t.stack(out)
def inputs(q,initial=False):
    return t.tensor(q['x'],dtype=t.double,requires_grad=initial),t.tensor(q['steps'],dtype=t.double,requires_grad=True)
def observe(n,history,initial):
    x=t.tensor(start(),dtype=t.double,requires_grad=initial)
    a=x.new_tensor(.25,requires_grad=True)
    records=[];reads=[];vectors=[];returned=[];refs=[];live=[];tick=None
    def pack(v):
        k=len(records)
        records.append(dict(k=k,at=tick,shape=list(v.shape),data=v.tolist(),bytes=v.nbytes,
                            shares_parameter=(v.data_ptr()==a.data_ptr())))
        return k,v.detach()
    def unpack(pair):
        k,v=pair;reads.append(k)
        return v
    def incoming(i):
        def log(g):vectors.append([i,g.tolist()])
        return log
    def status():
        live.append([i for i,r in enumerate(refs,1)if r()is not None])
    if initial:x.register_hook(incoming(0))
    with t.autograd.graph.saved_tensors_hooks(pack,unpack):
        for tick in range(1,n+1):
            x=step(x,a)
            refs.append(weakref.ref(x))
            x.register_hook(incoming(tick))
            if history:returned.append(x)
            status()
        result=t.stack(returned) if history else x
        if history:returned.clear()
        status()
        loss=result[-1,2] if history else result[2]
        loss.backward()
    status()
    return dict(shape=list(result.shape),value=result.detach().tolist(),da=a.grad.item(),
                saved=records,reads=reads,adjoints=vectors,wrappers=live)
def effects():
    x=t.tensor(start());values=[];version=x._version
    def bad(v):
        values.append(len(values)+1)
        return v.add_(.25*(v.roll(1)-v))
    a=bad(x);first=a.tolist()
    b=bad(x)
    class M(t.nn.Module):
        def forward(self,state):
            return state.add_(.25*(state.roll(1)-state))
    obj=t.export.export(M(),(t.tensor(start()),),strict=True)
    fun=obj.run_decompositions({})
    y=t.tensor(start());z=fun.module()(y)
    return dict(calls=values,version=x._version-version,first=first,both=[a.tolist(),b.tolist()],
           initial=obj.graph_module.code,functional=fun.graph_module.code,
           kinds=[k.kind.name for k in fun.graph_signature.output_specs],written=y.tolist(),delivered=z.tolist())
def main(dest):
    t.set_num_threads(1)
    data={f'{n}_{int(h)}_{int(learn)}':observe(n,h,learn) for n in (2,4)for h in (False,True)for learn in (False,True)}
    data['effect']=effects()
    for k,q in suite().items():
        x,w=inputs(q);y=frames(x,w)
        assert y.tolist()==q['frames'] and t.autograd.grad(y[-1,q['sensor']],w)[0].tolist()==q['partial']
    write(dest,data)
if __name__=='__main__':main(sys.argv[1])
