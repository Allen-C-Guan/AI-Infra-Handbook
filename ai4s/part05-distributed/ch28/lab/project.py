"""Control the projection site while keeping the same target-owned, nonlinear messages."""
from exchange import *
from vary28 import event_paths

def program(op,x,w,mode):
    def work():
        if mode=='early':
            local=x@w
            extended=t.cat((local,op.pull(op.packed(local))))
        else:
            extended=t.cat((x,op.pull(op.packed(x))))
            if mode=='late':extended=extended@w
        difference=extended.index_select(0,op.src)-extended.index_select(0,op.dst)
        value=(difference@w if mode=='edge'else difference).relu_()
        return value.new_zeros((len(op.own),w.shape[1])).index_add_(0,op.dst,value)
    return work

def dense_gold(g,x,w):
    # Accumulate in the global order. Chunking bounds independent CPU checks.
    y=t.zeros((g.n,w.shape[1]),dtype=t.float64)
    z=x.double()@w.double()
    for j in range(0,len(g.dst),4096):
        s=tensor(g.src[j:j+4096],'cpu');d=tensor(g.dst[j:j+4096],'cpu')
        y.index_add_(0,d,(z[s]-z[d]).clamp_min_(0))
    return y.float()
def run(i,n,dev,p,seed,sync):
    size=8192 if dev!='cpu'else 1024
    g=ring(size)
    data={};capture={}
    for j,(c,h)in enumerate([(32,128),(128,32)]):
        label=str(c)+'to'+str(h)
        x,_=features(size,c)
        w=((t.arange(c*h).reshape(c,h)*3+t.arange(c).view(-1,1)*2)%13-6).float()/8
        y=dense_gold(g,x,w)
        wd=w.to(dev)
        pool={};checks={};refs={};sent={}
        for rule in ('node','edges','scatter'):
            plans=build(g,choose(g,rule))
            verify(g,plans)
            op=Operator(g,plans,i,dev)
            u=x[op.own].to(dev)
            for how in ('edge','early','late'):
                key=rule+'_'+how
                pool[key]=program(op,u,wd,how)
                refs[key]=y[op.own]
                sent[key]=[int(len(z.transmit)*(h if how=='early'else c)*4)for z in plans]
                if rule=='scatter':capture[label+'/'+key]=pool[key]
        tm=clocks(pool,sync,seed+j,15 if dev!='cpu'else 5,2)
        mem=measure(pool,sync)if dev!='cpu'else{}
        for k,f in pool.items():checks[k]=equal(f(),refs[k])
        data[label]=dict(shape=[size,c,h],input=[stamp(x),stamp(w)],reference=stamp(y),
            checks=checks,payload=sent,times=tm,memory=mem)
        print(label,flush=True)
    return dict(cases=data,host=event_paths(capture,sync))
if __name__=='__main__':trial(run)
