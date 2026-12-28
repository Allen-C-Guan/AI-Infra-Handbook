"""Switch row/view representation independently for reading and adding."""
from shared import *
from engine import apply,plan,train,adj
def main(folder,seed):
    dev,wait,meta=setup(True);root=Path(folder).resolve();root.mkdir()
    record=dict(about=meta,seed=seed,cases={});capture={}
    for case in ('cross','shuffled'):
        host=generate(16384,37,case)
        ref=gold(host,True)
        q=to(host,dev);g=inputs(q)
        def make(i,j,q=q,g=g):
            def forward(u):
                x=u.x.index_select(0,u.s) if i=='r' else u.x.gather(0,u.s[:,None].expand(-1,u.x.size(1)))
                m=x*u.w
                b=t.zeros_like(u.x)
                y=b.index_add_(0,u.d,m) if j=='r' else b.scatter_add_(0,u.d[:,None].expand_as(m),m)
                return y,m
            def full():
                y,m=forward(g)
                return y,m,*adj(g,(y,m))
            return lambda:forward(q)[0],full
        ops={i+j:make(i,j) for i in 'rv'for j in 'rv'}
        for name,(a,b)in ops.items():
            check(a(),ref[0]);check(b(),ref)
            capture[case+'_'+name]=b
        record['cases'][case]=dict(expect=[info(x)for x in ref],
            infer=timing({k:ops[k][0]for k in ops},wait,seed,41),
            train=timing({k:ops[k][1]for k in ops},wait,seed+1,41))
        print('FACT',case,*[v['median']for k,v in record['cases'][case].items()if k!='expect'],flush=True)
    record['profile']=profile(capture,root/'raw',n=7,seed=seed)
    save(root/'factor.json',record)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
