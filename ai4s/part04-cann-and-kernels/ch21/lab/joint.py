"""Measure the best apparent choices together. Begin with raw unsorted resident endpoints."""
from width import choose,static,backend
from sequence import *
from builder import alternative
def main(folder,seed):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,m=setup(True);mm,m['files']=backend('adapter')
    n=65536;f=64
    host=[mesh(n,f,i)for i in range(3)]
    qs=[q.on(dev)for q in host]
    base=qs[0]
    assert all(t.equal(q.s,base.s) and t.equal(q.d,base.d)for q in qs)
    check(alternative(base.s,base.d,n),plan(host[0].s,host[0].d,n))
    res=dict(about=m,seed=seed,inputs=[q.stamp()for q in host],refs={},windows={})
    for mode in ('hold','change','train'):
        refs=[upstream(q)if mode=='train'else gold(q._replace(w=host[0].w)if mode=='hold'else q)[:1]for q in host]
        res['refs'][mode]=[[info(x)for x in r]for r in refs]
        def series(key,count):
            def bind():
                if key in ('view','mixed'):return implementation(base,'adapter',key)
                z=(plan if key=='regular'else alternative)(base.s,base.d,n)
                if key=='pack':
                    pre=values(base.w,z)if mode=='hold'else None
                    return lambda x,w:edges(x,z.col,z.row,values(w,z)if pre is None else pre,
                                           'view' if mode=='train'else 'mixed')
                op='one' if key in ('regular','quick')else 'degree'
                if mode=='hold':
                    if op=='one':return implementation(base,'adapter','static',z)
                    deg=static(base,z,mm)['degree']
                    return lambda x,w:deg(x)
                return lambda x,w:choose(x,w,z,mm,op)
            solve=bind()
            for j in range(count):
                if j and key=='every':solve=bind()
                q=qs[j%3]
                if mode=='train':v=train(solve,q)
                else:v=solve(q.x,base.w if mode=='hold'else q.w)
            return v
        keys=['view','mixed','pack','regular','quick','degree','every']
        for key in keys:
            for count in (1,2,3):
                check(series(key,count),refs[count-1]);wait()
        for count in [1,4,8,16,32]:
            jobs={k:lambda s=k:series(s,count)for k in keys}
            key=f'{mode}_{count}'
            res['windows'][key]=timing(jobs,wait,seed+len(res['windows']),n=15,warm=2,
                validate=lambda k,v:check(v,refs[(count-1)%3]))
            print('JOINT',key,res['windows'][key]['median'],flush=True)
    save(root/'joint.json',res)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
