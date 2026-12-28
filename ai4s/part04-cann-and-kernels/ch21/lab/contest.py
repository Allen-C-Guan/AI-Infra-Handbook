"""A shared plan is also available to a strong non-SpMM implementation."""
from sequence import *
def series(key,count,qs,mode,wait,barrier):
    q=qs[0]
    if key in ('mixed','view'):fn=implementation(q,'adapter',key)
    else:
        z=plan(q.s,q.d,len(q.x))
        if key=='library':fn=implementation(q,'adapter','static'if mode=='hold'else'update',z)
        else:
            pre=values(q.w,z)if mode=='hold'else None
            def fn(x,w):
                a=values(w,z)if pre is None else pre
                return edges(x,z.col,z.row,a,'view'if mode=='train'else 'mixed')
    for i in range(count):
        now=qs[i%3]
        if mode=='train':ans=train(fn,now)
        else:ans=fn(now.x,q.w if mode=='hold'else now.w)
        if barrier:wait()
    return ans

def main(folder,seed):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,m=setup(True)
    from routes import backend
    _,m['files']=backend('adapter')
    z=dict(about=m,seed=seed,inputs={},refs={},windows={})
    for n,f in [(65536,64),(16384,37)]:
        host=[mesh(n,f,j)for j in range(3)]
        qs=[q.on(dev)for q in host]
        z['inputs'][str(n)]=[q.stamp()for q in host]
        for mode in ['hold','change','train']:
            ref=[upstream(q)if mode=='train'else gold(q._replace(w=host[0].w)if mode=='hold'else q)[:1]for q in host]
            z['refs'][str(n)+'_'+mode]=[[info(v)for v in ans]for ans in ref]
            for count in (1,2,3):
                for k in ['library','pack','view','mixed']:
                    check(series(k,count,qs,mode,wait,False),ref[count-1])
            grid=([(i,False)for i in (1,8,16,24,32,48,64)]+[(32,True)])if n==65536 else [(8,False),(64,False)]
            for count,barrier in grid:
                jobs={k:lambda label=k:series(label,count,qs,mode,wait,barrier)for k in ('view','mixed','pack','library')}
                tag=f'{n}_{mode}_{count}'+('_sync' if barrier else '')
                tm=z['windows'][tag]=timing(jobs,wait,seed+len(z['windows']),13,1,2,
                    validate=lambda k,v:check(v,ref[(count-1)%3]))
                print('CONTEST',tag,tm['median'],flush=True)
    save(root/'contest.json',z)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
