"""Interleave widths and include setup inside a completed request."""
from spectral import *
from measure import families
from plans import cachebox,predict

def panel(dev,wait,seed):
    jobs={k:{}for k in ('infer','train','parts')}
    changes={};checks={}
    base=batch(512,256)
    allfreq=reference(base.move(dtype=t.float64))
    for m in (4,16,128,256):
        raw=batch(512,m)
        assert t.equal(raw.w,base.w[:m]) and t.equal(raw.x,base.x)
        ref=correct(raw)
        q=raw.move(dev)
        changes[m]=diff(ref[0],allfreq[0],None)
        tb=basis(512,m,dev)
        routes,fixed=families(q,tb)
        f=transform(q.x)
        z=mix(f,q.w,'view')
        for k in ('view','native','block','partial','pblock','fixed','pfixed'):
            if dev!='cpu'and k=='native':continue
            name=f'{k}_{m}'
            fn=(routes|fixed)[k]
            checks[name]=audit(q,fn,ref,prefix=k in ('partial','pblock','pfixed'),grad=k in routes)
            jobs['infer'][name]=lambda a=q,g=fn:g(a)[0]
            if k in routes:jobs['train'][name]=lambda a=q,g=fn:train(a,g)
        jobs['parts'][f'R_{m}']=lambda a=q:transform(a.x)
        jobs['parts'][f'mix_{m}']=lambda a=q,u=f:mix(u,a.w,'view')
        jobs['parts'][f'I_{m}']=lambda a=z:restore(a,512)
    return dict(changes=changes,checks=checks,times={
        k:timing(z,wait,seed+i,31)for i,(k,z)in enumerate(jobs.items())})

def multi(dev,wait,seed):
    # Multiple independent calls. Outputs stay live during the timed request.
    def series(qs,tag,trainable):
        tables={};weights={};out=[]
        for q in qs:
            n=q.x.size(2);m=q.w.size(0)
            if tag in ('fft','native','fixed'):
                if tag=='fixed':
                    if 'w'not in weights:weights['w']=pack(q.w)
                    fn=lambda p:layer(p,'block',ready=weights['w'])
                else:fn=layer if tag=='fft'else lambda p:layer(p,'native')
            else:
                if n not in tables or tag=='remake':tables[n]=basis(n,m,dev)
                if tag=='pfixed':
                    if 'w'not in weights:weights['w']=pack(q.w)
                    fn=lambda p:partial(p,tables[n],'block',weights['w'])
                else:fn=lambda p:partial(p,tables[n])
            out.append(train(q,fn)if trainable else (fn(q)[0],))
        return out
    samples={};references={}
    for n in (480,512,513):
        for j in range(3):
            r=batch(n,16,frame=j);ref=correct(r)
            references[n,j]=(ref[0],*ref[3:]);samples[n,j]=r.move(dev)
            assert t.equal(r.w,batch().w)and t.equal(r.local,batch().local)
    sizes={'once':[512],'same3':[512]*3,'same12':[512]*12,
           'cycle':[480,512,513]*4,'group':[480]*4+[512]*4+[513]*4}
    windows={};errors={};counts={};plans={}
    def cases(cache=None):
        for i,(s,sequence)in enumerate(sizes.items()):
            seen={n:0 for n in sequence}
            ids=[]
            for n in sequence:
                ids.append((n,seen[n]%3));seen[n]+=1
            qs=[samples[k] for k in ids]
            for grad in (False,True):
                tag=('train_'if grad else 'infer_')+s
                base=['fft','partial','remake']
                if not grad:base+=['fixed','pfixed']
                if dev=='cpu':base.append('native')
                jobs={k:(lambda k=k:series(qs,k,grad))for k in base}
                cap={k:10 for k in jobs}
                if cache is not None:
                    if len(seen)>1:
                        for limit in [3,6,9]:
                            k='fft'+str(limit)
                            jobs[k]=jobs['fft'];cap[k]=limit
                    keys=[(n,w)for n in sequence for w in (('R','I','R','C')if grad else ('R','I'))]
                    plans[tag]={k:predict(keys,c)['misses']for k,c in cap.items()if k.startswith('fft')}
                def reset(k):
                    if cache is not None:
                        wait();cache.clear();cache.max_size=cap[k]
                        assert cache.size==0
                errors[tag]={};counts[tag]={}
                for k,fn in jobs.items():
                    reset(k)
                    actual=fn();wait()
                    if cache is not None:counts[tag][k]=cache.size
                    limits=[]
                    for ys,addr in zip(actual,ids,strict=True):
                        goal=references[addr] if grad else references[addr][:1]
                        limits.extend(diff(y,z)[0]for y,z in zip(ys,goal,strict=True))
                    errors[tag][k]=max(limits)
                    del actual
                windows[tag]=timing(jobs,wait,seed+20*i+int(grad),13,warm=2,prepare=reset)
                print(tag,windows[tag]['median'],flush=True)
    if dev!='cpu':
        with cachebox(wait)as c:cases(c)
    else:cases()
    return dict(sizes=sizes,windows=windows,errors=errors,counts=counts,predicted_misses=plans)
def main(root,dev,wait,seed):
    p=panel(dev,wait,seed);s=multi(dev,wait,seed+100)
    return dict(panel=p,series=s)
if __name__=='__main__':serial(main)
