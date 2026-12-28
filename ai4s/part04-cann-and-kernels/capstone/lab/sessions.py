"""What survives across eight independent inputs? One cached entry per stage."""
from ring import *
from clocks import serial
from trials import measure
names=['orbit','calibrate','distort']
policies=['one_each','lag_each','one_exact','lag_exact','one_shift','lag_shift','lag_device_shift','grid_shift','edge_fft_shift']

def inputs(name):
    for i in range(8):
        base,a,h,x,g=sample(512,128,2,frame=i)
        va=vh=0
        if name=='orbit':base=tuple((j+11*i)%512 for j in base)
        elif name=='calibrate':
            a=a.clone()
            a[0]=(i+1)/16
            va=i
            vh=i//4
            h=h.roll(vh)
        elif name=='distort':
            base=((base[0]+i)%512,*base[1:])
        else:raise KeyError(name)
        yield (base,a,h,x,g),va,vh

def prepare(series,dev):
    # A version token can only be reused for unchanged content in this session.
    frames=[];answers=[];registry={}
    for v,va,vh in series:
        base,a,h,x,g=v
        top=Topology(base,len(h))
        for key,tensor in [(('a',va),a),(('h',vh),h)]:
            if not t.equal(registry.setdefault(key,tensor),tensor):raise ValueError('changed value under an old token')
        gold=manual(v)['y']
        answers.append(gold)
        frames.append((top,a.to(dev),h.to(dev),x.to(dev),va,vh))
    return frames,answers

def execute(frames,policy,audit=None):
    name,mode=policy.rsplit('_',1)
    result=[]
    previous=stamp=None
    taps=eye=None
    last_filter=None
    if name=='grid':
        # Unlike the host-built reference, cache the n-by-n table across geometry changes.
        start=frames[0]
        eye=t.eye(start[0].n,dtype=start[3].dtype,device='cpu').to(start[3].device)
        taps=start[0].taps(start[3])
    for top,a,h,x,va,vh in frames:
        n=top.n
        pos=top.base
        if mode=='shift':pos=tuple((j-pos[0])%n for j in pos)
        # Only final sensor outputs are requested. There is no grid anchor here.
        key=(n,pos)
        build=mode=='each' or key!=previous
        form=build or stamp!=(va,vh)
        if name=='grid':
            if last_filter!=vh:
                kernel=h.index_select(0,taps).view(n,n)
                last_filter=vh
            if build:
                columns=t.tensor([*top.base,*[(j+1)%n for j in top.base]],dtype=t.long,device=x.device)
                left,right=eye.index_select(1,columns).chunk(2,dim=1)
            if form:
                A=left*(1-a)+right*a
                op=A.T@(kernel@A)
            value=op@x
        else:
            if build:
                r=Route('lag',top,x,True)if name=='lag_device'else Route(name,top,x)
            if form:op=r.form(a,h)
            value=r.evaluate(x,op)
        result.append(value)
        previous=key
        stamp=(va,vh)
        if audit is not None:audit.append([int(build),int(form)])
    return tuple(result)

def service(root,dev,wait,seed):
    cases={};trace={}
    for j,name in enumerate(names):
        series=list(inputs(name))
        frames,answers=prepare(series,dev)
        # Capture this scenario now. Profiling runs only after the loop.
        pool={k:lambda k=k,batch=frames:execute(batch,k) for k in policies}
        clock=timing(pool,wait,seed+17*j,n=13,warm=2)
        memory=measure(pool,wait)if 'npu'in dev else {}
        attempts={}
        for k in policies:
            tally=[]
            outputs=execute(frames,k,tally)
            errors=[delta(res,gold)for res,gold in zip(outputs,answers,strict=True)]
            assert max(errors)<2.e-5
            attempts[k]=dict(history=tally,errors=errors)
        top,a,h,x,va,vh=frames[0]
        r=Route('one',top,x);d=r.form(a,h)
        stale=[delta(r.evaluate(f[3],d),target)for f,target in zip(frames,answers)]
        if name=='orbit':assert max(stale)<2.e-5
        else:assert max(stale)>1.e-4
        cases[name]=dict(requests=[dict(cell=list(v[0]),a=va,h=vh,values=[info(z) for z in v[1:4]])
                   for v,va,vh in series],attempts=attempts,times=clock,memory=memory,stale=stale)
        if 'npu'in dev:
            for k in ('one_shift','lag_shift','lag_device_shift','grid_shift'):trace[name+'_'+k]=pool[k]
        print(name,{k:round(v,2)for k,v in clock['median'].items()},flush=True)
    events=profile(trace,root/'trace',2,seed)if trace else None
    if events:
        for window in events['windows']:
            label,policy=window['case'].split('_',1)
            counts=Counter(v['Type']for v in window['tasks'])
            hist=cases[label]['attempts'][policy]['history']
            builds,forms=map(sum,zip(*hist))
            assert counts['BatchMatMulV3']==len(hist)
            if policy=='lag_device_shift':
                assert counts['FloorMod']==builds and counts['GatherV2']==forms
            if policy=='lag_shift':assert counts['GatherV2']==forms
            if policy in ('one_shift','grid_shift'):assert counts['MatMulV3']==2*forms
    # Test a producer that changed a versioned input but failed to advance its token.
    z=list(inputs('calibrate'))[:2]
    z[1]=(z[1][0],0,0)
    try:prepare(z,'cpu')
    except ValueError as e:refused=str(e)
    else:raise AssertionError('duplicate token')
    return dict(cases=cases,refused=refused,events=events)
if __name__=='__main__':serial(service)
