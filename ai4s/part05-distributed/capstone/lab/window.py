"""One resident row step. Keep the two external layout changes outside this local experiment."""
from layer import *
def programs(r,p,dev,seed,trace=False):
    data=field(p,seed)
    layer=Layer(p,data,r,dev)
    section=sl(cuts(p.h),r)
    x=data[0][:,section].contiguous().float().to(dev)
    expected=exact(p,data)[0][:,section]
    w=layer.weight
    def step(method,delay,dense=False):
        return layer.unit(x,None,w,'stay',method,delay,trace,layer.dense if dense else layer.local)
    def comm():
        return layer.vertical.launch(layer.vertical.pack(x),'compact').receive()
    jobs={'comm':comm,'project':lambda:layer.local(x),'dense':lambda:layer.dense(x),
          'gemm/early':lambda:step('compact',False,True),'gemm/late':lambda:step('compact',True,True)}
    for how in ('compact','direct'):
        for delay in (True,False):
            jobs[how+('/late'if delay else '/early')]=lambda h=how,d=delay:step(h,d)
    full=data[0]
    remote=t.stack([full[:,sl(cuts(p.h),q).stop-1 if q<r else sl(cuts(p.h),q).start]
                    for q in layer.vertical.sorted])
    return jobs,{'comm':remote,'project':spectral(full[:,section],p.k),'dense':spectral(full[:,section],p.k),'unit':expected}

def schedule():return {'small':Case(128,512,8,5,1),'large':Case(256,1024,8,5,1)}
def run(i,n,dev,path,seed,sync):
    cases={}
    for tag,p in schedule().items():
        jobs,want=programs(i,p,dev,seed)
        ts=clocks(jobs,sync,seed+p.w,21 if dev!='cpu'else 7,4)
        checks={k:compare([fn()],[want.get(k,want['unit'])])for k,fn in jobs.items()}
        cases[tag]=dict(case=p.tags,times=ts,checks=checks)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
