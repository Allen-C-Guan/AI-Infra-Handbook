"""Measure actual decisions on new values, with and without trainable offsets."""
from bench import *
from choices import Pick
def calibration(dev,wait,seed,about):
    data=dict(about=about,cases={})
    for n in (96,160):
        jobs,r=suite(n,4,dev)
        r['times']={goal:timing(pool,wait,seed+n,17)for goal,pool in jobs.items()}
        r['memory']=memory({goal+'_'+k:f for goal,pool in jobs.items()for k,f in pool.items()},wait)
        data['cases'][str(n)]=r
    return data
def series(root,dev,wait,seed):
    assert dev!='cpu'
    about=dict(device=t.npu.get_device_name(0),torch=t.__version__,ext=sys.modules['torch_npu'].__version__)
    data,cold=timed(lambda:calibration(dev,wait,seed,about),wait)
    auto=Pick(data,dev)
    small=Pick(data,dev,128*2**20)
    denied=Pick(data,dev,16*2**20)
    tests={};mixed={}
    for n in (80,96,160):
        a=example(n,4,n,n,32,'empty',seed=112).on(dev,t.float32)
        case=tests[n]=dict(large=auto.select(a,'learn'))
        try:denied.issue(a,'learn')
        except MemoryError as e:case['reject']=str(e)
        else:raise AssertionError
        if n in (96,160):
            case['bounded']=small.select(a,'learn')
            case['delta']=check(small.issue(a,'learn'),reference(a),.0001)
            case['memory']=memory(dict(replay=lambda:small.issue(a,'learn')),wait)['replay']
        else:case['fallback']=check(auto.issue(a,'learn'),reference(a),.0001)
    pool=[example(160,4,160,160,32,mode,seed=316+i).on(dev,t.float32)
          for i,mode in enumerate(('prefix','holes','empty','all'))]
    checks=[]
    for a in pool:
        target=reference(a)
        row={}
        for goal in ('learn','train'):
            for name,op in [('auto',auto.issue),('sdpa',lambda x,s:run(sdpa,x,s)),('native',lambda x,s:run(restored(96),x,s))]:
                z=op(a,goal)
                row[name+'_'+goal]=check(z,target[:len(z)],.0001)
        checks.append(row)
    for count in (0,1,2,3,4):
        goals=['learn'if j<count else'train'for j in range(4)]
        def cycle(op):
            # Return each result to the caller and release it before starting the next.
            for x,s in zip(pool,goals,strict=True):
                r=op(x,s)
                del r
        native=restored(96)
        jobs=dict(auto=lambda:cycle(auto.issue),native=lambda:cycle(lambda x,s:run(native,x,s)),
                  sdpa=lambda:cycle(lambda x,s:run(sdpa,x,s)))
        mixed[count]=dict(goals=goals,route=[auto.select(x,s)for x,s in zip(pool,goals)],
                          times=timing(jobs,wait,seed+count,17),memory=memory(jobs,wait))
        print('mix',count,mixed[count]['route'],mixed[count]['times']['median'],flush=True)
    return dict(calibration=data,construction=cold,tests=tests,checks=checks,mix=mixed,inputs=[a.describe()for a in pool])
if __name__=='__main__':serial(series)
