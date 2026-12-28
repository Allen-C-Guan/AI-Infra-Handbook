"""A small data-driven selector. Budgets name explicit storage, not opaque library scratch."""
from chain import *
from execution import storage_trace

# Freeze both sets before measurement. Never feed evaluation times back to the fit.
calibrate=[small,(2,8,64,8,64),(4,16,32,24,32),(8,64,24,96,32),
           principal,thin,(4,256,48,64,80),(16,64,64,48,64),(8,256,96,16,32),
           (8,512,16,48,32),(16,128,128,128,64),(8,512,128,16,128)]
held=[(1,3,8,5,7),(3,7,17,9,25),tie,(4,41,64,10,64),
      (4,97,32,96,64),(12,128,64,48,48),(8,384,96,12,80),(16,320,64,160,64)]
names=['flatL','flatR','batchL','batchR']

def key(dims,fmt):
    return 'x'.join(map(str,dims))+'_'+fmt
def describe(dims,fmt,method,grad=False):
    if fmt not in ('row','inter') or method not in names:raise ValueError('unsupported representation')
    if len(dims)!=5 or min(dims)<1:raise ValueError('positive dimensions required')
    b,k,i,r,o=dims;n=b*k
    side=method[-1]
    flat=method.startswith('flat')
    products,mid=plan(dims)[side]
    # Only flat routes request an explicit logical [n,i] reshape.
    must_copy=flat and fmt=='inter' and min(i,b,k)>1
    copy=n*i if must_copy else 0
    broadcast=0 if flat or b==1 else (b*(i*r+r*o) if side=='L' else b*i*o)
    # For these four routes the two matmul nodes (without loss) retain the
    # intermediate and, in the case of non-viewable reshape, one packed input.
    saved=4*(copy+mid) if grad else 0
    # Extra live output of the first contraction plus any explicit packed input.
    work=4*(copy+mid)
    # A model feature for the batched backward prior to summing over b.
    # This is traffic, not a lifetime claim or an actual backend reservation.
    extra=broadcast if grad else 0
    io=n*i+i*r+r*o+n*o+2*mid
    reason=('merge_bk_requires_copy' if must_copy else
            'batch_expand_alias_check_kernel' if not flat else 'merge_bk_is_view')
    return dict(method=method,order=side,form='flat' if flat else 'batch',
                multiplies=products,intermediate=4*mid,pack=4*copy,
                saved=saved,working=work,output=4*n*o,
                expanded=4*broadcast,reason=reason,
                features=[1.,products*(3 if grad else 1)/1e6,io*(3 if grad else 1)/65536,
                          2*copy/65536,(broadcast+extra)/65536])

def fit(cases,grad):
    # Weighted non-negative least squares, five variables. Enumerate active sets.
    # Minimize sum of squared relative errors on calibration points only.
    coeff={}
    for name in names:
        x=[];y=[]
        for c in cases.values():
            assert tuple(c['dims'])in calibrate
            x.append(describe(c['dims'],c['layout'],name,grad)['features'])
            y.append(c['times']['train' if grad else 'infer']['median'][name])
        a=np.array(x)/np.array(y)[:,None]
        best=float('inf')
        for mask in range(1,32):
            ok=[i for i in range(5) if mask>>i&1]
            vec=np.zeros(5)
            vec[ok]=np.linalg.lstsq(a[:,ok],np.ones(len(y)),rcond=None)[0]
            if np.any(vec<0):continue
            score=float(((a@vec-1)**2).sum())
            if score<best:best=score;winner=vec
        coeff[name]=winner.tolist()
    return coeff

def choose(dims,fmt,grad,coeff,work_cap=None,save_cap=None):
    table=[]
    for method in names:
        row=describe(dims,fmt,method,grad);why=[]
        if work_cap is not None and row['working']>work_cap:why.append('working')
        if save_cap is not None and row['saved']>save_cap:why.append('saved')
        score=sum(a*b for a,b in zip(row['features'],coeff[method],strict=True))
        table.append(dict(row,estimate_us=score,reject=why))
    ranked=sorted((v for v in table if not v['reject']),key=lambda v:v['estimate_us'])
    # For a close call prefer a simple two-mm path, if one is within five percent.
    possible=[v for v in ranked if v['estimate_us']<=1.05*ranked[0]['estimate_us']]
    simple=[v for v in possible if v['form']=='flat']
    pick=(simple or possible)[0] if possible else None
    return dict(choose=pick,rows=table)

def observe(fn,q,dev,wait):
    r=storage_trace(fn,q)
    extra={z['source']:z['storage']for z in r if z['source'].startswith('T')}
    out=dict(saved_rows=r,held=sum(extra.values()))
    if dev!='cpu':
        from backend import measure_alloc
        out.update(infer_peak=measure_alloc(lambda:fn(*q),wait),
                   train_peak=measure_alloc(lambda:train(fn,q),wait))
    return out

def bench(dims,fmt,dev,wait,seed):
    q0=make(dims,fmt);q=move(q0,dev);oracle=reference(q0)
    fwd={k:(lambda fn=routes[k]:fn(*q)) for k in names}
    rev={k:(lambda fn=routes[k]:train(fn,q))for k in names}
    starts={};checks={};order=names.copy();random.Random(seed).shuffle(order)
    for k in order:
        ans,f=timed(fwd[k],wait);diff(ans,oracle[0])
        vals,g=timed(rev[k],wait);checks[k]=errors(vals,oracle)
        starts[k]=[f,g];del vals,ans
    times=dict(infer=timing(fwd,wait,seed,17),train=timing(rev,wait,seed+1,17))
    observed={k:observe(routes[k],q,dev,wait) for k in names}
    return dict(dims=dims,layout=fmt,x=stamp(q[0]),first_order=order,first=starts,
                errors=checks,times=times,storage=observed)

def assess(c,coeff):
    out={}
    for mode,grad in [('infer',False),('train',True)]:
        p=choose(c['dims'],c['layout'],grad,coeff[mode])
        pick=p['choose']['method'];z=c['times'][mode]['median']
        fastest=min(z,key=z.get)
        flops=min(p['rows'],key=lambda v:v['multiplies'])['method']
        out[mode]=dict(prediction=p,best=fastest,ratio=z[pick]/z[fastest],
                       predicted_error=(p['choose']['estimate_us']-z[pick])/z[pick],
                       flops=flops,base_ratio=z[flops]/z[fastest])
    return out

def main(root,dev,wait,seed):
    data={};tests={}
    for j,dims in enumerate(calibrate):
        for fmt in ('row','inter'):
            data[key(dims,fmt)]=bench(dims,fmt,dev,wait,seed+j*2+int(fmt=='inter'))
    coeff={mode:fit(data,mode=='train')for mode in ('infer','train')}
    frozen=sha(json.dumps(coeff,sort_keys=True).encode())
    save(root/'fit.json',dict(coeff=coeff,sha=frozen))
    print('locked',frozen,flush=True)
    for j,dims in enumerate(held):
        for fmt in ('row','inter'):
            label=key(dims,fmt)
            c=bench(dims,fmt,dev,wait,seed+1000+j*2+int(fmt=='inter'))
            c['report']=assess(c,coeff)
            tests[label]=c
            print(label,[(z['prediction']['choose']['method'],z['best'],round(z['ratio'],3))for z in c['report'].values()],flush=True)
    caps={v:choose(tie,'inter',True,coeff['train'],work_cap=100000,save_cap=v)for v in (16000,20000,60000,70000)}
    return dict(train=data,test=tests,coeff=coeff,locked=frozen,caps=caps)
if __name__=='__main__':serial(main)
