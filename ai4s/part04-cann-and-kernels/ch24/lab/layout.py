"""Converting the table at the boundary and converting indices before code generation."""
from plan import *
def shuffle(shapes,start,end,dev):
    return t.tensor(order(shapes,start,end),dtype=t.long,device=dev)

def one(rows,mul,dev,dtype,wait,seed):
    table=compile_table(mul);other=compile_table(mul,'ir')
    raw=samples(table,rows)
    lib=native(mul);ref=lib(*raw)
    x,y,w=convert(raw,dev,dtype)
    lib=lib.to(device=dev,dtype=dtype)
    _,sx,sy,sz=table['segments']
    a,b,c=[shuffle(seg,'mul','ir',dev) for seg in (sx,sy,sz)]
    down=shuffle(sz,'ir','mul',dev)
    xx,yy=x.index_select(1,a),y.index_select(1,b)
    keep=ref.index_select(1,c.cpu())
    mode1=Indexed(table,dev,dtype);mode2=Indexed(other,dev,dtype)
    seg1=Segments(table,dev,dtype);seg2=Segments(other,dev,dtype)
    jobs={'library':lambda:lib(x,y,w),'mul':lambda:mode1(x,y,w),'ir':lambda:mode2(xx,yy,w),
          'seg_m':lambda:seg1(x,y,w),'seg_i':lambda:seg2(xx,yy,w),
          'round':lambda:mode1(xx.index_select(1,back),yy,w).index_select(1,c),
          'out_only':lambda:mode1(x,y,w).index_select(1,c),'copy':lambda:xx.index_select(1,back)}
    back=shuffle(sx,'ir','mul',dev)
    assert order(sy,'mul','ir')==list(range(y.size(1)))
    wants={'mul':ref,'library':ref,'ir':keep,'round':keep,'out_only':keep,'copy':raw[0],'seg_m':ref,'seg_i':keep}
    checks={k:diff(fn(),wants[k],3e-5,3e-5)for k,fn in jobs.items()}
    # Inputs may have unusual order. Check both directions and layout-specific derivatives.
    p=convert(samples(table,5),dev,dtype)
    gold=gradients(native(mul),convert(p))
    def through(l,r,val):
        z=mode2(l.index_select(1,a),r.index_select(1,b),val)
        return z.index_select(1,down)
    derivatives=check_all(gradients(through,p),gold)
    times=timing(jobs,wait,seed,19)
    return dict(rows=rows,scale=mul,dims=table['dims'],slots=len(table['rows']),
       index=[a.tolist(),b.tolist(),c.tolist()],checks=checks,grad=derivatives,times=times,
       input=stamp(x),output=stamp(keep)),jobs
def main(root,dev,wait,seed):
    t.set_default_dtype(t.float64)
    dtype=t.float32 if dev!='cpu'else t.float64
    tests={};watch={}
    for j,(rows,mul)in enumerate(((32,1),(32,2),(32,4),(2048,1),(2048,2),(2048,4))):
        key=f'{rows}_{mul}'
        tests[key],jobs=one(rows,mul,dev,dtype,wait,seed+j)
        if rows==2048 and mul==1:watch=jobs
        print(key,tests[key]['times']['median'],flush=True)
    return dict(cases=tests,events=profile(watch,root/'trace',3,seed) if dev!='cpu'else None)
if __name__=='__main__':serial(main)
