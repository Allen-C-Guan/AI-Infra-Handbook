"""Direct V4 query, then execution. Never use the reserved fourth output for learning."""
import ctypes as c,subprocess as sp
from ascend import *

def build(root):
    src=Path(__file__).with_suffix('.cpp').resolve()
    tool=Path(os.environ['ASCEND_HOME_PATH'])
    out=root/'query.so'
    cmd=['g++','-shared','-O2','-std=c++17','-fPIC','-Wl,-z,defs',str(src),'-o',str(out),
         '-I'+str(tool/'include'),'-L'+str(tool/'lib64'),'-lopapi','-lascendcl','-lnnopbase']
    sp.run(cmd,check=True)
    op=c.CDLL(str(out)).exercise
    op.argtypes=[c.c_void_p,c.POINTER(c.c_void_p),*([c.c_int64]*4),c.POINTER(c.c_void_p),c.POINTER(c.c_uint64)]
    op.restype=c.c_int
    return op,dict(src=sha(src.read_bytes()),so=sha(out.read_bytes()),compiler=sp.check_output(['g++','-dumpfullversion'],text=True).strip())

def exercise(op,a,marker):
    contract(a)
    g,h,l,d=a.q.shape
    assert a.k.shape==a.q.shape==a.v.shape and a.q.dtype==t.float32 and a.q.device.type=='npu'
    assert all(x.is_contiguous()for x in a)and a.keep.any(-1).all().item()
    full=prep(a.keep,l)[0]
    hi=a.q.new_empty((g,h,l,8))
    out,lo=t.empty_like(a.q),t.empty_like(hi)
    args=[*a[:4],full,a.upstream,out,hi,lo]
    grads=[t.full_like(x,marker)for x in a[:4]]
    def addresses(ts):return (c.c_void_p*len(ts))(*(v.data_ptr()for v in ts))
    stream=t.npu.current_stream().npu_stream
    sizes=(c.c_uint64*2)()
    t.npu.synchronize()
    status=op(stream,addresses(args),g,h,l,d,addresses(grads),sizes)
    if status:raise RuntimeError(f'V4 request returned {status}')
    t.npu.synchronize()
    return [x.cpu()for x in [out,*grads[:3]]],dict(workspace=list(sizes),sentinel=marker,
        unchanged=int((grads[3].cpu()==marker).sum()),total=grads[3].numel())

def main(root,dev,wait,seed):
    assert dev!='cpu'
    op,metadata=build(root)
    cases={}
    for n in [32,64,96,160]:
        a=example(n,4,n,n,32,'holes').on(dev,t.float32)
        target=reference(a)
        case=[]
        for mark in (17.,-11.):
            vals,r=exercise(op,a,mark)
            r.update(errors=check(vals,target[:4],.0001),expected_norm=target[-1].norm().item())
            case.append(r)
        cases[n]=case
        print('size',n,case[0]['workspace'],[r['unchanged']for r in case],flush=True)
    return dict(build=metadata,cases=cases)
if __name__=='__main__':serial(main)
