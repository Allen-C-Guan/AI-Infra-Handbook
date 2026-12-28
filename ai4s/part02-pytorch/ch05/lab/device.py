"""Optional paired NPU trial. Pass the index of an allocated NPU and a new log path."""
import argparse,json,time
from pathlib import Path
import torch
def main(index,out):
    import torch_npu
    torch.npu.set_device(index)
    def stamp(t):
        return dict(format=torch.ops.npu.get_npu_format(t),backend_size=torch.ops.npu.get_storage_size(t),
                    shape=list(t.shape),stride=list(t.stride()),offset=t.storage_offset(),
                    contiguous=t.is_contiguous(),dtype=str(t.dtype))
    with out.open('x')as f:
        def emit(**kw):
            print(json.dumps(kw),file=f,flush=True)
        emit(device=torch.npu.get_device_name(index),torch=torch.__version__,
             extension=torch_npu.__version__,requested=29,
             allow_internal=str(getattr(torch.npu.config,'allow_internal_format',None)))
        for m,n in [(17,31),(512,512),(513,511)]:
            host=(torch.arange(m*n)%1000).to(torch.float16).reshape(m,n)
            x=host.to('npu:'+str(index))
            torch.npu.synchronize()
            a=stamp(x);fmt=a['format']
            emit(input=a)
            if fmt!=2:
                emit(skip='input is not ND')
                continue
            for i in range(12):
                for ask in ([2,29] if i%2==0 else [29,2]):
                    torch.npu.synchronize()
                    t=time.perf_counter_ns()
                    y=torch.ops.npu.npu_format_cast(x,ask)
                    torch.npu.synchronize()
                    t1=time.perf_counter_ns()
                    z=torch.ops.npu.npu_format_cast(y,fmt)
                    torch.npu.synchronize()
                    t2=time.perf_counter_ns()
                    b,c=stamp(y),stamp(z)
                    valid=torch.equal(z.cpu(),host)
                    emit(iteration=i,request=ask,output=b,back=c,alias=y.data_ptr()==x.data_ptr(),
                         out_ns=t1-t,back_ns=t2-t1,roundtrip=valid,requested_format_matched=b['format']==ask)
                    if not valid or stamp(x)!=a or c['format']!=fmt:raise RuntimeError('round trip failed')
                    del y,z
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('index',type=int)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    main(args.index,args.out)
