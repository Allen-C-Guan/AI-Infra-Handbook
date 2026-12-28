"""Isolated new CPU Inductor cache. Run only on the sample and the safe shifted case."""
import os,sys,json,time,hashlib,re
from pathlib import Path
import torch as t
import rows
from testing import sample

def main(dest):
    t.set_num_threads(1)
    x,p,_,_=sample()
    def loss(x,p):return rows.correct(x,p).square().sum()/2
    call=t.compile(loss,backend='inductor',fullgraph=True,dynamic=False)
    y=call(x,p)
    grad,=t.autograd.grad(y,x)
    t.testing.assert_close(grad,t.tensor([[2.,-1.],[2.,6.],[2.,6.]],dtype=t.double))
    # All *differences* are valid. Only the common origin and last boundary are wrong.
    # Repeats never see negative lengths, overflow or a wrong total.
    assert t.equal((p+1).diff(),p.diff())
    try:call(x,p+1)
    except Exception as err:rejection=type(err).__name__+': '+str(err).splitlines()[0][:180]
    else:raise AssertionError
    events=[]
    # Compare a clean run with a controlled stop at an actual compiled consumer.
    # A line observer never changes PyTorch functions or the generated file.
    import linecache
    class TeachingStop(Exception):pass
    bad=p+1
    def trace(frame,event,arg):
        pos=frame.f_code.co_filename
        if event=='call':
            if frame.f_code.co_name=='call' and str(cache) in pos:return trace
            return None
        if event=='line':
            text=linecache.getline(pos,frame.f_lineno).strip()
            for needle in ('torch.ops.aten.cumsum.default(', 'torch.ops.aten.searchsorted.Tensor(', 'torch.ops.rowbook.reduce.default('):
                if needle in text:
                    log.append(needle[:-1])
                    if stop and 'searchsorted' in needle:raise TeachingStop('controlled stop before search')
        return trace
    programs=[]
    cache=Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    for f in sorted(cache.rglob('*.py')):
        s=f.read_text()
        if 'def call(self, args)'not in s:continue
        start=s.index('def call(self, args)')
        snippet=s[start:].split('def benchmark_compiled_module')[0].split('def _align')[0]
        chosen=[(i,line.strip())for i,line in enumerate(s.splitlines(),1)
             if any(name in line for name in ('torch.ops.rowbook.', 'torch.ops.aten.repeat_interleave.',
                       'cpp_fused_','assert_size_stride('))and not line.lstrip().startswith('#')]
        programs.append(dict(file=f.name,sha=hashlib.sha256(s.encode()).hexdigest(),
                             calls=chosen,wrapper=snippet[:3200]))
    for fn in (loss,call):
        for stop in (False,True):
            log=[];old=sys.gettrace()
            try:
                sys.settrace(trace)
                fn(x,bad)
            except Exception as err:result=[type(err).__name__,str(err).splitlines()[0][:100]]
            else:raise AssertionError
            finally:sys.settrace(old)
            events.append(dict(mode='eager'if fn is loss else 'compiled',stop=stop,calls=log,result=result))
    info=dict(observed=events,torch=t.__version__,grad=grad.tolist(),loss=float(y.detach()),rejection=rejection,programs=programs)
    with dest.open('x')as f:json.dump(info,f,indent=1)
    print(rejection,[(p['file'],len(p['calls']))for p in programs])
if __name__=='__main__':main(Path(sys.argv[1]))
