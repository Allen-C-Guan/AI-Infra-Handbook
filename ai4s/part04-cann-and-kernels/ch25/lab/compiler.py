"""Inspect both generated programs. Compilation is separate from steady clocks."""
from rows import *
import re,warnings
from torch.nn.attention.flex_attention import flex_attention
from torch._inductor.utils import run_and_get_code

def mixed(q,k,v,b,keep):
    def mod(s,g,h,i,j):
        return t.where(keep[g,0,0,j],s+b[0,h,i,j],-t.inf)
    return flex_attention(q,k,v,score_mod=mod)
def stripped(q,k,v,b,keep):
    mask=keep[:,0,0]
    offset=b[0]
    def mod(s,g,h,i,j):
        return t.where(mask[g,j],s+offset[h,i,j],-t.inf)
    return flex_attention(q,k,v,score_mod=mod)

def flex_trials(a,ref):
    trials={}
    for tag,op,goal in [('mixed',mixed,'learn'),('stripped',stripped,'learn'),
                        ('compile_eval',t.compile(stripped,fullgraph=True),'forward'),
                        ('compile_train',t.compile(stripped,fullgraph=True),'learn')]:
        with warnings.catch_warnings(record=True)as log:
            try:r=run(op,a,goal)
            except Exception as e:
                trials[tag]=dict(error=type(e).__name__,first=str(e).splitlines()[0][:300])
            else:
                trials[tag]=dict(check=check(r,ref[:len(r)]))
            trials[tag]['warnings']=[str(w.message).splitlines()[0][:210]for w in log[:3]]
    assert 'check'in trials['stripped']
    return trials

def listing(code,path):
    # Store the whole text only in the reproduction directory. Publish lines relevant to allocation.
    path.write_text(code)
    lines=code.splitlines()
    return dict(sha=sha(code.encode()),lines=len(lines),relevant=[
        [i,s.strip()[:300]]for i,s in enumerate(lines,1)
        if re.match(r' +(buf|extern_kernels|cpp_fused|return \(|assert_size_stride|del |aten\.)',s)])
def main(root,dev,wait,seed):
    assert dev=='cpu'
    a=example(3,2,64,64,32,'empty').on('cpu',t.float32)
    ref=run(explicit,a.on('cpu',t.float64))
    flex=flex_trials(a,ref)
    print('flex',flex,flush=True)
    outputs={}
    for tag,fn in [('explicit',explicit),('sdpa',sdpa),('stream',stream(24))]:
        runner=t.compile(fn,fullgraph=True,dynamic=False)
        def first():return run_and_get_code(lambda:run(runner,a))
        (vals,src),cold=timed(first,wait)
        print(tag,len(src),cold,flush=True)
        assert len(src)>=2
        rows=[listing(text,root/f'{tag}-{i}.txt')for i,text in enumerate(src)]
        def eager():return run(fn,a)
        def compiled():return run(runner,a)
        # Fresh data, same shapes, including valid positions that were absent on the trace input.
        other=example(3,2,64,64,32,'prefix',seed=91).on(dev,t.float32)
        result=dict(emit=rows,elapsed=cold,first=check(vals,ref),steady=check(compiled(),ref),
            change=check(run(runner,other),run(explicit,other.on('cpu',t.float64))),
            times=timing(dict(eager=eager,compiled=compiled),wait,seed,19))
        outputs[tag]=result
    return dict(flex=flex,cases=outputs,input=a.describe(),avx2=t.cpu._is_avx2_supported())
if __name__=='__main__':serial(main)
