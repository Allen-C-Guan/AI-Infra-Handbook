"""Persist the decision points in TORCH_LOGS and leave the complete log next to the run."""
import json,sys,subprocess,os,re
from pathlib import Path
def collect(dest):
    raw=dest.with_suffix('.log')
    env=dict(os.environ,TORCH_LOGS='graph_breaks,guards,recompiles,dynamic',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    with raw.open('x')as log:subprocess.run([sys.executable,__file__,'--observe'],check=True,env=env,stderr=log)
    data={}
    for line in raw.read_text().splitlines():
        if line.startswith('CASE '):
            data[line[5:]]=current=[];continue
        if not any(m in line for m in ['Graph break in user code','Graph Break Reason:','Unsupported Tensor.item()',
                 'attempted to jump','EQUALS_MATCH:','TENSOR_MATCH:','___stack0 ==','Recompiling function',
                 'create_unbacked_symint u','compute_unbacked_bindings','runtime_assert','Data-dependent branching']):continue
        line=re.sub(r'^[IVWE]\d+\s.*?\]\s+\[.*?\]\s*','',line)
        line=re.sub(r'(?:/[^\s/]+)+/front\.py|(?:[\w.-]+/)+front\.py','front.py',line)
        line=re.sub(r'\s+',' ',line.strip())
        current.append(line)
    with dest.open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':
    if sys.argv[1]=='--observe':
        from capture import record
        from front import inferred,guarded,tensor_if
        for fn,full in [(guarded,False),(inferred,True),(guarded,True),(tensor_if,False)]:
            print('CASE '+fn.__name__+'-'+str(full),file=sys.stderr,flush=True)
            record(fn,['tail','last','tail','one'],full=full)
    else:collect(Path(sys.argv[1]))
