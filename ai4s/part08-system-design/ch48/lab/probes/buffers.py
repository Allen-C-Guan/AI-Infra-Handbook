"""Run each CPU plan in a separate process to get the XLA text dump when available."""
from pathlib import Path
import os,sys,subprocess,json,hashlib,re
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def collect(folder):
    report=dict(script=sha(Path(__file__)),buffers={})
    for k in ['xyz','flat','batch','remat']:
        d=folder/k;d.mkdir()
        env=dict(os.environ,JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',JAX_NUM_CPU_DEVICES='1',
                 XLA_FLAGS=f'--xla_dump_to={d} --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_objective')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'compile',k],check=True,env=env)
        table,=d.rglob('*buffer-assignment.txt')
        summary,=d.rglob('*memory-usage-report.txt')
        selected=[];alloc=None
        for i,s in enumerate(table.read_text().splitlines(),1):
            if s.startswith('allocation '):alloc=s[:154]
            if re.search(r'\bs32\[(2,)?4096,8(,1|,3)?\]',s)and 'offset' in s:
                selected.append([i,alloc,s.strip()[:286]])
        report['buffers'][k]=dict(table=sha(table),summary=sha(summary),rows=selected,
                           head=[s[:208]for s in summary.read_text().splitlines()[:31]])
    with (folder/'report.json').open('x')as f:json.dump(report,f,indent=1)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    if sys.argv[1]=='compile':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from kernel import *
        mode=dict(xyz=(0,0),flat=(1,0),batch=(1,1),remat=(1,1,True))[sys.argv[2]]
        args=initial(16,481)
        z=jax.jit(runner(16,*mode)).lower(*args).compile()
        jax.block_until_ready(z(*args))
        print(sys.argv[2],z.memory_analysis().temp_size_in_bytes,flush=True)
    else:
        p=Path(sys.argv[1]).resolve();p.mkdir()
        collect(p)
