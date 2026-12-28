"""Offline compilation and static instruction evidence, not CUDA timing."""
from pathlib import Path
import os,json,re,sys,shutil,subprocess,hashlib
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def tool(name):
    exe=shutil.which(name)
    if not exe:raise FileNotFoundError(name)
    return str(Path(exe).resolve())
def cmd(args):
    return subprocess.run(args,cwd=here,capture_output=True,text=True,check=True)
def extract(pitch,root):
    target=root/f'sm90-{pitch}.cubin'
    flags=['-arch=sm_90','-std=c++17','-O3','-lineinfo','-Xptxas=-v',f'-DPITCH={pitch}']
    cc=cmd([tool('nvcc'),*flags,'--cubin','owners.cu','-o',str(target)])
    txt=cc.stderr+cc.stdout
    r=cmd([tool('cuobjdump'),'--dump-resource-usage',str(target)]).stdout
    s=cmd([tool('cuobjdump'),'--dump-sass',str(target)]).stdout
    e=cmd([tool('cuobjdump'),'--dump-elf',str(target)]).stdout
    for suffix,t in [('log',txt),('resource',r),('sass',s),('elf',e)]:target.with_suffix('.'+suffix).write_text(t)
    result=dict(pitch=pitch,flags=flags,sha=sha(target),entries={})
    for k in ['four_rows','four_teams']:
        frag=txt.split(f"Compiling entry function '{k}'")[1].split('Compiling entry function')[0]
        stat=re.search(r'Used (\d+) registers, used (\d+) barriers(?:, (\d+) bytes smem)?',frag)
        regs,bars,shared=[int(v or 0)for v in stat.groups()]
        spills=list(map(int,re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',frag).groups()))
        summary=r.split('Function '+k+':')[1].strip().splitlines()[0]
        elf=int(re.search(r'SHARED:(\d+)',summary)[1])
        asm=s.split('Function : '+k)[1].split('Function :')[0]
        body=[[pos,' '.join(op.split())]for pos,op in re.findall(r'/\*([0-9a-f]+)\*/\s+([^;\n]+);',asm)]
        assert regs==int(re.search(r'REG:(\d+)',summary)[1])and body
        assert shared==(0 if k=='four_rows'else 4*pitch*4)
        assert bars==sum('BAR.SYNC'in op for _,op in body)
        # Optimistic count. Assume maximum SM90 shared memory partition.
        bounds=dict(block_limit=32,warps=64//4,registers=65536//(regs*128),smem=(228*1024)//(1024+shared))
        result['entries'][k]=dict(registers=regs,barriers=bars,shared=shared,stack_store_load=spills,section=elf,
            bounds=bounds,upper=min(bounds.values()),sass=body)
    return result
def main(root):
    root=root.resolve();root.mkdir()
    z=dict(version=cmd([tool('nvcc'),'--version']).stdout.strip().splitlines()[-2:],hardware_run=False,
        sources={f:sha(here/f)for f in ('owners.cu','launch.cu')},builds=[])
    for p in (37,40,48,1024,2048):
        d=extract(p,root)
        z['builds'].append(d)
        print('CUBIN',p,[(v['registers'],v['shared'],v['section'],v['barriers'],v['upper'])for v in d['entries'].values()],flush=True)
    exe=root/'check-sm90'
    cmd([tool('nvcc'),'-O3','-arch=sm_90','-std=c++17','launch.cu','-o',str(exe)])
    z['validator_linked']=exe.is_file()
    with (root/'result.json').open('x')as f:json.dump(z,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
