"""Compile-only SM90 check. Optionally run verify manually on one assigned device."""
import sys,re,subprocess,shutil
from clocking import Path,save,sha
from contract import PATTERNS,make,reference
here=Path(__file__).resolve().parent
def execute(args):
    r=subprocess.run(args,cwd=here,check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    return r.stdout
def main(folder):
    root=Path(folder).resolve();root.mkdir()
    nv=shutil.which("nvcc");obj=shutil.which("cuobjdump")
    if not (nv and obj):raise RuntimeError("CUDA offline tools missing")
    flags=['-O3','-std=c++17','-arch=sm_90','-lineinfo']
    cubin=root/'warp.cubin'
    cc=execute([nv,*flags,'-Xptxas=-v','--cubin','warp.cu','-o',cubin])
    sass=execute([obj,'--dump-sass',cubin])
    (root/'build.txt').write_text(cc)
    (root/'warp.sass').write_text(sass)
    execute([nv,*flags,'verify.cu','-o',root/'check-sm90'])
    with (root/'cases.bin').open('xb') as f:
        for name in PATTERNS:
            for shuffled in (False,True):
                q=make(name,shuffled=shuffled)
                for t in (q[1].int(),q[0],reference(q)[0]):f.write(t.numpy().tobytes())
    kernels={}
    for key in ('by_edge','by_target'):
        part=sass.split('Function : '+key)[1].split('Function :')[0]
        inst=[(p,' '.join(x.split()))for p,x in re.findall(r'/\*([0-9a-f]+)\*/\s+([^;\n]+);',part)]
        assert any('REDG.E.ADD' in q for _,q in inst)
        if key=='by_target':
            assert all(any(pat in q for _,q in inst)for pat in ['VOTE','MATCH.ANY','SHFL'])
        kernels[key]=inst
    z=dict(compiler=execute([nv,'--version']).splitlines()[-2:],flags=flags,device_run=False,
       objects={k:sha((root/k).read_bytes())for k in ('warp.cubin','check-sm90','cases.bin')},
       sources={k:sha((here/k).read_bytes())for k in ('warp.cu','verify.cu')},kernels=kernels)
    save(root/'gpu.json',z)
if __name__=='__main__':main(sys.argv[1])
