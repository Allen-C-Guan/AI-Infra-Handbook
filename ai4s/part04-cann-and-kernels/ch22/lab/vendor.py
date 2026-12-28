"""Compile the independent FFTW or cuFFT example in a fresh output folder."""
from pathlib import Path
import os,sys,json,subprocess as sp,hashlib

def check(cmd,cwd,env):
    return sp.check_output(cmd,cwd=cwd,env=env,text=True)
def main(out,kind,seed):
    p=Path(out).resolve();p.mkdir()
    cuda=kind=='cuda'
    lib=Path(os.environ['CUFFT_ROOT'if cuda else 'FFTW_ROOT']).resolve()
    name='geometry'if cuda else 'many'
    src=Path(__file__).resolve().with_name(name+'.cpp')
    inc=[lib/'include'];libs=[lib/'lib']
    if cuda:
        root=Path(os.environ['CUDA_ROOT']).resolve()
        inc.extend([root/'include',Path(os.environ['CCCL_INCLUDE']).resolve()])
        libs.append(root/'lib')
    flags=['-l:libcufft.so.12','-l:libcudart.so.13']if cuda else ['-lfftw3f','-pthread']
    cmd=['g++','-O3','-std=c++20',str(src),*['-I'+str(q)for q in inc],
         *['-L'+str(q)for q in libs],*flags,'-o',name]
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']=':'.join([*(str(v) for v in libs),env.get('LD_LIBRARY_PATH','')])
    sp.run(cmd,cwd=p,env=env,check=True)
    data=json.loads(check(['./'+name]+([]if cuda else [str(seed)]),p,env))
    symbols=check(['nm','-D',name],p,env)
    names=['cufftMakePlanMany','cufftSetAutoAllocation','cufftSetWorkArea','cufftExecR2C','cufftExecC2R'] if cuda else ['fftwf_execute_dft_r2c','fftwf_plan_many_dft_r2c','fftwf_plan_many_dft_c2r']
    assert all(tag in symbols for tag in names)
    data.update(seed=seed,compiler=check(['g++','--version'],p,env).splitlines()[0],symbols=names,
        cores=sorted(os.sched_getaffinity(0)),sha=hashlib.sha256(src.read_bytes()).hexdigest())
    with (p/'result.json').open('x')as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
