"""Compile and link only. The default command does not open a CUDA device."""
from pathlib import Path
import sys,os,json,hashlib,subprocess as sp,re
def main(folder):
    root=Path(folder).resolve();root.mkdir()
    src=Path(__file__).resolve().with_name('descriptor.cpp')
    a=Path(os.environ['CUDA_ROOT']).resolve();b=Path(os.environ['SPARSE_ROOT']).resolve()
    cc=Path(os.environ['CCCL_INCLUDE']).resolve()
    cmd=['g++','-O2','-std=c++17',str(src),'-I'+str(a/'include'),'-I'+str(b/'include'),'-I'+str(cc),
         '-L'+str(a/'lib'),'-L'+str(b/'lib'),'-l:libcusparse.so.12','-l:libcudart.so.13','-o','descriptor']
    sp.run(cmd,cwd=root,check=True)
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']=':'.join((str(a/'lib'),str(b/'lib'),env.get('LD_LIBRARY_PATH','')))
    def output(cmd):return sp.check_output(cmd,cwd=root,text=True,env=env)
    v=output(['./descriptor'])
    deps=output(['readelf','-d','descriptor'])
    names=re.findall(r'Shared library: \[(.*?)\]',deps)
    data=output(['nm','-D','descriptor'])
    symbols=sorted(set(re.findall(r'\b(cusparse\w+)',data)))
    assert {'cusparseCreateCsr','cusparseSpMM_preprocess','cusparseSpMM_bufferSize','cusparseSpMM'}<=set(symbols)
    assert all(v in names for v in ('libcudart.so.13','libcusparse.so.12'))
    record=dict(report=v.strip(),compiler=output(['g++','--version']).splitlines()[0],
        dependencies=names,symbols=symbols,executed_cuda=False,
        sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in (src,root/'descriptor',b/'include/cusparse.h')})
    print(record['report'],symbols)
    with (root/'cuda.json').open('x')as f:json.dump(record,f,indent=1)
if __name__=='__main__':main(sys.argv[1])
