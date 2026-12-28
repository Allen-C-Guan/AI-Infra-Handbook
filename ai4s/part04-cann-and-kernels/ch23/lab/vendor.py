"""Use actual 2.9 descriptors and linked symbols. Only --verify in C++ touches a GPU."""
from clocks import Path,os,sys,sha,save
import subprocess as sp
import json
def main(folder):
    p=Path(folder).resolve();p.mkdir()
    src=Path(__file__).resolve().with_name('tensor.cpp')
    cu,ct,cc,bl=[Path(os.environ[k]).resolve()for k in ['CUDA_ROOT','CUTENSOR_ROOT','CCCL_INCLUDE','BLAS_ROOT']]
    cmd=['g++','-std=c++17','-O3',str(src),*['-I'+str(d)for d in [cu/'include',ct/'include',cc]],
         *['-L'+str(d/'lib')for d in [cu,ct,bl]],'-l:libcutensor.so.2','-l:libcublasLt.so.13','-l:libcudart.so.13','-o','tensor']
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=':'.join([*(str(x/'lib') for x in (ct,cu,bl)),env.get('LD_LIBRARY_PATH','')])
    def execute(args):return sp.check_output(args,cwd=p,env=env,text=True)
    execute(cmd)
    symbols=execute(['nm','-D','tensor'])
    names=['cutensorCreateTensorDescriptor','cutensorCreateContractionTrinary','cutensorContractTrinary',
           'cutensorPlanGetAttribute','cutensorCreatePlan','cutensorHandleResizePlanCache','cutensorEstimateWorkspaceSize']
    assert all(n in symbols for n in names)
    r=json.loads(execute(['./tensor']))
    assert not r['gpu']
    save(p/'result.json',dict(r,sha=sha(src.read_bytes()),symbols=names,compiler=execute(['g++','--version']).splitlines()[0]))
if __name__=='__main__':main(sys.argv[1])
