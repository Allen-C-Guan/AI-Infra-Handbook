"""Build a local shared library against the active wheel. Use a fresh directory."""
from pathlib import Path
import sys,os,json,subprocess,hashlib,torch as t
from rows import fake,setup,backward
from testing import checks,exercise,mesh
from bounds import valid_set,invalid_set

def build(root):
    cpp=Path(__file__).resolve().with_name('row_cpu.cpp')
    so=root/'row_cpu.so'
    if so.exists():raise FileExistsError(so)
    tc=Path(t.__file__).resolve().parent
    cxx=os.environ.get('CXX','g++')
    abi=int(t._C._GLIBCXX_USE_CXX11_ABI)
    command=[cxx,'-O2','-std=c++17','-shared','-fPIC',f'-D_GLIBCXX_USE_CXX11_ABI={abi}',
        '-I'+str(tc/'include'),str(cpp),'-L'+str(tc/'lib'),'-Wl,-rpath,'+str(tc/'lib'),
        '-ltorch_cpu','-lc10','-o',str(so)]
    subprocess.run(command,check=True)
    return dict(compiler=subprocess.check_output([cxx,'--version'],text=True).splitlines()[0],
             cpp=hashlib.sha256(cpp.read_bytes()).hexdigest(),abi=abi,flags=command[1:6])
def load(so):
    t.ops.load_library(str(so.resolve()))
    op=t.ops.rowcpu.reduce.default
    t.library.register_fake(op,fake)
    t.library.register_autograd(op,backward,setup_context=setup)
    return op
def main(root):
    root.mkdir();t.set_num_threads(1);t.manual_seed(1026)
    data=build(root)
    op=load(root/'row_cpu.so')
    data.update(torch=t.__version__,schema=str(op._schema),
       accepted=valid_set(op),rejected=list(invalid_set(op)),checks=checks(op,True),exercise=exercise(op),
       mesh=mesh(op),cpu=t._C._dispatch_has_kernel_for_dispatch_key('rowcpu::reduce','CPU'))
    with (root/'cpp.json').open('x')as f:json.dump(data,f,indent=1)
    print(data['compiler'],data['checks'],data['exercise']['hessian'])
if __name__=='__main__':main(Path(sys.argv[1]))
