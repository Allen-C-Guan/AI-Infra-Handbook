"""Use the installed PyTorch ABI; keep the custom kernels beside the bridge."""
import sys,os,subprocess as sp,importlib.util as iu,sysconfig
from pathlib import Path
import torch as t

def link(root,fan=False,graph=False):
    d=Path(root).resolve()
    base='fan_bridge' if fan else 'ge_bridge' if graph else 'bridge'
    target=d/(base+'.so')
    if target.exists():raise FileExistsError(target)
    headers=[Path(iu.find_spec(name).submodule_search_locations[0])for name in ('torch','torch_npu')]
    a,b=headers
    home=Path(os.environ['ASCEND_HOME_PATH'])
    cmd=['g++','-shared','-fPIC','-std=c++17','-O2','-Wl,-z,defs','-Wl,-rpath,$ORIGIN',
        '-D_GLIBCXX_USE_CXX11_ABI='+str(int(t._C._GLIBCXX_USE_CXX11_ABI)),
        *['-I'+str(r)for r in [a/'include',a/'include/torch/csrc/api/include',b/'include',home/'include',sysconfig.get_paths()['include']]],
        str(Path(__file__).with_name(base+'.cpp').resolve()),'-o',str(target),
        '-L'+str(a/'lib'),'-L'+str(b/'lib'),'-L'+str(d),'-l:fan-3510.so'if fan else'-l:dav-3510.so','-ltorch_npu','-ltorch_cpu','-ltorch','-lc10']
    sp.run(cmd,check=True,cwd=d)
if __name__=='__main__':link(sys.argv[1],'--fan'in sys.argv,'--ge'in sys.argv)
