"""Optional CPU experiment. A new shared library is built under the requested destination."""
from pathlib import Path
import sys,json,os,subprocess
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from request import batch,serial
def main(folder):
    torch.set_num_threads(1)
    root=Path(torch.__file__).resolve().parent
    lib=folder/'default.so'
    if lib.exists():raise FileExistsError(lib)
    src=Path(__file__).resolve().with_name('default.cpp')
    args=[os.getenv('CXX','g++'),'-O0','-fPIC','-shared','-std=c++17',
          '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
          '-I'+str(root/'include'),str(src),'-L'+str(root/'lib'),
          '-Wl,-rpath,'+str(root/'lib'),'-ltorch_cpu','-lc10','-o',str(lib)]
    subprocess.run(args,check=True)
    torch.ops.load_library(str(lib))
    data={}
    for label,fn in [('cpu',lambda x,i,s:x.index_add_(0,i,s)),
                     ('default',torch.ops.chapter_six.write.default),
                     ('new',torch.ops.chapter_six.read.default)]:
        x,i,s=batch();old=x.clone();want=serial(x,i,s)
        with torch.no_grad(),profile(activities=[ProfilerActivity.CPU],record_shapes=True,
                experimental_config=torch._C._profiler._ExperimentalConfig(capture_overload_names=True))as p:
            with record_function(label):z=fn(x,i,s)
        ops=[(v.name,v.overload_name,v.cpu_parent.name if v.cpu_parent else None)for v in p.events()]
        assert torch.equal(want,z) and torch.equal(x,old if label=='new'else want)
        data[label]=dict(ops=ops,alias=z.data_ptr()==x.data_ptr(),x=x.tolist(),z=z.tolist())
        print(label,ops)
    with (folder/'compiled.json').open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
