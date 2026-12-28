"""Minimal local software and build inventory. No host names, unrelated devices or process lists."""
from direct import *
import platform,importlib.util,subprocess as sp

def version(path):
    return {s.split('=',1)[0]:s.split('=',1)[1]for s in Path(path).read_text().splitlines()
            if '='in s and s.lower().startswith(('version=','package_version=','innerversion='))}
def inventory(root,dev,wait,seed):
    assert dev!='cpu'
    from ops import load_bridge
    artifact=Path(sys.argv[3]).resolve()
    sdk=Path(os.environ['ASCEND_HOME_PATH'])
    package=Path(importlib.util.find_spec('torch_npu').submodule_search_locations[0])
    manifest=snapshot(artifact)
    def hashes(base,names):
        return {v:sha((base/v).read_bytes())for v in names}
    sources=hashes(Path(__file__).parent,['receive.cpp','relay.cpp','bridge.cpp','twin_main.h','fan_bridge.cpp','ge_bridge.cpp',
          'CMakeLists.txt','build.sh','link.py','fan.sh','ops.py','plan.py'])
    libs=hashes(artifact,['bridge.so','ge_bridge.so','fan_bridge.so','fan-2201.so','fan-3510.so'])
    npu=hashes(package,['npu/streams.py','npu/graphs.py','dynamo/torchair/npu_fx_compiler.py',
        'dynamo/torchair/_ge_concrete_graph/custom_op_codegen_python.py',
        'dynamo/torchair/_ge_concrete_graph/custom_op_codegen_cpp.py',
        'dynamo/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py'])
    probe=load_bridge(artifact)
    ctrl=Path('/usr/local/Ascend/driver/version.info')
    return dict(build=manifest,libs=libs,src=sources,installed=npu,python=platform.python_version(),abi=t._C._GLIBCXX_USE_CXX11_ABI,
                sdk=version(sdk/'aarch64-linux/ascend_toolkit_install.info'),ops=version(sdk/'aarch64-linux/ascend_ops_install.info'),
                driver=version(ctrl)if ctrl.is_file()else None,processor=platform.machine(),
                stream_queue=os.environ.get('TASK_QUEUE_ENABLE','unset'),hf32=t.npu.matmul.allow_hf32,
                compiler=sp.check_output(['cmake','--version'],text=True).splitlines()[0],bridge=probe)
if __name__=='__main__':serial(inventory)
