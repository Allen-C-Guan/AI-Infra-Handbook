"""One local process. The halo case uses its own fresh process group."""
from world import *
import events,trajectory,cost,cut,device_ops
def run(folder,dev,seed):
    devname='npu:0'if dev else 'cpu'
    t.set_num_threads(1)
    info=dict(torch=t.__version__,commit=t.version.git_version,device=devname,threads=t.get_num_threads(),
              cpus=sorted(os.sched_getaffinity(0)),platform=os.uname().machine)
    if dev:
        import torch_npu
        t.npu.set_device(0);t.npu.matmul.allow_hf32=False
        assert '950DT'in t.npu.get_device_name(0)
        info.update(ext=torch_npu.__version__,revision=torch_npu.version.git_version,
                    chip=t.npu.get_device_name(0),hf32=t.npu.matmul.allow_hf32,
                    physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')[0]))
    def emit(k,v):
        save(folder/(('device_'if dev else '')+k+'.json'),dict(seed=seed,meta=info,data=v))
        print(k,flush=True)
    emit('events',events.run(devname,seed))
    emit('trajectory',trajectory.checks(devname,seed))
    emit('cut',cut.run(devname))
    emit('cost',cost.run(devname,seed))
    if dev:emit('trace',device_ops.trace(folder/'profile'))
    else:
        import solver
        emit('solver',solver.run())
if __name__=='__main__':run(Path(sys.argv[1]),'--npu'in sys.argv,int(sys.argv[2]))
