from capture import *
if __name__=='__main__':
    dev='cpu';t.set_num_threads(1)
    info=dict(torch=t.__version__,git=t.version.git_version,cpus=sorted(os.sched_getaffinity(0)),threads=t.get_num_threads())
    if '--npu'in sys.argv:
        import torch_npu as ext
        t.npu.set_device(0);dev='npu:0';t.npu.matmul.allow_hf32=False
        info.update(physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')[0]),
             ext=ext.__version__,revision=ext.version.git_version,name=t.npu.get_device_name(0),hf32=t.npu.matmul.allow_hf32)
        if '950DT' not in info['name']:raise ValueError(info['name'])
    save(sys.argv[1],dict(seed=int(sys.argv[2]),environment=info,cases=bench(dev,int(sys.argv[2]))))
