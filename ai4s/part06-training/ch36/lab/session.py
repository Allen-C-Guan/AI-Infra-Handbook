from world import *
import amp,rounding,fields,islands,train,path36
def main(d):
    meta=load(d/'programs.txt')
    use=meta['npu'];seed=meta['seed']
    dev=select(use)
    env=dict(device=dev,torch=t.__version__,commit=t.version.git_version,threads=t.get_num_threads(),machine=os.uname().machine)
    if use:
        import torch_npu as ext
        env.update(ext=ext.__version__,revision=ext.version.git_version,card=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']),
            chip=t.npu.get_device_name(0),hf32=t.npu.matmul.allow_hf32,cube=str(t.npu.matmul.cube_math_type))
    def write(k,v):
        save(d/(('device_'if use else '')+k+'.json'),dict(meta=env,seed=seed,data=v))
        print(k,flush=True)
    jobs={'rounding':lambda:rounding.run(dev),'amp':lambda:amp.run(dev,seed),'fx':lambda:path36.graph_case(dev,seed),
        'fields':lambda:dict(fields=fields.run(dev),spectral=fields.spectral(dev),force=fields.force(dev)),
        'islands':lambda:islands.run(dev),'train':lambda:train.run(dev,seed),
        'trace':lambda:path36.profile(dev,seed,d/'profile')}
    for k in meta['jobs']:
        if use:assert not t.npu.matmul.allow_hf32
        write(k,jobs[k]())
if __name__=='__main__':main(Path(sys.argv[1]))
