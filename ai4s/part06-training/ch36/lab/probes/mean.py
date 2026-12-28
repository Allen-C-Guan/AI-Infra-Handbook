"""Do higher-precision statistics help when the two inputs are exact?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from world import *
def one(dev,dtype,u,mode):
    x=t.tensor([32.,32+u],device=dev,dtype=dtype)
    v=x.float() if mode=='all'else x
    mean=v.mean()
    delta=v.float()-mean.float() if mode=='variance'else v-mean
    var=delta.square().mean()
    y=(delta*t.rsqrt(var+.0001)).to(dtype)
    return dict(x=x.tolist(),mean=mean.item(),var=var.item(),y=y.float().tolist(),type=kind(y.dtype))
def run(dev):
    delta={'half':1/32,'bf16':1/4}
    z={k:{m:one(dev,types[k],v,m)for m in ('low','variance','all')}for k,v in delta.items()}
    for k,v in delta.items():
        a=z[k]
        assert a['low']['x']==a['all']['x']==[32.,32+v]
        assert a['low']['mean']==a['variance']['mean']==32. and a['all']['mean']==32+v/2
        assert a['low']['var']==a['variance']['var']==2*a['all']['var']==v*v/2
    return z
if __name__=='__main__':save(sys.argv[1],dict(source=sha(Path(__file__).read_bytes()),data=run(select('--npu'in sys.argv))))
