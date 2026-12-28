"""Recreate every per-block observation with chapter 7's unchanged code."""
from pathlib import Path
import json,sys,torch
from baseline7 import inputs,trace_request
def main(dest):
    torch.set_num_threads(1)
    data={}
    for k in ('full','immediate','deferred','cut','mean_of_means'):
        m,z=inputs()
        loss,grad,obs=trace_request(m,z,policy=k,chunk=37,observe=True)
        if k=='full':expected=grad
        data[k]=dict(loss=float(loss),relative=float((grad-expected).norm()/expected.norm()),
                     peak=obs['peak'],marks=obs['marks'])
    with dest.open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
