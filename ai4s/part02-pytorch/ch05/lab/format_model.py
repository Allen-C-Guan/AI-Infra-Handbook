"""Count slots with the pinned FP16 shape helper. No claims about actual device layout."""
import torch,json,sys
from pathlib import Path

def trial(m,n):
    x=torch.arange(m*n,dtype=torch.float16).view(m,n)
    a,b=(m+15)//16,(n+15)//16
    pad=torch.nn.functional.pad(x,(0,16*b-n,0,16*a-m))
    # Example blocking transform. The helper only establishes extents.
    block=pad.view(a,16,b,16).permute(2,0,1,3).contiguous()
    assert block.shape==(b,a,16,16)
    restore=block.permute(1,2,0,3).reshape(a*16,b*16)[:m,:n]
    assert torch.equal(x,restore)
    return dict(logical=list(x.shape),block=list(block.shape),
                x_bytes=x.untyped_storage().nbytes(),model_bytes=block.untyped_storage().nbytes(),
                extra_elements=block.numel()-m*n)
if __name__=='__main__':
    data=[trial(m,n)for m,n in [(16,32),(17,31),(17,33),(32,31)]]
    with Path(sys.argv[1]).open('x')as f:json.dump(data,f,indent=1)
    print(data)
