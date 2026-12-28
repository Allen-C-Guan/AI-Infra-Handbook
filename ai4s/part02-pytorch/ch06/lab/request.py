"""A common gather-update contract. Run on CPU by default."""
import torch

def batch(dtype=torch.float32):
    x=torch.tensor([[1,2],[3,4],[10,20],[7,11],[8,9]],dtype=dtype)
    i=torch.tensor([2,2,3,3],dtype=torch.int64)
    s=torch.tensor([[6,1],[0,-3],[2,4],[-5,3]],dtype=dtype)
    return x,i,s

def upstream(dtype=torch.float32):
    return torch.tensor([[1,2],[3,-4],[5,-2],[-3,7],[9,6]],dtype=dtype)

def serial(x,i,s,alpha=1):
    # Python integer reference for these exact, integral test values.
    rows=x.tolist()
    for k,j in enumerate(i.tolist()):
        for c,v in enumerate(s[k].tolist()):rows[j][c]+=alpha*v
    return torch.tensor(rows,dtype=x.dtype)
