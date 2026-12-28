"""Optional. Execute only the pinned GradientsAutoDiff module on synthetic FP64 inputs."""
import hashlib,sys,json,types
from pathlib import Path
import torch as t
def main(src,out):
    raw=src.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    if sha!='0fa4e618de265ec19d1ed2621da3c42cf39f66d99d31b7aa271089de18e9182d':
        raise ValueError('check the source revision')
    m=types.ModuleType('isolated_gradients')
    m.__file__=str(src)
    exec(compile(raw,str(src),'exec'),m.__dict__)
    def case(coupled):
        x=t.tensor([[1.],[2.],[4.],[8.]],dtype=t.float64,requires_grad=True)
        def f(q):return q**3+q.mean()**2 if coupled else q**3
        inp={'coordinates':x,'u':f(x)}
        result=[m.GradientsAutoDiff('u',1,k)(inp)['u'+'__x'*k].flatten() for k in (1,2)]
        ids=t.arange(len(x))
        def flat(v):return f(v)
        diag=t.func.jacrev(flat)(x.detach().flatten())[ids,ids]
        twice=t.func.jacrev(t.func.jacrev(flat))(x.detach().flatten())[ids,ids,ids]
        assert t.equal(diag,result[0])!=coupled and t.equal(twice,result[1])!=coupled
        return dict(module=[r.tolist()for r in result],diagonal=[diag.tolist(),twice.tolist()])
    data=dict(file=sha,torch=t.__version__,local=case(False),mean=case(True))
    with out.open('x')as f:json.dump(data,f,indent=1)
    print(data['mean'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
