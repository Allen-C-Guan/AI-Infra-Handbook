"""Exact binary grid + arbitrary-length tail + sentinels. Compile with common/advanced/compile.sh."""
from pathlib import Path
import sys,json,hashlib,struct
from action_map import ROOT,Engine,reference,LIB
P=ROOT/'results/advanced/L38.json'
FIXTURES=[0,1,7,8,9,55,56,57,255,256,257,1023,1024,1025,16383,16384,16385,49159,50176,100003]
def grid(n):return [(((i*197+11)%1025)-512)/256 for i in range(n)]
def digest(b):return hashlib.sha256(b).hexdigest()
def source():return digest((ROOT/'experiments/advanced/action.asc').read_bytes())
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    engine=Engine()
    cases=[]
    for n in FIXTURES:
        a=grid(n)
        x=torch.tensor(a,device='npu',dtype=torch.float32)
        guard=torch.full((n+128,),-1337.,device='npu')
        y=guard[64:64+n]
        if n:
            launch=engine.bind(x,y)
            torch.npu.synchronize()
            launch()
            torch.npu.synchronize()
        else:
            y,used=engine.evaluate(x)
            assert not used
        expected=reference(x)
        got=y.cpu()
        assert torch.equal(got,expected.cpu()),(n,got,expected.cpu())
        assert torch.equal(x.cpu(),torch.tensor(a))
        ok=(guard[:64]==-1337.).all().item() and (guard[64+n:]==-1337.).all().item()
        assert ok
        cases.append(dict(n=n,sha=digest(got.numpy().tobytes()),guard=ok,grid=min(16,(n+1023)//1024)))
    rejected=[]
    z=torch.arange(16,device='npu',dtype=torch.float32)
    for label,x in [('offset',z[1:]),('transpose',z.view(4,4).t()),('bf16',z.bfloat16()),('grad',z.clone().requires_grad_())]:
        y,used=engine.evaluate(x)
        assert not used and torch.equal(y,reference(x))
        rejected.append(label)
    for label,args in [('alias',(z,z)),('tile',(z,z.clone(),13))]:
        try:engine.bind(*args)
        except ValueError:rejected.append(label)
        else:raise AssertionError(label)
    demo=torch.tensor([-2.,-1.,0.,0.5,1.,2.],device='npu')
    d,used=engine.evaluate(demo)
    assert used
    return dict(device=torch.npu.get_device_name(0),source=source(),binary=digest(LIB.read_bytes()),
                demo=d.cpu().tolist(),cases=cases,rejected=rejected)
def check(d):
    assert d['source']==source() and d['demo']==[-.25,-.25,.125,.3125,.5,.5]
    assert d['rejected']==['offset','transpose','bf16','grad','alias','tile']
    assert [r['n'] for r in d['cases']]==FIXTURES
    for r in d['cases']:
        n=r['n']
        ref=[min(.5,max(-.25,v*.375+.125)) for v in grid(n)]
        assert digest(struct.pack('<%df'%n,*ref))==r['sha'] and r['guard']
        blocks=min(16,(n+1023)//1024)
        spans=sorted((s,min(n,s+1024)) for i in range(blocks) for s in range(i*1024,n,blocks*1024))
        end=0
        for start,stop in spans:assert start==end and stop>start;end=stop
        assert end==n and r['grid']==blocks
    print(d['device'],len(d['cases']),sum(FIXTURES),d['rejected'],d['demo'])
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
