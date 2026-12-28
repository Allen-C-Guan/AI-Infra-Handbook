"""Static permutation available on device. Include gather and restore as separate timing scopes."""
from pathlib import Path
from time import perf_counter_ns
import sys,json,statistics,random
P=Path(__file__).resolve().parents[2]/'results/advanced/L40-gmm.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(3190)
    rng=random.Random(3190)
    rows=[]
    for width,mul in [(64,1),(64,16),(256,16)]:
        for lengths in [[32]*16,[2]*15+[482]]:
            sizes=[v*mul for v in lengths]
            g,n,m=len(sizes),sum(sizes),max(sizes)
            group=torch.repeat_interleave(torch.arange(g),torch.tensor(sizes))
            perms=torch.randperm(n)
            lab=group[perms]
            ix=lab.argsort(stable=True)
            un=ix.argsort()
            xx=torch.randint(-1,2,(n,width)).float()
            ww=torch.randint(-1,2,(g,width,width)).float()
            ref=torch.cat([part@ww[i] for i,part in enumerate(xx[ix].split(sizes))])[un]
            ends=torch.tensor(sizes,dtype=torch.int64).cumsum(0).npu()
            xx,ww=xx.bfloat16().npu(),ww.bfloat16().npu()
            pad_i=torch.zeros(g,m,dtype=torch.long)
            rev_i=torch.empty(n,dtype=torch.long)
            start=0
            for i,v in enumerate(sizes):
                pad_i[i,:v]=ix[start:start+v]
                rev_i[ix[start:start+v]]=i*m+torch.arange(v)
                start+=v
            ix,un,pad_i,rev_i=[t.flatten().npu() for t in (ix,un,pad_i,rev_i)]
            def gmm(x):
                return torch_npu.npu_grouped_matmul([x],[ww],group_list=ends,split_item=3,group_type=0,group_list_type=0)[0]
            def padded(x):return torch.bmm(x.view(g,m,width),ww).view(-1,width)
            xg=xx.index_select(0,ix)
            xp=xx.index_select(0,pad_i)
            def bothg():return gmm(xx.index_select(0,ix)).index_select(0,un)
            def bothp():return padded(xx.index_select(0,pad_i)).index_select(0,rev_i)
            choices=[('group',lambda:gmm(xg),un),('pad',lambda:padded(xp),rev_i),
                     ('group_io',bothg,None),('pad_io',bothp,None)]
            def valid(result,idx):
                if idx is not None:result=result.index_select(0,idx)
                assert torch.equal(result.float().cpu(),ref)
            for _,f,idx in choices:
                valid(f(),idx)
                for _ in range(4):f()
            for trial in range(9):
                rng.shuffle(choices)
                for name,f,idx in choices:
                    torch.npu.synchronize()
                    t=perf_counter_ns()
                    for _ in range(24):y=f()
                    torch.npu.synchronize()
                    ns=perf_counter_ns()-t
                    valid(y,idx)
                    rows.append(dict(width=width,sizes=sizes,trial=trial,mode=name,ns=ns,match=True,inner=24))
    return dict(device=torch.npu.get_device_name(0),ext=torch_npu.__version__,rows=rows)
def check(d):
    times={}
    for r in d['rows']:
        lens=r['sizes']
        assert r['match'] and len(lens)==16 and min(lens)>0
        key=(r["width"],sum(lens),max(lens))
        assert sum(lens)<=16*max(lens)
        times.setdefault(key,{}).setdefault(r['mode'],[]).append(r['ns']/1000/r['inner'])
    assert len(times)==6
    for (width,n,m),row in times.items():
        assert len(row)==4 and all(len(v)==9 for v in row.values())
        print(width,n,m,n/(16*m),{k:round(statistics.median(v),3) for k,v in row.items()})
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
