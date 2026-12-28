"""Synthetic independent-body normal rows on Ascend. Compare a pair of products Jv and J^T f."""
import sys,time,random,statistics,json,math
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'results/advanced/L47-paths.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    rng=random.Random(3187)
    torch.manual_seed(3147)
    sizes=[(128,16,8),(128,16,32),(128,64,64),(128,128,256),(128,256,512)]
    rows=[]
    for b,n,c in sizes:
        a=torch.randint(n,(b,c))
        u=(a+torch.randint(1,n,(b,c)))%n
        axis=torch.nn.functional.one_hot(torch.randint(3,(b,c)),num_classes=3).float()
        arm=torch.randint(-1,2,(b,c,3)).float()
        def block(ndx):
            point=arm-ndx[...,None]*axis
            return torch.cat((axis,torch.linalg.cross(point,axis)),dim=-1)
        coeff=torch.stack((-block(a),block(u)),dim=2)
        j=torch.stack((a,u),2)
        v=torch.randint(-1,2,(b,n,6)).float()
        lam=torch.randint(-1,2,(b,c)).float()
        sorted_j=j+torch.arange(b)[:,None,None]*n
        q=sorted_j.flatten()
        refa=(v.reshape(-1,6)[q].view(b,c,2,6)*coeff).sum((2,3))
        refb=torch.zeros((b*n,6)).index_add_(0,q,(lam[:,:,None,None]*coeff).view(-1,6)).view_as(v)
        assert (refa*lam).sum()==(v*refb).sum()
        indices=(j[...,None]*6+torch.arange(6)).view(b,c,12)
        vf=v.npu()
        lf=lam.npu()
        blocks=coeff.npu()
        ij=indices.npu()
        take=q.npu()
        def materialize():
            full=torch.zeros((b,c,n*6),device='npu')
            return full.scatter_(2,ij,blocks.view(b,c,12))
        M=materialize()
        def dense(A):
            return (A@vf.view(b,-1,1)).squeeze(2),(A.transpose(1,2)@lf[...,None]).view(b,n,6)
        def sparse():
            data=vf.view(-1,6).index_select(0,take).view_as(blocks)
            out1=(data*blocks).sum((2,3))
            contrib=(lf[:,:,None,None]*blocks).view(-1,6)
            out2=torch.zeros_like(vf).view(-1,6).index_add_(0,take,contrib).view_as(vf)
            return out1,out2
        options=[('dense',lambda:dense(M)),('rebuild',lambda:dense(materialize())),('sparse',sparse)]
        rec={}
        for name,f in options:
            for _ in range(3):f()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            mem=torch.npu.memory_allocated()
            y,z=f()
            torch.npu.synchronize()
            extra=torch.npu.max_memory_allocated()-mem
            e=max((y.cpu()-refa).abs().max().item(),(z.cpu()-refb).abs().max().item())
            print(n,c,name,e,flush=True)
            assert e==0
            del y,z
            rec[name]=dict(peak=extra,err=e,us=[])
        for _ in range(7):
            rng.shuffle(options)
            for name,f in options:
                torch.npu.synchronize()
                start=time.perf_counter_ns()
                for i in range(10):f()
                torch.npu.synchronize()
                rec[name]['us'].append((time.perf_counter_ns()-start)/10000)
        rows.append(dict(shape=[b,n,c],fixed=M.numel()*4,parts=rec))
    return dict(device=torch.npu.get_device_name(0),rows=rows)
def check(d):
    for row in d['rows']:
        b,n,c=row['shape']
        assert row['fixed']==b*c*n*24
        print(n,c,row['fixed']/2**20, {k:(round(statistics.median(v['us']),3),round(v['peak']/2**20,3)) for k,v in row['parts'].items()})
        assert all(v['err']==0 and len(v['us'])==7 for v in row['parts'].values())
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
