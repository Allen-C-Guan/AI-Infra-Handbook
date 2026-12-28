"""Batched coordinates, invalid depths and derivatives on CPU and NPU. Data from L45_相机看桌面.py."""
import sys,json,gzip,time,hashlib,math,statistics,random
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/'results/advanced'
P=BASE/'L45.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    d=json.loads((BASE/'L45-view.json').read_text())
    raw=gzip.decompress((BASE/'L45-depth.bin.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==d['depth']
    z=torch.frombuffer(bytearray(raw),dtype=torch.float32).view(*d['shape']).double()
    z[:,0,:5]=torch.tensor([0.,-1.,float('nan'),0.01,7.])
    mask=(z>d['near'])&(z<d['far'])&z.isfinite()
    z=torch.where(mask,z,0.)
    h,w=z.shape[1:]
    f=h/(2*math.tan(math.radians(24)))
    v,u=torch.meshgrid(torch.arange(h).double(),torch.arange(w).double(),indexing='ij')
    rays=torch.stack([(u-(w-1)/2)/f,(v-(h-1)/2)/f,torch.ones_like(u)],-1)
    R=torch.tensor([c['R'] for c in d['cams']],dtype=torch.float64)
    t=torch.tensor([c['t'] for c in d['cams']],dtype=torch.float64)
    Rb=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=torch.float64)
    tb=torch.tensor([.3,-.4,.05],dtype=torch.float64)
    p=rays*z[...,None]
    world=p.flatten(1,2)@R.transpose(1,2)+t[:,None]
    back=((world-t[:,None])@R).view_as(p)
    uv=back[mask][:,:2]/back[mask][:,2:]*f+torch.tensor([(w-1)/2,(h-1)/2])
    pix=(uv-torch.stack((u,v),-1).expand(2,-1,-1,-1)[mask]).abs().max().item()
    truth=(world@Rb.t()+tb).masked_fill(~mask.flatten(1)[...,None],0.)
    g=torch.tensor([.125,-.5,.25],dtype=torch.float64)
    true_grad=((g@Rb)@R).view(2,1,1,3).expand_as(p)*mask[...,None]
    true_dz=(true_grad*rays).sum(-1)
    def gradient(dev,ty):
        rr,tt,rrb,ttb,ray,zz,vec=[q.to(device=dev,dtype=ty) for q in (R,t,Rb,tb,rays,z,g)]
        valid=mask.to(dev)
        zz.requires_grad_()
        xyz=ray*zz[...,None]
        mat=rrb@rr
        out=(xyz.flatten(1,2)@mat.transpose(1,2)+(tt@rrb.t()+ttb)[:,None]).masked_fill(~valid.flatten(1)[...,None],0.)
        xyz_grad,z_grad=torch.autograd.grad((out*vec).sum(),(xyz,zz))
        def err(x,y):return (x.detach().cpu().double()-y).abs().max().item()
        return [err(out,truth),err(xyz_grad,true_grad),err(z_grad,true_dz)]
    tests=dict(cpu=gradient('cpu',torch.float64),npu=gradient('npu',torch.float32))
    def timed(rooms):
        x=p.flatten(1,2).repeat(rooms,1,1).float().npu()
        matrix=R.repeat(rooms,1,1).float().npu()
        shift=t.repeat(rooms,1).float().npu()
        base=Rb.float().npu()
        off=tb.float().npu()
        valid=mask.flatten(1).repeat(rooms,1).npu()
        bad=~valid[...,None]
        cloud=x.transpose(1,2).contiguous().transpose(1,2)
        views,n,_=x.shape
        def combine():return base@matrix,shift@base.t()+off
        def finish(y):return y.masked_fill(bad,0.)
        def two():return finish((x@matrix.transpose(1,2)+shift[:,None])@base.t()+off)
        def batch(a=x):
            m,b=combine()
            return finish(a@m.transpose(1,2)+b[:,None])
        def packed():
            m,b=combine()
            a=torch.cat((x,torch.ones_like(x[:,:,:1])),dim=2)
            w=torch.cat((m,b[:,:,None]),2)
            return finish(a@w.transpose(1,2))
        def many(copy):
            m,b=combine()
            mat=m[:,None].expand(-1,n,-1,-1)
            if copy:mat=mat.contiguous()
            return finish((mat@x.unsqueeze(-1)).squeeze(-1)+b[:,None])
        funcs=[('two',two),('per_view',batch),('strided',lambda:batch(cloud)),('homogeneous',packed),
               ('broadcast',lambda:many(False)),('repeat',lambda:many(True))]
        rec={}
        target=truth.repeat(rooms,1,1)
        for key,call in funcs:
            for _ in range(4):call()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            start=torch.npu.memory_allocated()
            y=call()
            torch.npu.synchronize()
            extra=torch.npu.max_memory_allocated()-start
            y=y.cpu().double()
            e=(y-target).abs().max().item()
            assert e<2e-5 and y[~valid.cpu()].abs().max()==0
            rec[key]=dict(peak=extra,err=e,us=[])
        rng=random.Random(3145)
        for _ in range(7):
            rng.shuffle(funcs)
            for key,call in funcs:
                torch.npu.synchronize()
                begin=time.perf_counter_ns()
                for j in range(8):call()
                torch.npu.synchronize()
                rec[key]['us'].append((time.perf_counter_ns()-begin)/8000)
        return dict(rooms=rooms,points=views*n,stride=list(cloud.stride()),parts=rec)
    return dict(device=torch.npu.get_device_name(0),hash=d['depth'],invalid=(~mask).sum().item(),pixel_error=pix,grad=tests,
                cases=[timed(k) for k in [1,16]])
def check(d):
    assert d['hash']==json.loads((BASE/'L45-view.json').read_text())['depth']
    assert d['invalid']==10 and d['pixel_error']<1e-10
    print(d['grad'],d['pixel_error'])
    assert max(d['grad']['cpu'])<1e-12 and max(d['grad']['npu'])<2e-5
    for c in d['cases']:
        assert c['points']==c['rooms']*2*192*256
        for k,item in c['parts'].items():
            assert item['peak']>0 and item['err']<2e-5 and len(item['us'])==7
            print(c['rooms'],k,round(statistics.median(item['us']),3),round(item['peak']/2**20,3),item['err'])
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
