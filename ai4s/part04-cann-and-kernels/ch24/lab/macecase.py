"""Isolated MACE 0.3.17 fixture, run with that distribution's e3nn 0.4.4."""
from clocks import *
t.set_default_dtype(t.float64)
from mace import modules
from mace.modules import wrapper_ops as wrap
from e3nn import o3
import e3nn
import importlib.metadata as im

def molecule():
    pos=t.tensor([[0.,0.,0.],[1.,.2,.3],[.3,1.1,.2],[-.2,.1,1.4],[1.7,1.2,.8]])
    ids=t.arange(len(pos),dtype=t.int64)
    i,j=t.where(ids[None,:]!=ids[:,None])
    return dict(positions=pos,edge_index=t.stack((i,j)),node_attrs=t.eye(2)[[0,1,0,1,0]],
                batch=ids*0,cell=t.eye(3)*10,shifts=t.zeros(len(i),3),ptr=t.tensor([0,len(ids)]))

def model(variant):
    t.manual_seed(194)
    cfg=None
    if variant!='base':
        cfg=wrap.CuEquivarianceConfig(enabled=True,layout='mul_ir',group='O3_e3nn',
               optimize_fctp=variant=='skip',optimize_channelwise=variant in ('edge','fusion'),
               conv_fusion=variant=='fusion')
    cls=modules.interaction_classes['RealAgnosticResidualInteractionBlock']
    return modules.MACE(r_max=4.5,num_bessel=4,num_polynomial_cutoff=5,max_ell=1,
        interaction_cls=cls,interaction_cls_first=cls,num_interactions=2,num_elements=2,
        hidden_irreps=o3.Irreps('8x0e + 8x1o'),MLP_irreps=o3.Irreps('8x0e'),
        gate=t.nn.functional.silu,atomic_energies=np.zeros(2),avg_num_neighbors=4.,
        atomic_numbers=[1,6],correlation=2,radial_type='bessel',radial_MLP=[8,8],
        cueq_config=cfg,use_reduced_cg=False).double()

def evaluate(m,data,action):
    inp={**data,'positions':data['positions'].detach().clone()}
    with t.set_grad_enabled(action!='energy'):
        out=m(inp,training=action=='train',compute_force=action!='energy')
        vals=[out['energy']]
        if action!='energy':vals.append(out['forces'])
        if action=='train':
            loss=vals[1].square().sum()/2
            grads=t.autograd.grad(loss,tuple(m.parameters()),allow_unused=True)
            vals.extend(z.reshape(-1) if z is not None else None for z in grads)
    return vals

def compare(ys,ref):
    assert [v is None for v in ys]==[v is None for v in ref]
    return [None if a is None else diff(a,b,2e-7,2e-7) for a,b in zip(ys,ref,strict=True)]
def hook_case(m,data):
    log=[]
    def keep(name):
        def f(mod,inputs,out):
            meta=lambda z:stamp(z) if isinstance(z,t.Tensor)else str(type(z))
            log.append(dict(name=name,kind=mod.__class__.__module__+'.'+mod.__class__.__name__,
                args=[meta(z)for z in inputs],result=meta(out),
                weight=list(mod.weight.shape)if isinstance(getattr(mod,'weight',None),t.Tensor)else None,
                methods=sorted(set([s.method for s in mod.modules() if isinstance(getattr(s,'method',None),str)]))))
        return f
    hs=[v.register_forward_hook(keep(k))for k,v in m.named_modules()
        if k.endswith(('conv_tp','skip_tp','conv_tp_weights','spherical_harmonics','radial_embedding'))]
    try:evaluate(m,data,'force')
    finally:
        for h in hs:h.remove()
    return log

def main(root,dev,wait,seed):
    assert dev=='cpu' and e3nn.__version__=='0.4.4' and wrap.CUET_AVAILABLE
    spec={k:im.version(k)for k in ['e3nn','mace-torch','cuequivariance','cuequivariance-torch']}
    data=molecule();base=model('base')
    params=dict(base.named_parameters())
    pool={'base':base};rejected={}
    for k in ('skip','edge','fusion'):
        try:m=model(k)
        except RuntimeError as e:
            if k!='fusion' or 'uniform_1d' not in str(e):raise
            rejected[k]=str(e)[:450];continue
        assert list(dict(m.named_parameters()))==list(params)
        with t.no_grad():
            for name,x in m.named_parameters():x.copy_(params[name].reshape(x.shape))
        pool[k]=m
    for m in pool.values():m.eval()
    ref=evaluate(base,data,'train')
    # Perturb a single coordinate; check a change in parameter through both force evaluations.
    offset=t.zeros_like(data['positions']);offset[1,2]=1
    h=1e-5
    def shift(v):
        return evaluate(base,{**data,'positions':data['positions']+offset*v},'energy')[0].item()
    d=-(shift(h)-shift(-h))/(2*h);f=ref[1][1,2].item()
    assert abs(d-f)<1e-7
    # Choose the largest force-loss derivative, not a parameter absent from the graph.
    largest,name,j=max((float(v.abs().max()),k,int(v.abs().argmax())) for k,v in zip(params,ref[2:])if v is not None)
    var=params[name];old=var.detach().clone()
    def tweak(sign):
        with t.no_grad():
            change=t.zeros_like(old).contiguous();change.view(-1)[j]=h*sign;var.copy_(old+change)
        return float(evaluate(base,data,'force')[1].square().sum()*.5)
    try:finite=(tweak(1)-tweak(-1))/(2*h)
    finally:
        with t.no_grad():var.copy_(old)
    g=ref[2+list(params).index(name)][j].item();assert abs(finite-g)<1e-6
    angles=t.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    mirror=t.diag(t.tensor([-1.,1.,1.]))
    obs={}
    for k,m in pool.items():
        a=obs[k]=dict(events=hook_case(m,data),shapes=[list(x.shape) for x in m.parameters()],
            values=compare(evaluate(m,data,'train'),ref),tests={})
        for tag,mat in [('turn',angles),('mirror',mirror)]:
            rotated={**data,'positions':data['positions']@mat.T+1.0}
            a['tests'][tag]=compare(evaluate(m,rotated,'train'),[ref[0],ref[1]@mat.T,*ref[2:]])
        p=t.tensor([2,4,0,3,1])
        new=dict(data,positions=data['positions'][p],node_attrs=data['node_attrs'][p],edge_index=t.argsort(p)[data['edge_index']])
        a['tests']['relabel']=compare(evaluate(m,new,'train'),[ref[0],ref[1][p],*ref[2:]])
    clocks={k:timing({tag:lambda m=m:evaluate(m,data,k)for tag,m in pool.items()},wait,seed+j,17)
            for j,k in enumerate(('energy','force','train'))}
    return dict(versions=spec,inputs={k:v.tolist()for k,v in data.items()},params=list(params),
        energy=ref[0].item(),force=ref[1].tolist(),slope=[d,f],parameter=[name,j,finite,g],
        cases=obs,rejected=rejected,times=clocks)
if __name__=='__main__':serial(main)
