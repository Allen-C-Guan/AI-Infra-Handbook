"""Check every local frequency and spatial value against full-domain results."""
from redistribute import *
import numpy as np
from exchange import inputs

def compare(x,base,limit=2e-4):
    v=x.detach().cpu()
    assert v.shape==base.shape and t.isfinite(v).all()
    delta=(v-base).abs()
    maxabs=float(delta.max());scale=float(t.linalg.vector_norm(base))
    relative=float(t.linalg.vector_norm(delta)/scale) if scale else None
    assert t.all(delta<=limit+limit*base.abs()),(base.shape,maxabs,relative)
    return dict(error=maxabs,relative=relative,shape=list(v.shape),digest=stamp(v)['sha'])

def check(team,dev,shape,mode,sample):
    a=t.from_numpy(inputs(shape,sample)).float().unsqueeze(0)
    scheme=Recipe(team,shape,mode=mode)
    local=scheme.spatial(a)
    inp=local.to(dev)
    got=scheme.forward(inp)
    ref=t.view_as_real(t.fft.rfftn(a,dim=(-3,-2,-1)))
    expected=scheme.spectrum(ref)
    out=scheme.inverse(got)
    dc=got.detach().cpu()[0,:,0,0].tolist()
    z=t.fft.rfft(inp)
    layer=got.clone()
    # Keep global ky=0, not the first local ky on every rank.
    if scheme.box[1].start==0:layer[:,:,1:]=0
    else:layer[:]=0
    target=scheme.spatial(a.mean(2,keepdim=True).expand_as(a))
    mean=compare(scheme.inverse(layer),target)
    bad=got.clone();bad[:,:,1:]=0
    wrong=float((scheme.inverse(bad).cpu()-target).abs().max())
    return dict(log=scheme.itinerary(),line=dc,check=compare(got,expected),back=compare(out,local),
        consumer=mean,bad=wrong,rfft=dict(stride=z.stride(),shape=list(z.shape),
            storage=z.untyped_storage().nbytes(),logical=z.numel()*z.element_size()))
def run(i,n,dev,p,seed,sync):
    t0=Teams(i);cases={}
    for shape in [(4,6,8),(4,6,7),(4,6,9),(5,7,12)]:
        for mode in ('pencil','pad','slab'):
            if mode=='slab' and shape[0]%4:continue
            for sample in ('impulse','mixed'):
                tag='x'.join(map(str,shape))+'/'+mode+'/'+sample
                cases[tag]=check(t0,dev,shape,mode,sample)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
