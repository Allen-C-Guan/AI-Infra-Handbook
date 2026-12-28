"""Smoke test of existing device compositions. Never registers CPU code as an accelerator kernel."""
import sys,json,torch as t
from pathlib import Path
import rows
from oracle import wide

def main(spec,route,out):
    ext=None
    if spec.startswith('npu:'):
        import torch_npu
        ext=torch_npu.__version__
    dev=t.device(spec)
    if dev.type not in ('cpu','cuda','npu'):raise ValueError(spec)
    unit=None if dev.type=='cpu'else getattr(t,dev.type)
    if unit:
        if dev.index is None:raise ValueError('specify an allocated device')
        unit.set_device(dev)
    def sync():
        if unit:unit.synchronize()
    def note(**row):
        with out.open('a')as f:print(json.dumps(row),file=f,flush=True)
    with out.open('x'):pass
    q=wide()
    host=t.tensor(q['x'],dtype=t.float32)
    p=t.tensor(q['ptr'])
    rows.checked(host,p)
    ids=rows.owners(p,len(host))
    assert ids.tolist()==q['receiver']
    note(spec=spec,mode=route,torch=t.__version__,extension=ext,
         model=unit.get_device_name(dev.index)if unit else None,stream=str(unit.current_stream())if unit else None)
    x=host.to(dev).requires_grad_()
    g=t.tensor(q['upstream'],dtype=t.float32).to(dev)
    v=t.tensor(q['direction'],dtype=t.float32).to(dev)
    idx=ids.to(dev);ptr=p.to(dev)
    if route=='prepared':fn=lambda:rows.from_ids(x,idx,len(g))
    elif route=='composite':fn=lambda:rows.composite(x,ptr)
    elif route=='native':fn=lambda:rows.native(x,ptr)
    else:raise ValueError('unknown route')
    sync()
    for key in ('y','dx','hvp'):
        note(step=key,stage='enter')
        with t.profiler.record_function('ten/'+route+'/'+key):
            if key=='y':got=fn()
            elif key=='dx':got=t.autograd.grad(fn(),x,g)[0]
            else:
                dx=t.autograd.grad(fn().square().sum()/2,x,create_graph=True)[0]
                got=t.autograd.grad(dx,x,v)[0]
            sync()
        with t.profiler.record_function('verify/'+key):
            cpu=got.detach().cpu()
            ok=cpu.tolist()==q[key]
            note(step=key,stage='result',device=str(got.device),shape=list(cpu.shape),ok=ok)
            if not ok:raise ValueError(key+' mismatch')
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
