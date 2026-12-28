"""Fresh processes for a zero-active-point diagnostic. An error in one engine cannot spill into another."""
from pathlib import Path
import sys,subprocess,os,json
def local(fn_name,mode,path):
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(path.parent/(mode+'-'+fn_name+'-cache'))
    from points import point,masked,gathered
    import torch as t
    from sample import VALID,batch,oracle,write
    from capture import describe,Backend
    def padded(x,p,ptr):
        active=ptr[1:]>ptr[:-1]
        ids=active.nonzero().flatten()
        selected=x.index_select(0,ids)
        # One independent finite point, outside the loss and denominator.
        finite=t.cat((selected,x.new_zeros(1)))
        values=t.vmap(point,in_dims=(0,None))(finite,p)
        count=active.sum()
        return count>0,values[:-1].square().sum()/count.clamp(min=1)
    def expanded(x,p,ptr):
        active=ptr[1:]>ptr[:-1]
        z=x.index_select(0,active.nonzero().flatten())
        r=p[0]*(6*z+z**3)+p[1]*z
        count=active.sum()
        return count>0,r.square().sum()/count.clamp(min=1)
    fn={'expanded':expanded,'padded':padded,'gathered':gathered}[fn_name]
    obs=Backend(mode)
    entry=t.compile(fn,backend=obs,fullgraph=True,dynamic=False) if mode!='eager' else fn
    out={}
    for key in ('empty','tail','zero','one','last'):
        args=batch(key);oracle(*args)
        x=t.tensor([-1.,0.,1.,2.])
        p=t.tensor([.5,2.],requires_grad=True)
        obs.request=key
        try:
            ok,loss=entry(x,p,args[-1])
            row=dict(accepted=bool(ok))
            if row['accepted']:row.update(loss=loss.item(),grad=t.autograd.grad(loss,p)[0].tolist())
            out[key]=row
        except Exception as e:
            out[key]=dict(error=describe(e))
            break
    write(path,dict(outputs=out,graphs=len(obs.graphs),calls=len(obs.executions)))
def launch(root,lower):
    root.mkdir()
    rows={}
    for impl in ['gathered','expanded','padded']:
        rows[impl]={}
        for mode in ['eager','capture']+(['inductor']if lower else []):
            f=root/(impl+'-'+mode+'.json')
            with f.with_suffix('.log').open('x')as trace:
                subprocess.run([sys.executable,__file__,str(f),impl,mode],stdout=trace,stderr=subprocess.STDOUT,check=True)
            row=rows[impl][mode]=json.loads(f.read_text())
            print(impl,mode,row['outputs']['empty'],len(row['outputs']),flush=True)
    with (root/'result.json').open('x')as f:json.dump(rows,f,indent=1)
if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    if len(sys.argv)==4:local(sys.argv[2],sys.argv[3],path)
    else:launch(path,'--lower' in sys.argv)
