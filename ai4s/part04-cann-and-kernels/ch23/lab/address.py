"""Compare a view, the first materialization and an output with an actual downstream contract."""
from execution import *
from backend import measure_alloc

def aliases(x,y):
    return x.untyped_storage().data_ptr()==y.untyped_storage().data_ptr()
def one(dims,device,wait,seed):
    q=make(dims,'row');ref=reference(q)
    u=move(q,device);z=move(make(dims,'inter'),device)
    x,a,w=z;b,k,i,r,o=dims
    jobs={'permute':lambda:x.transpose(1,2),'input_flat':lambda:u[0].reshape(b*k,i),
          'inter_flat':lambda:x.reshape(b*k,i),'expand':lambda:a.unsqueeze(0).expand(b,-1,-1),
          'copy':lambda:x.contiguous()}
    rows={}
    for name,job in jobs.items():
        out=job();wait()
        parent=a if name=='expand'else u[0]if name=='input_flat'else x
        rows[name]=dict(result=stamp(out),same=aliases(parent,out))
    more={}
    for name,fn in [('L',forced_left),('R',forced_right),('flat',flat_left),('batch',batch_left)]:
        out=fn(*z);diff(out,ref[0])
        row=out.contiguous();kfirst=out.permute(2,0,1).contiguous()
        more[name]=dict(result=stamp(out),row_same=aliases(out,row),obk_same=aliases(out,kfirst))
        jobs[name]=lambda f=fn:f(*z)
        jobs['row_'+name]=lambda f=fn:f(*z).contiguous()
        jobs['obk_'+name]=lambda f=fn:f(*z).permute(2,0,1).contiguous()
    assert len(jobs)==17 and rows.keys()<=jobs.keys()
    times=timing(jobs,wait,seed,31)
    if device=='cpu':
        memory={n:cpu_trace(fn) for n,fn in jobs.items()}
    else:
        memory={n:measure_alloc(fn,wait)for n,fn in jobs.items()}
    return dict(inputs=[params(u),params(z)],views=rows,outputs=more,times=times,memory=memory),jobs
def main(root,dev,wait,seed):
    cases={};log={}
    for j,(label,s)in enumerate([('main',principal),('thin',thin)]):
        a,jobs=one(s,dev,wait,seed+j)
        cases[label]=a
        log.update({label+'_'+k:fn for k,fn in jobs.items()})
    return dict(cases=cases,events=profile(log,root/'trace',3,seed) if dev!='cpu' else None)
if __name__=='__main__':serial(main)
