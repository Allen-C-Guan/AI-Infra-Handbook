"""Check logical spectrum bytes, the backing storage and a truly independent copy."""
from ring import *
from clocks import stamp,serial

def experiment(root,dev,wait,seed):
    rows={}
    for n in (8,128,512):
        h=sample(n,128,1)[2]
        z=fft(h.to(dev))
        u=z.contiguous()
        c=z.clone(memory_format=t.contiguous_format)
        wait()
        assert t.equal(c.cpu(),z.cpu())and t.equal(z.cpu(),u.cpu())
        err=delta(z,fft(h.double()))
        assert err<2.e-5
        rows[str(n)]=dict(views=[stamp(v)for v in (z,u,c)],
             same=[q.data_ptr()==z.data_ptr()for q in (u,c)],error=err)
    return dict(records=rows)
if __name__=='__main__':serial(experiment)
