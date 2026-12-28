"""Compare upper bounds to observed saved CPU storage; do not use as a device capacity predictor."""
from workload import inputs, trace_request
import torch as t
import sys,statistics,time,json,random
from pathlib import Path

def run():
    m,z=inputs();t.set_num_threads(1)
    cap=256*1024
    options=[12,20,32,37,40,53,54,64,70,71,72,80,160]
    ref_loss,ref_grad,_=trace_request(m,z)
    rows=[]
    for n in options:
        loss,g,log=trace_request(m,z,policy='immediate',chunk=n,observe=True)
        assert log['peak']==8+n*3688
        assert float((loss-ref_loss).abs())<1e-11
        err=float((g-ref_grad).abs().max());assert err<1e-11
        rows.append(dict(width=n,blocks=len(z.split(n)),peak=log['peak'],within=log['peak']<=cap,
                         writes=log['nonparam_requests'],max_grad_error=err,ms=[]))
    gen=random.Random(707)
    for j in range(14):
        for r in gen.sample(rows,len(rows)):
            tic=time.perf_counter_ns()
            for _ in range(3):trace_request(m,z,policy='immediate',chunk=r['width'])
            if j>=3:r['ms'].append((time.perf_counter_ns()-tic)/3e6)
    for r in rows:
        r['quartiles']=statistics.quantiles(r['ms'],n=4,method='inclusive')
        print(r['width'],r['blocks'],r['peak'],[round(v,4)for v in r['quartiles']])
    return dict(cap=cap,options=rows)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=1))
