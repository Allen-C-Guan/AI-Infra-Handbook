"""Independent process repeats; add a sorted native comparison with the same planning costs."""
import sys,os,subprocess,json,random,statistics,time
from pathlib import Path

def child():
    import torch
    from compare import frames,reference,table,add,segmented
    torch.set_num_threads(1)
    repeat={}
    with torch.inference_mode():
        for k in ('static','changing'):
            base,group=frames(k)
            gold=[reference(base,i,s).float()for i,s in group]
            def run(name):
                cached=None;ys=[]
                for dst,s in group:
                    if name=='native':
                        ys.append(add(base,dst,s))
                        continue
                    if k=='changing' or cached is None:
                        order,lens=table(dst,len(base))
                        cached=order,lens
                        if name=='ordered':rows=dst.index_select(0,order)
                    if name=='ordered':y=add(base,rows,s.index_select(0,order))
                    else:y=segmented(base,s,cached)
                    ys.append(y)
                return ys
            names=['native','ordered','segment']
            raw={n:[]for n in names}
            first={}
            for n in names:
                a=time.perf_counter_ns()
                y=run(n)
                first[n]=(time.perf_counter_ns()-a)/1000
                for obs,expect in zip(y,gold):assert torch.equal(obs,expect)
                for _ in range(5):run(n)
            rng=random.Random(475);order_log=[]
            for i in range(15):
                rnd=rng.sample(names,len(names));order_log.append(rnd)
                for n in rnd:
                    t=time.perf_counter_ns()
                    for _ in range(3):run(n)
                    raw[n].append((time.perf_counter_ns()-t)/3000)
            repeat[k]=dict(first=first,fixed_call_order=order_log,raw=raw,
                medians={n:statistics.median(vals) for n,vals in raw.items()},
                delta=statistics.median([a-b for a,b in zip(raw['native'],raw['segment'])]))
    print(json.dumps(repeat))

if __name__=='__main__':
    if sys.argv[1]=='child':child()
    else:
        data=[]
        for _ in range(5):
            info=json.loads(subprocess.check_output([sys.executable,__file__,'child']))
            print({k:round(v['delta'],1)for k,v in info.items()},flush=True)
            data.append(info)
        with Path(sys.argv[1]).open('x')as f:json.dump(data,f,indent=1)
