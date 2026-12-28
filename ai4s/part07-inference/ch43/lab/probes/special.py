"""A direct challenger when the arrival gate and the whole schedule are known."""
from pathlib import Path
import os,sys,random,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from trials import *
def programmed(dev,work):
    table={k:(r,r.initial,r.origin(k),0)for r in work for k in r.keys()}
    a,b,c=table
    tape=[[a,b],[c,a],[b,a],[b,a],[b]]
    times={};frames={}
    for tick,batch in enumerate(tape):
        if tick==1:arrival=now()
        draws={k:noise(table[k][0],k,table[k][3]+1)for k in batch}
        x=t.tensor([(*table[k][1],*draws[k])for k in batch],dtype=t.float32)
        tmp=x[:,:,None].expand(-1,-1,1024).contiguous().to(dev)
        out=transition(tmp,.5).cpu()[:,:,0].tolist()
        for k,values in zip(batch,out):
            r,old,h,i=table[k]
            assert tick>=r.arrival and i<r.frames
            tag=f'{k.name}/{i+1}'
            h=digest([h,i+1,*draws[k],*values])
            frames[tag]=dict(draw=list(draws[k]),history=h,values=values,output=values[:1],clock=float(i+1))
            table[k]=r,values,h,i+1
            times[tag]=now()
    return now(),frames,times,{'B':arrival},tape

def run(dev,seed):
    work=jobs(seed);expected=independent(work)
    rng=random.Random(seed);keys=['loop','tape','step'];samples=[]
    port=Weather(dev)
    for i in range(-3,17):
        row={}
        rng.shuffle(keys)
        for name in keys:
            if name=='step':
                q=sample(dev,work,{'step':port},name,expected)
                row[name]=[q['first'],q['short'],q['last']]
            else:
                fn=loop if name=='loop'else programmed
                a=now()
                end,frames,times,admit,_=fn(dev,work)
                assert frames==expected
                row[name]=[(min(times.values())-a)/1000,(times['B0/1']-admit['B'])/1000,(max(times.values())-a)/1000]
        samples.append(row)
    return dict(device=dev,seed=seed,hash=digest(expected),warm=3,rows=samples)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    dev='cpu';t.set_num_threads(1)
    if '--npu'in sys.argv:
        import torch_npu
        assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
        t.npu.set_device(0);dev='npu:0'
        assert '950DT'in t.npu.get_device_name(0)
    with Path(sys.argv[1]).open('x')as f:json.dump([run(dev,n)for n in (431,432,433)],f)
    print('specialized challenger',dev,flush=True)
