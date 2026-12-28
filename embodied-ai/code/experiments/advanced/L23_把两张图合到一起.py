"""One in-process message round trip. Time host packing, queueing, input assembly, model and return separately."""
import json,sys,random,struct,math
from time import perf_counter_ns as clock
from statistics import median
from pathlib import Path
from L23_两间房的服务 import Request, Service
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L23-service.json'
sys.path.insert(0,str(ROOT/'experiments'))

def measure():
    import torch,torch_npu,numpy as np
    from smol import build,inputs,OBS_LANGUAGE_TOKENS as words,OBS_LANGUAGE_ATTENTION_MASK as mask
    net=build('npu:0')
    ref=[inputs(net,'cpu',n) for n in (55,90)]
    images=['observation.images.camera1','observation.images.camera2']
    state='observation.state'
    # Immutable envelope for this fixed schema only. Two CHW arrays, 8 floats, 48 int64 IDs and 48 mask bytes.
    cpu=[{k:((v*255).round().byte() if k in images else v).contiguous().numpy() for k,v in r.items()} for r in ref]
    length=3*256*256
    def serialize(i):return b''.join(cpu[i][k].tobytes() for k in [*images,state,words,mask])
    def decode(buf):
        assert len(buf)==length*2+32+384+48
        d={k:np.frombuffer(buf,np.uint8,length,i*length).reshape(3,256,256) for i,k in enumerate(images)}
        d[state]=np.frombuffer(buf,np.float32,8,2*length)
        d[words]=np.frombuffer(buf,np.int64,48,2*length+32)
        d[mask]=np.frombuffer(buf,np.bool_,48,2*length+416)
        return d
    def noise(seed):
        return torch.randn((50,32),generator=torch.Generator(device='cpu').manual_seed(seed))
    def prepare(batch):
        arr=[decode(q.payload) for q in batch]
        x={k:torch.from_numpy(np.stack([r[k] for r in arr])) for k in arr[0]}
        for key in images:x[key]=x[key].float()/255.
        return {k:v.to('npu:0') for k,v in x.items()},torch.stack([noise(q.seed) for q in batch]).to('npu:0')
    def predict(x,z):
        return net.predict_action_chunk(x,noise=z)
    def cycle(order):
        service=Service()
        start=clock()
        entered=[]
        for i in order:
            service.reset(i)
            q=Request(i,0,0,7,140+i,2**63-1,serialize(i))
            service.submit(q,clock())
            entered.append(clock())
        batch=service.take(2,clock())
        dispatch=clock()
        x,z=prepare(batch)
        torch.npu.synchronize()
        ready=clock()
        pred=predict(x,z)
        torch.npu.synchronize()
        done=clock()
        out=pred.float().cpu().numpy()
        replies=[(r.key,r.version,out[j].tobytes()) for j,r in enumerate(batch)]
        service.receive(batch,list(reversed(replies)),clock())
        result={r.room:np.frombuffer(service.apply(r.key,clock()),dtype=np.float32).reshape(50,7) for r in batch}
        stop=clock()
        return result,dict(total=stop-start,submit=dispatch-start,prepare=ready-dispatch,model=done-ready,
                          collect=stop-done,first_wait=dispatch-entered[0],last_wait=dispatch-entered[-1])
    with torch.inference_mode():
        direct=[]
        checks=[]
        for i in (0,1):
            item=Request(i,0,0,7,140+i,2**63-1,serialize(i))
            x,z=prepare([item])
            assert x.keys()==ref[i].keys()
            checks.append(all(torch.equal(v.cpu(),ref[i][k]) for k,v in x.items()))
            direct.append(predict({k:v.to('npu:0') for k,v in ref[i].items()},z).cpu().numpy()[0])
        alt={k:v.to('npu:0') for k,v in ref[0].items()}
        l,r=images
        alt[l],alt[r]=alt[r],alt[l]
        swapped=predict(alt,noise(140)[None].to('npu:0')).cpu().numpy()[0]
        candidates=dict(one=[0],other=[1],two=[0,1],reverse=[1,0])
        for order in candidates.values():
            for _ in range(3):cycle(order)
        timings={k:[] for k in candidates}
        errs={k:[] for k in candidates}
        rng=random.Random(301)
        for trial in range(11):
            options=list(candidates)
            rng.shuffle(options)
            for k in options:
                actual,t=cycle(candidates[k])
                timings[k].append(t)
                errs[k].append(max(float(np.abs(y-direct[i]).max()) for i,y in actual.items()))
        return dict(device=torch.npu.get_device_name(0),frames=[55,90],seed=[140,141],payload=len(serialize(0)),
          exact_input=checks,one_vs_other=float(np.abs(direct[0]-direct[1]).max()),
          swapped_mae=float(np.abs(direct[0]-swapped).mean()),swapped_max=float(np.abs(direct[0]-swapped).max()),
          max_abs=errs,unit='ns',samples=timings)

def audit(data):
    assert data['payload']==393680 and all(data['exact_input']) and data['swapped_max']>0
    print('input',data['payload'],data['swapped_mae'],data['swapped_max'],data['one_vs_other'])
    serial=[a['total']+b['total'] for a,b in zip(data['samples']['one'],data['samples']['other'],strict=True)]
    assert len(serial)==11
    print('sum of single windows',min(serial)/1e6,median(serial)/1e6,max(serial)/1e6)
    for k,rows in data['samples'].items():
        assert len(rows)==11
        for r in rows:
            assert r['total']==sum(r[x] for x in ['submit','prepare','model','collect'])
            assert r['submit']>=r['first_wait']>=r['last_wait']>=0
        worst=max(data['max_abs'][k])
        assert math.isfinite(worst) and worst<data['one_vs_other']
        print(k,{t:round(median(s[t] for s in rows)/1e6,6) for t in rows[0]},'error',worst)

if __name__=='__main__':
    frozen='--records' in sys.argv
    data=json.loads(OUT.read_text()) if frozen else measure()
    audit(data)
    if not frozen:OUT.write_text(json.dumps(data,indent=2)+'\n')
