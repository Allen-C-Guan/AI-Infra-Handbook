"""Real dual MP4 seeks. Toy integer visual features, not the PNG model scores of L62."""
from pathlib import Path
import json,sys,hashlib,time,statistics,random
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L64.json'
def jobs():
    items=[(i,500+i,128 if i%3==0 else 256) for i in range(64)]
    random.Random(3164).shuffle(items)
    return items
def order(which):
    items=jobs()
    step=16 if which=='bounded' else 64
    for j in range(0,64,step):
        group=items[j:j+step]
        yield sorted(group,key=lambda x:x[1]) if which!='direct' else group
def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def run():
    sys.path.insert(0,str(ROOT/'experiments'))
    from series import VFILES,Track
    import cv2,numpy as np
    def process(which):
        decodes=batches=peak=0
        opened=time.perf_counter_ns()
        tracks=[Track(f) for f in VFILES]
        spans=[0,0,0]
        result={}
        for block in order(which):
            waiting=[]
            for i,t,size in block:
                tick=time.perf_counter_ns()
                pair=[a.read(t) for a in tracks]
                decodes+=sum(x[1] for x in pair)
                spans[0]+=time.perf_counter_ns()-tick
                tick=time.perf_counter_ns()
                item=np.stack([cv2.resize(x[0],(size,size),interpolation=cv2.INTER_AREA) for x in pair])
                waiting.append((i,t,size,item))
                spans[1]+=time.perf_counter_ns()-tick
            peak=max(peak,sum(a[3].nbytes for a in waiting))
            tick=time.perf_counter_ns()
            if which in ['batch','bounded']:waiting.sort(key=lambda x:x[2])
            while waiting:
                m=1
                if which in ['batch','bounded']:
                    while m<8 and m<len(waiting) and waiting[m][2]==waiting[0][2]:m+=1
                sub=waiting[:m]
                del waiting[:m]
                x=np.stack([row[3] for row in sub])
                total=x.sum(axis=(2,3),dtype=np.uint64)
                for j,(i,t,size,im) in enumerate(sub):
                    result[i]=dict(id=i,pts=t,size=size,counts=total[j].tolist(),pixels=hashlib.sha256(im.tobytes()).hexdigest())
                batches+=1
            spans[2]+=time.perf_counter_ns()-tick
        for a in tracks:a.close()
        deliver=[result[i] for i,t,k in jobs()]
        return dict(name=which,decoded=decodes,batches=batches,waiting=peak,ms=(time.perf_counter_ns()-opened)/1e6,
                    stages=[t/1e6 for t in spans],hash=digest(deliver)),deliver
    ref,rows=process('batch')
    series=[]
    rng=random.Random(31464)
    for _ in range(5):
        names=['direct','sorted','batch','bounded']
        rng.shuffle(names)
        for name in names:
            r,found=process(name)
            assert found==rows
            series.append(r)
    return dict(reference=rows,data=series)
def check(d):
    assert [(r['id'],r['pts'],r['size']) for r in d['reference']]==jobs()
    for label in ['direct','sorted','batch','bounded']:
        sub=[r for r in d['data'] if r['name']==label]
        assert len(sub)==5 and all(r['hash']==digest(d['reference']) for r in sub)
        indices=[j[1] for block in order(label) for j in block]
        assert sorted(indices)==list(range(500,564))
        print(label,sub[0]['decoded'],sub[0]['batches'],round(sub[0]['waiting']/2**20,3),
              round(statistics.median(r['ms'] for r in sub),3),
              *[round(statistics.median(r['stages'][k] for r in sub),3) for k in range(3)])
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
