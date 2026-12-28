"""Controlled coordinate examples plus warm PNG decoding. This is not video seek timing."""
from pathlib import Path
import sys,json,time,random,math,statistics
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L44-grid.json'
def linear(a,n,corners=False):
    def sample(i):return a[max(0,min(len(a)-1,i))]
    out=[]
    for i in range(n):
        x=(i*(len(a)-1)/(n-1) if corners else (i+.5)*len(a)/n-.5)
        j=math.floor(x)
        out.append((j+1-x)*sample(j)+(x-j)*sample(j+1))
    return out
def run():
    import torch
    from PIL import Image
    from torch.nn import functional as F
    sig=[0.,1.]*9
    v=torch.tensor(sig).view(1,1,1,-1).expand(1,1,3,-1).contiguous()
    y=[F.interpolate(v,(1,6),mode='bilinear',align_corners=False,antialias=b).flatten().tolist() for b in [False,True]]
    def decode(i):
        ims=[]
        for j in (0,1):
            with Image.open(ROOT/f'fixtures/control/{j}-{i}.png') as f:ims.append(f.convert('RGB').tobytes())
        return sum(map(len,ims))
    idx=[0,55,104,134]
    for i in idx:decode(i)
    times=[]
    rng=random.Random(31440)
    for _ in range(9):
        order=idx*5
        rng.shuffle(order)
        t=time.perf_counter_ns()
        for i in order:assert decode(i)==2*3*256*256
        times.append((time.perf_counter_ns()-t)/20000)
    return dict(torch=str(torch.__version__),line=[linear([0.,40.,100.],6,b) for b in (False,True)],down=y,us=times)
def check(d):
    assert d['line']==[linear([0.,40.,100.],6,b) for b in (False,True)]
    assert d['down'][0]==linear([0.,1.]*9,6)
    assert all(abs(x-.5)<.1 for x in d['down'][1])
    print(d['line'],d['down'],statistics.median(d['us']))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
