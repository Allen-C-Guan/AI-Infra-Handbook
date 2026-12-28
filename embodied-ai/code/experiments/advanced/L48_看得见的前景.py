"""A small CPU renderer for testing order and capacity. Linear RGB, pixel centers on integers."""
from pathlib import Path
import sys,json,math,random,statistics,time
P=Path(__file__).resolve().parents[2]/'results/advanced/L48.json'
H,W=32,48
BG=(.18,.18,.18)
def scene(dense):
    rng=random.Random(3148)
    items=[]
    for i in range(160):
        x,y=[(a-1)/2+rng.uniform(-3,3) if dense else rng.uniform(4,a-5) for a in (W,H)]
        z=1.+(i%37)/50.
        color=(.8,.1,.2) if i%3==0 else (.05,.7,.88)
        items.append((z,i,x,y,.58,color))
    rng.shuffle(items)
    return items
def render(src,tile,limit=0,epsilon=0,sort=True):
    bins={}
    for obj in src:
        z,i,x,y,base,col=obj
        if not .05<z<3.:continue
        for v in range(max(0,math.floor(y-4)//tile),min((H-1)//tile,math.ceil(y+4)//tile)+1):
            for u in range(max(0,math.floor(x-4)//tile),min((W-1)//tile,math.ceil(x+4)//tile)+1):
                bins.setdefault((v,u),[]).append(obj)
    sizes=[len(t) for t in bins.values()]
    if sort:
        for a in bins.values():a.sort(key=lambda row:(row[0],row[1]))
    if limit:
        bins={k:a[:limit] for k,a in bins.items()}
    pixels=[]
    checked=0
    blended=0
    hot=0
    for v in range(H):
        for u in range(W):
            acc=[0.,0.,0.]
            T=1.
            front=-1
            visits=0
            for z,i,x,y,base,col in bins.get((v//tile,u//tile),()):
                checked+=1
                r2=(x-u)**2+(y-v)**2
                if r2>16:continue
                a=base*math.exp(-r2/4.5)
                if front<0 and a>=.12:front=i
                for k in range(3):acc[k]+=T*a*col[k]
                T*=1.-a
                visits+=1
                blended+=1
                if T<=epsilon:break
            hot=max(hot,visits)
            pixels.append((tuple(x+T*b for x,b in zip(acc,BG)),front))
    return pixels,dict(references=sum(sizes),max_tile=max(sizes),over=sum(s>limit for s in sizes) if limit else 0,
        tested=checked,composited=blended,max_pixel=hot)
def stats(dense,label):
    cases=dict(t4=(4,),t8=(8,),t16=(16,),early=(8,0,.02),cap=(8,32),unordered=(8,0,0,False))
    src=scene(dense)
    target=render(src,8)[0]
    if not label:
        assert render(list(reversed(src)),8)[0]==target
    d={}
    for key,kw in cases.items():
        pixels,row=render(src,*kw)
        err=[abs(a-b) for (v,_),(w,_) in zip(pixels,target) for a,b in zip(v,w)]
        row.update(mae=sum(err)/len(err),max_abs=max(err),front=sum(i!=j for (_,i),(_,j) in zip(pixels,target)))
        d[key]=row
    if label:
        rng=random.Random(3148)
        order=list(cases)
        for i in range(5):
            rng.shuffle(order)
            for key in order:
                t=time.perf_counter_ns()
                render(src,*cases[key])
                d[key].setdefault('ms',[]).append((time.perf_counter_ns()-t)/1e6)
    return d
def merge(a,b):
    c,t=a
    x,y=b
    return ([v+t*w for v,w in zip(c,x)],t*y)
def check(d):
    a=([.6,0,0],.4)
    b=([0,0,.5],.5)
    c=([.125,.125,.125],.75)
    assert merge(merge(a,b),c)==merge(a,merge(b,c)) or all(abs(x-y)<1.e-12 for x,y in zip(merge(merge(a,b),c)[0],merge(a,merge(b,c))[0]))
    assert merge(a,b)!=merge(b,a)
    for crowded in [0,1]:
        proof=stats(crowded,False)
        for key,row in d[crowded].items():
            for col,v in proof[key].items():assert math.isclose(row[col],v,abs_tol=1e-12)
            if key.startswith('t'):assert row['max_abs']==row['front']==0
            if key=='early':assert row['max_abs']<=.02+1e-12
            print(crowded,key,*(round(row[x],6) for x in ('references','max_tile','over','tested','composited','max_pixel','mae','max_abs','front')),round(statistics.median(row['ms']),3))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else [stats(k,True) for k in (0,1)]
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
