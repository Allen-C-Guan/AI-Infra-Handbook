"""One physical trajectory. Generated omissions are never attributed to NOAA."""
import hashlib,json,zlib,base64,sys,random,datetime
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def load(f):return json.loads(Path(f).read_text())
def save(f,q):
    with Path(f).open('x')as out:json.dump(q,out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def digest(data):return hashlib.sha256(data).hexdigest()
def hash_array(a):return digest(np.ascontiguousarray(a).tobytes())
def physical():
    d=load(root/'air.json')
    assert d['shape']==[96,24,48] and d['origin']=='hours since 1800-01-01' and d['calendar']=='standard'
    assert d['unit']=='degK' and d['factor']==.01
    assert d['hours']==list(range(1867128,1867128+96*6,6))
    assert d['lat']==[75-2.5*i for i in range(24)] and d['lon']==[200+2.5*j for j in range(48)]
    raw=zlib.decompress(base64.b64decode(d['i16le'],validate=True))
    assert digest(raw)==d['raw_sha256']=='23446c55997712794998681b203fc16da60582dca700a866b3575377a5d8fca5'
    a=np.frombuffer(raw,dtype='<i2').reshape(d['shape'])
    return (a.astype('float64')*d['factor']).astype('<f4'),d
A,META=physical()
T,Y,X=np.indices(A.shape)
valid=(7*T+5*Y+3*X)%37!=0
valid[10,8:11,12:15]=False
valid[14,16:24,36:48]=False
area=np.broadcast_to(np.cos(np.deg2rad(META['lat']))[None,:,None],A.shape)
bands={'train':(0,64),'validation':(64,80),'test':(80,96)}
def moments(a,m):
    data=a[m].astype('float64')
    return [int(data.size),float(data.mean()),float(data.std())]
COUNT,MU,SD=moments(A[:64],valid[:64])

def pair_table(last=10,step=1,allowed=None,fixed=None):
    if fixed is not None:return [(fixed,fixed+k*step)for k in range(1,last+1)]
    return [(i*step,j*step)for i in range(last+1)for j in range(i,last+1)
            if allowed is None or j-i in allowed]

def iso(t):
    return (datetime.datetime(1800,1,1)+datetime.timedelta(hours=META['hours'][t])).isoformat()
def box(k):
    t,y,x=k
    if not (0<=t<=92 and 0<=y<=16 and 0<=x<=36):raise IndexError(k)
    return (slice(t,t+4),slice(y,y+8),slice(x,x+12))
def identity(k):
    t,y,x=k
    return f'air/ncep01/{t:02}/{y:02}/{x:02}/s1-h1'
def keys(split='train',drop=True):
    start,end=bands[split]
    for t in range(start,end-3):
        for y in range(0,24,8):
            for x in range(0,48,12):
                k=(t,y,x)
                if not drop or valid[box(k)][-1].any():yield k
def describe(k):
    t,y,x=k
    m=valid[box(k)]
    return dict(key=identity(k),index=list(k),times=list(map(iso,range(t,t+4))),
        variable='air',level='sigma 0.995',unit='K',lat=META['lat'][y:y+8],lon=META['lon'][x:x+12],
        history_valid=int(m[:-1].sum()),count=int(m[-1].sum()),
        group=y//8,mass=float(area[box(k)][-1][m[-1]].sum()),lead_hours=6)
def prepare(a,k):
    # Plane order is 3 masked inputs, their 3 masks, target and loss weights.
    assert a.shape==(4,8,12)and a.dtype==np.float32
    selection=box(k)
    m=valid[selection]
    out=np.empty((8,8,12),dtype=np.float32)
    z=(a-np.float32(MU))/np.float32(SD)
    out[:3]=np.where(m[:3],z[:3],0.)
    out[3:6]=m[:3]
    out[6]=np.where(m[3],z[3],0.)
    out[7]=area[selection][-1]*m[3]
    return out
def reference(k):return prepare(A[box(k)],k)
def manifest(seed):
    a=list(keys());random.Random(seed).shuffle(a)
    return a
def token(k):return list(map(int,k))
def main():
    pairs=pair_table()
    assert len(pairs)==66
    catalog={k:[describe(q)for q in keys(k)]for k in bands}
    split={q:sorted({u for r in keys(q)for u in range(r[0],r[0]+4)}) for q in bands}
    assert not set(split['train'])&set(split['validation'])
    t=pair_table(10,2,[1,3])
    assert len(t)==18 and (0,6)in t
    assert len(catalog['train'])==731 and len(catalog['test'])==156
    # A chronological split of start indices alone leaks three observations.
    train=set(range(64+3));hold=set(range(64,80+3))
    a=list(keys('train',False))
    def zone(k):return k[1]<16 and k[2]<24
    region=[q for q in a if zone(q)]
    mask=np.zeros_like(valid)
    for k in region:mask[box(k)]=True
    z=mask&valid
    assert not np.any(z[:,16:]) and not np.any(z[:,:,24:])
    sample=(7,7,11)
    return dict(pairs=pairs,allowed=t,fixed=pair_table(10,fixed=0),
         nominal=77840*len(pairs),counts={g:[len(list(keys(g,False))),len(k)]for g,k in catalog.items()},
         dropped=[token(k)for k in a if not valid[box(k)][3].any()],
         overlap=sorted(train&hold),split=split,stats=[COUNT,MU,SD],leak=moments(A,valid),
         region_stats=moments(A,z),catalog=catalog,example=describe(sample),
         bytes=A.nbytes,first=A[box(sample)][:,0,0].tolist(),sha=hash_array(A),mask=hash_array(valid))
if __name__=='__main__':save(sys.argv[1],main())
