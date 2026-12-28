"""Reconstruct the logical tensor addresses and two SM90 work assignments on CPU."""
import json,sys,math,hashlib
from pathlib import Path
import numpy as np

counts=[64,31,21,13,7,3,1,0]
def save(name,obj):
    with Path(name).open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
def load(path):return json.loads(Path(path).read_text())
def owner(d=counts):
    ptr=np.cumsum([0]+d).astype(np.int32)
    s=(np.arange(sum(d),dtype=np.int32)*13+1)%64
    w=((np.arange(len(s))%7-3)/8).astype('float32')
    x=((np.arange(64*37).reshape(64,37)%17-8)/16).astype('float32')
    return ptr,s,w,x
def aggregate(ptr,s,w,x):
    y=np.zeros((len(ptr)-1,x.shape[1]),dtype=np.float64)
    # Independent, repeated-index update.
    np.add.at(y,np.repeat(np.arange(len(y)),np.diff(ptr)),w[:,None].astype('float64')*x[s])
    return y
def sectors(addresses):
    assert all(a>=0 and a%4==0 for a in addresses)
    return sorted({a//32 for a in addresses})
def rowbill(row,pitch=37,offset=0):
    if pitch<37 or min(row,offset)<0:raise ValueError()
    a=[4*(offset+pitch*row+c)for c in range(37)]
    u,v=sectors(a[:32]),sectors(a[32:])
    return dict(row=row,pitch=pitch,offset=offset,first=a[0],lanes=a,body=u,tail=v,
        touched=len(set(u+v)),requested=len(u)+len(v))
def plan(groups,d=counts):
    if groups not in [1,4]:raise ValueError()
    visits=[(v+groups-1)//groups for v in d]
    chunks=4//groups
    span=[max(visits[b:b+chunks]) for b in range(0,len(d),chunks)]
    return dict(trips=visits,blocks=(len(d)+chunks-1)//chunks,longest=max(visits),
        block_rounds=span,warps=len(d)*groups,active_warps=sum(min(groups,k)for k in d),
        partial_writes=0 if groups==1 else 4*len(d)*37,
        merge_adds=0 if groups==1 else 4*37*len(d))
def simulate(groups):
    ptr,s,w,x=owner()
    expected=aggregate(ptr,s,w,x)
    n=len(ptr)-1
    partial=np.zeros((n,groups,40),dtype=np.float32)
    partial[:,:,37:]=-999
    covered=np.zeros((len(s),37),dtype=np.int32)
    ledger=[];hist={};tip=0
    for r in range(n):
        for warp in range(groups):
            for e in range(int(ptr[r])+warp,int(ptr[r+1]),groups):
                row=int(s[e])
                a=rowbill(row)
                tag=a['requested'];hist[str(tag)]=hist.get(str(tag),0)+1
                ledger.append([r,warp,e,row,a['first'],4*e])
                for lane in range(32):
                    for c in range(lane,37,32):
                        byte=4*(row*37+c)
                        assert byte==a['lanes'][c] and byte+4<=x.nbytes
                        value=x.reshape(-1)[byte//4]
                        partial[r,warp,c]+=value*w[e]
                        covered[e,c]+=1
                        tip+=1
    assert (covered==1).all()and (partial[:,:,37:]==-999).all()
    y=np.zeros_like(expected,dtype='float32')
    for warp in range(groups):y+=partial[:,warp,:37]
    assert np.array_equal(y,expected)
    return dict(plan=plan(groups),ledger=ledger,covered=tip,sector_hist=hist,
          partial=partial[:,:,:37].tolist(),answer=y.tolist(),sha=hashlib.sha256(y.tobytes()).hexdigest())
def transfer(rows,pitch,packed):
    n=37*rows
    size=8*((n+7)//8)if packed else 40*rows
    dst=[-991]*(rows*pitch);scratch=[-76]*size
    table=[]
    for i in range(rows):
        for j in range(37):
            g=i*pitch+j;u=37*i+j if packed else 40*i+j
            table.append([4*g,4*u])
            scratch[u]=37*i+j+1;dst[g]=scratch[u]
    return dict(rows=rows,pitch=pitch,compact=packed,bytes=table,witness=scratch,dst=dst)
def buffer(tiles,slots,read=3,work=5,write=4):
    # Independent input/output slots. Load and output may overlap if the dependencies permit.
    assert min(tiles,slots,read,work,write)>0
    v=[]
    for k in range(tiles):
        previous=v[k-1] if k else [0]*6
        older=v[k-slots] if k>=slots else [0]*6
        l=max(previous[1],older[3]);a=l+read
        c=max(previous[3],a,older[5]);b=c+work
        o=max(b,previous[5]);end=o+write
        v.append([l,a,c,b,o,end])
    return v
def main(path):
    s=[rowbill(row)for row in range(64)]
    few=sectors([4*37*int(i)for i in owner()[1][:32]])
    a,b=simulate(1),simulate(4)
    assert a['answer']==b['answer'] and len(few)==32
    record=dict(counts=counts,offsets=owner()[0].tolist(),one=a,four=b,addresses=s,
       pitches=[rowbill(i,40)for i in range(8)],columns=few,shifted=rowbill(0,37,1),
       layouts=[transfer(n,p,c)for n,p in [(1,37),(3,37),(3,43),(8,37)]for c in [False,True]],
       buffers={str(i):buffer(5,i)for i in (1,2)})
    save(path,record)
    print('SMALL',a['plan'],b['plan'],a['sector_hist'],flush=True)
if __name__=='__main__':main(sys.argv[1])
