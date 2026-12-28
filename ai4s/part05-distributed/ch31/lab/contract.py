"""Offline or control-group review of four local schedules. Lists are indexed by group rank."""
from pathlib import Path
from copy import deepcopy
import json
def save(p,q):
    with Path(p).open('x')as f:json.dump(q,f,indent=1,allow_nan=False)
def transpose(m):return [list(v)for v in zip(*m,strict=True)]

routes={
 'block':[[4]*4 for _ in range(4)],
 'halo':[[16 if (i+1)%4==j else 0 for j in range(4)]for i in range(4)],
 'quiet':[[0,0,16,0],[0,0,16,0],[16,0,0,0],[0,0,0,16]],
 'skew':[[0,0,16,0],[0,0,16,0],[16,0,0,0],[0,0,16,0]],
 'ragged':[[4,9,3,0],[2,4,10,0],[5,3,4,4],[0,0,12,4]],
 'single':[[0,0,16,0],[0,0,16,0],[16,0,0,0],[0,0,0,0]]}
def table(m,scale=1):
    n=len(m)
    assert all(len(row)==n and all(v>=0 for v in row)for row in m)
    recv=transpose(m)
    out=[sum(x)-x[i] for i,x in enumerate(m)]
    inc=[sum(x)-x[i] for i,x in enumerate(recv)]
    return dict(send=m,recv=recv,out=out,inc=inc,sent=sum(out),peak=max(inc),
        quiet=[i for i in range(n)if not out[i] and not inc[i]],
        wire_demand=sum(out)*scale,slots=n*max(map(max,m)),
        padded_remote=n*(n-1)*max(map(max,m))*scale)
def prepare(m):
    return [[dict(step=9,group=[0,1,2,3],op='sum',name=name,shape=[16],dtype='fp32',active=True)
        for name in ('a','b')]+[dict(step=9,group=[0,1,2,3],op='shuffle',name='exchange',
         dtype='fp32',active=True,send=m[i].copy(),recv=transpose(m)[i])]for i in range(4)]
def verify(rows):
    def reject(t,r,key,need,got):return dict(call=t,rank=r,key=key,expected=need,actual=got)
    if len(rows)!=4:return reject(0,None,'world',4,len(rows))
    for j in range(max(map(len,rows))):
        for i,row in enumerate(rows):
            if j>=len(row):return reject(j,i,'presence',True,False)
        now=[r[j]for r in rows]
        for key in ('group','step','name','op','dtype','active'):
            expected=[0,1,2,3] if key=='group'else True if key=='active'else now[0][key]
            for i,z in enumerate(now):
                if z[key]!=expected:return reject(j,i,key,expected,z[key])
        if now[0]['op']=='sum':
            for i,z in enumerate(now):
                if z['shape']!=now[0]['shape']:return reject(j,i,'shape',now[0]['shape'],z['shape'])
        elif now[0]['op']=='shuffle':
            for i,z in enumerate(now):
                for k in ('send','recv'):
                    if len(z[k])!=4 or any(type(q)!=int or q<0 for q in z[k]):
                        return reject(j,i,k,'four nonnegative integers',z[k])
            for i,u in enumerate(now):
                for h,v in enumerate(now):
                    if u['send'][h]!=v['recv'][i]:
                        return reject(j,h,f'recv[{i}]',u['send'][h],v['recv'][i])
        else:return reject(j,0,'op','sum or shuffle',now[0]['op'])
    return None

def variations():
    rows=prepare(routes['single'])
    for k in ('normal','field','type','length','shape','skip','op','step','group','two'):
        z=deepcopy(rows)
        if k in ('field','two'):z[1][0],z[1][1]=z[1][1],z[1][0]
        if k=='type':z[2][0]['dtype']='bf16'
        if k in ('length','two'):z[2][2]['recv'][0]=15
        if k=='shape':z[3][1]['shape']=[4,4]
        if k=='skip':z[3].pop()
        if k=='op':z[2][1]['op']='shuffle'
        if k=='step':z[2][1]['step']=10
        if k=='group':z[1][0]['group']=[0,2,1,3]
        yield k,z

def answer(m,x):
    result=[]
    for j in range(4):
        out=[]
        for i,row in enumerate(m):
            start=sum(row[:j])
            out.extend(x[i][start:start+row[j]])
        result.append(out)
    return result

def basic():
    x=[[100*(i+1)+j for j in range(16)]for i in range(4)]
    full=list(map(sum,zip(*x)))
    return dict(x=x,full=full,plans={k:table(m,4) for k,m in routes.items()},
        expected={k:answer(m,x)for k,m in routes.items()},reject={k:verify(v)for k,v in variations()})
if __name__=='__main__':
    import sys
    save(sys.argv[1],basic())
