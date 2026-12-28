"""Plan within an optimizer step. Never drop an item to fill a bucket."""
from objective import *
import random
lengths=[16,80,24,56,40,96]
edges=[3,5,2,4,1,7]
policies=['fixed','cost','bucket']
def costs(row,kind='pair',limit=None):
    if kind=='edge':
        return dict(use=sum(row),slots=sum(row),width=max(row,default=0))
    w=max(row,default=0) if limit is None else limit
    return dict(use=sum(v*v for v in row),slots=len(row)*w*w,width=w)
def describe(ids,values,limit=None,kind='pair'):
    h=costs([values[i]for i in ids],kind,limit)
    n=h['slots']
    if kind=='pair':
        live=4*n
        scratch=len(ids)*h['width']*(16*4+4+4+1)
    else:
        live=4*16*n
        scratch=2*8*n
    return dict(ids=ids,**h,main=live,other=scratch,padding=n-h['use'])
def pack(values,order,budget,mode,bounds,kind='pair'):
    assert sorted(order)==list(range(len(values)))
    if min(values)<=0:raise ValueError('lengths must be positive')
    too_large=[i for i in order if costs([values[i]],kind)['slots']>budget]
    if too_large:raise ValueError(('individual',too_large))
    result=[]
    if mode=='bucket':
        grouped={h:[] for h in bounds}
        for i in order:
            width=next((v for v in bounds if values[i]<=v),None)
            if width is None:raise ValueError(('no bucket',i))
            grouped[width].append(i)
        sets=grouped.items()
    else:sets=[(None,order)]
    for bound,ids in sets:
        new=[]
        for i in ids:
            need=describe(new+[i],values,bound,kind)
            if new and (len(new)==2 if mode=='fixed'else need['slots']>budget):
                result.append(describe(new,values,bound,kind));new=[]
            new.append(i)
        if new:result.append(describe(new,values,bound,kind))
    assert sorted(j for q in result for j in q['ids'])==sorted(order)
    if mode!='fixed':assert all(v['slots']<=budget for v in result)
    return result
def assign(groups):
    loads=[0,0];jobs=[[],[]]
    for q in groups:
        i=min(range(2),key=lambda r:(loads[r],len(jobs[r]),r))
        jobs[i].append(q);loads[i]+=q['slots']
    return dict(ranks=jobs,loads=loads,shapes=sorted({(len(q['ids']),q['width'])for q in groups}),
        count=len(groups),use=sum(q['use']for q in groups),slots=sum(loads),
        padding=sum(q['padding']for q in groups),peak=max(q['main']+q['other'] for q in groups))
def task(seed,scale=3,copies=4,permute=True):
    sizes=[n*scale for n in lengths]*copies
    order=list(range(len(sizes)))
    if permute:random.Random(seed).shuffle(order)
    budget=2*(96*scale)**2
    plans={k:assign(pack(sizes,order,budget,k,[32*scale,64*scale,96*scale])) for k in policies}
    return dict(lengths=sizes,order=order,budget=budget,plans=plans)
def audit(seed):
    graph={k:assign(pack(edges,list(range(6)),10,k,[2,5,7],'edge'))for k in policies}
    reject=[]
    for kind,values,limit,extra in [('edge',edges,10,20),('pair',lengths,18432,136)]:
        try:pack(values+[extra],list(range(7)),limit,'cost',[],kind)
        except ValueError as e:reject.append([kind,extra,e.args[0]])
        else:raise AssertionError
    return dict(seed=seed,graph=graph,hand=task(0,1,1,False),training=task(seed),reject=reject)
if __name__=='__main__':save(sys.argv[2],audit(int(sys.argv[1])))
