"""Recompute the four-rank statistics and overlap using only the standard library."""
from pathlib import Path
from decimal import Decimal as D
import json,math,statistics as st
root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text())
def ranks(group,task='board-bench'):
    return read(group+'-'+task+'.json')['ranks']
def records(rs,label):
    return [r['cases'][label]for r in rs]
def ticks(rs,label,j=1):
    cases=records(rs,label)
    ts=[v['times']for v in cases]
    assert len(ts)==4 and all(v['orders']==ts[0]['orders']for v in ts)
    return {k:[max(z[j]for z in row)for row in zip(*(v['samples'][k] for v in ts),strict=True)]for k in ts[0]['samples']}
def peak(rs,label,k):
    return max(r['peak'][k][0] for r in records(rs,label))
def paired(rs,label,candidate,baseline):
    ts=ticks(rs,label);a,b=ts[candidate],ts[baseline]
    gap=[x-y for x,y in zip(a,b,strict=True)]
    return dict(a=st.median(a),b=st.median(b),delta=st.median(gap),
                wins=sum(x<0 for x in gap),trials=len(gap),gain=-st.median(gap)/st.median(b))
def decide(batches,label,candidate,baseline,budget=math.inf):
    assert len(batches)==2
    info=[]
    for rs in batches:
        cases=records(rs,label)
        if any(not {candidate,baseline}<=q['checks'].keys()for q in cases):return 'absent'
        for k in [candidate,baseline]:
            for v in cases:
                rec=v['checks'][k]
                if not all(e<2e-5 for e in rec['errors']):return 'invalid'
        if any(not v['peak']for v in cases):return 'unknown'
        if peak(rs,label,candidate)>budget:return 'over'
        info.append(paired(rs,label,candidate,baseline))
    if any(peak(rs,label,baseline)>budget for rs in batches):return 'only'
    return 'try' if all(q['wins']*3>=2*q['trials']and q['gain']>=.05 for q in info)else 'keep'
def span(rec):
    return D(rec[1]),D(rec[1])+D(rec[2])
def length(spans):
    result=[]
    for a,b in sorted(spans):
        if a>=b:continue
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(result[-1][1],b))
        else:result.append((a,b))
    return sum((b-a for a,b in result),D(0))
def comm(w):
    return [z for z in w['events'] if z[0].startswith('hcom_')]
def wire(w):
    return [(z[0].split('_')[1],z[3]['count'])for z in comm(w)]
def windows(rs,label):
    return [w for r in rs for w in r['windows'] if w['job']==label]
def work(w):
    return [t for t in w['tasks'] if not t[0].startswith(('hcom_','Hccl'))]
def analyse(rs,size):
    # The control identifies the projection kernels by type and shape, including transforms.
    out={}
    def signature(t):return [(v[0],v[3])for v in t]
    for r in rs:
        jobs=[w for w in r['windows']if w['job'].startswith(size+'/')]
        templates={w['job'].split('/')[1]:signature(work(w)) for w in jobs if w['job'].count('/')==1}
        for w in jobs:
            k=w['job'].split('/',1)[1]
            comms=list(map(span,comm(w)))
            calls=work(w)
            if '/'in k:
                names=signature(calls)
                expected=templates['dense' if k.startswith('gemm/') else 'project']
                roll=next(i for i,v in enumerate(names)if v[0]=='Roll')
                first=roll-len(expected)
                assert first>=0 and names[first:roll]==expected,(k,names,expected)
                assert [v[0]for v in names[roll:roll+3]]==['Roll','Roll','Add']
                assert len(comms)==1
                proj=list(map(span,calls[first:roll]))
                consume=span(calls[roll+3])[0]
                # First independent branch, then the first read of the received edges.
                assert calls[roll+3][0].startswith('Concat')
            else:
                proj=[] if k=='comm'else list(map(span,calls))
                consume=None
            overlap=length([(max(a,c),min(b,d)) for a,b in comms for c,d in proj])
            out.setdefault(k,[]).append(dict(rank=r['rank'],comm=float(length(comms)),
                project=float(length(proj)),overlap=float(overlap),read=None if consume is None else float(consume),
                tasks=len(proj),start_comm=float(comms[0][0])if comms else None,
                start_project=float(proj[0][0])if proj else None,end_project=float(proj[-1][1])if proj else None))
    return out
if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('python evidence.py RUN_DIR_1 RUN_DIR_2')
    batches=[read(Path(k).resolve()/'bench.json')['ranks'] for k in sys.argv[1:]]
    for name in ['last1','last2','last4','every4','cross4','cross_every','training','training_cross']:
        print(name,decide(batches,name,'channel_gemm','partial'),
              [paired(rs,name,'channel_gemm','partial') for rs in batches])
