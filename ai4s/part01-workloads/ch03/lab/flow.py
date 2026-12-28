"""Deterministic dependencies, a controlled two-worker test, and a two-slot schedule."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
import json,sys,math

def graph(a,b):
    # Each duration includes any resource effects already attributed to that branch.
    return {'prepare':(4,[]),'field':(a,['prepare']),'aux':(b,['prepare']),
            'merge':(1,['field','aux']),'copy':(3,['merge']),'accept':(2,['copy'])}

def schedule(dag,goal):
    spans={};busy=set()
    def visit(k):
        if k in spans:return spans[k]
        if k in busy:raise ValueError('cycle')
        busy.add(k)
        length,parents=dag[k]
        if length<0:raise ValueError('negative duration')
        preds=[visit(p) for p in parents]
        start=max((p['end'] for p in preds),default=0)
        chains=[t+[k]for p in preds if p['end']==start for t in p['chains']] or [[k]]
        spans[k]={'start':start,'end':start+length,'chains':chains}
        busy.remove(k)
        return spans[k]
    last=visit(goal)
    return dict(total=last['end'],critical=last['chains'],
                spans={k:[v['start'],v['end']]for k,v in spans.items()})

def union(ranges):
    merged=[]
    for a,b in sorted(ranges):
        if a>b:raise ValueError('reversed range')
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return sum(b-a for a,b in merged)

def fork():
    # This deterministic gate tests causality, with no sleep and no simulated device timings.
    ready=Event();release=Event()
    def correction():
        ready.set()
        if not release.wait(20):raise TimeoutError
        return [-1,2,1]
    with ThreadPoolExecutor(max_workers=2) as ex:
        right=ex.submit(correction)
        try:
            if not ready.wait(20):raise TimeoutError
            left=ex.submit(lambda:[4,6,8])
            y=left.result(timeout=20)
            short=dict(field_done=left.done(),aux_done=right.done(),published=y)
            assert not short['aux_done']
        finally:release.set()
        out=[a+b for a,b in zip(y,right.result(timeout=20))]
        assert out==[3,8,9] and out!=short['published']
        return dict(at_main_completion=short,after_join=out)

def shared(a,work=18.,rate=.75):
    # B alone retires one work unit per ms. During overlap only 'rate' units/ms.
    return work/rate if a*rate>=work else a+(work-a*rate)

def pipeline(depth,k=4,p=6,c=10,w=3):
    # One producer and one consumer. Slots hold input until compute is finished.
    # The writer gets separate immutable output and runs serially.
    if depth<1:raise ValueError
    dag={}
    for i in range(k):
        def name(role,j):return f'{role}{j}'
        deps=[name('P',i-1)] if i else []
        if i>=depth:deps.append(name('C',i-depth))
        dag[name('P',i)]=(p,deps)
        dag[name('C',i)]=(c,[name('P',i)]+([name('C',i-1)]if i else []))
        dag[name('W',i)]=(w,[name('C',i)]+([name('W',i-1)]if i else []))
    return schedule(dag,name('W',k-1))

def main():
    values={}
    for k,a,b in [('old',26,24),('new',6.5,24),('tie',24,24),('silent',0,24),
                  ('both',6.5,11),('contention',6.5,shared(6.5)),('slower',6.5,30)]:
        values[k]=schedule(graph(a,b),'accept')
    assert shared(26)==24 and shared(6.5)==19.625
    assert len(values['tie']['critical'])==2 and values['new']['total']==34
    assert union([(0,4),(4,30),(4,28),(30,31),(31,34),(34,36)])==36
    pipes={f'{d}_{w}':pipeline(d,w=w) for d in [1,2]for w in [3,20]}
    assert [p['total']for p in pipes.values()]==[67,96,49,96]
    for bad in [{'x':(1,['x'])},{'x':(-1,[])}]:
        try:schedule(bad,'x')
        except ValueError:pass
        else:raise AssertionError
    with Path(sys.argv[1]).open('x')as f:json.dump(dict(cases=values,host=fork(),pipeline=pipes),f,indent=2)
    print('PASS', {k:v['total'] for k,v in values.items()})
if __name__=='__main__':main()
