"""Token work model (integer time units) plus isolated request and free-list methods of pinned vLLM V1."""
import ast,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass,field
from math import ceil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L24.json'
CONFIG=dict(A=[6,6],B=[2,2],C=[3,2])

def upstream():
    index=json.loads((ROOT/'fixtures/advanced/vllm.json').read_text())
    def parsed(path):
        file='vllm/v1/'+path+'.py'
        b=(ROOT/'.cache/follow/vllm/src'/file).read_bytes()
        assert hashlib.sha256(b).hexdigest()==index['files'][file]['sha256']
        return ast.parse(b)
    blocks=parsed('core/kv_cache_utils')
    nodes=[x for x in blocks.body if isinstance(x,ast.ClassDef) and x.name in ('KVCacheBlock','FreeKVCacheBlockQueue')]
    request=next(x for x in parsed('request').body if isinstance(x,ast.ClassDef) and x.name=='Request')
    nodes+=[x for x in request.body if isinstance(x,ast.FunctionDef) and x.name=='get_max_cache_hit_length']
    ns=dict(dataclass=dataclass,field=field,__name__=__name__)
    import __future__
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<checked-vllm>', 'exec',flags=__future__.annotations.compiler_flag),ns)
    bl=[ns['KVCacheBlock'](i) for i in range(5)]
    pool=ns['FreeKVCacheBlockQueue'](bl)
    def state():
        rows=pool.get_all_free_blocks()
        assert pool.num_free_blocks==len(rows)
        return [x.block_id for x in rows]
    states=[state()]
    ab=pool.popleft_n(2)
    states.append(state())
    pool.append(ab[0])
    states.append(state())
    pool.remove(bl[3])
    states.append(state())
    pool.append_n([ab[1],bl[3]])
    states.append(state())
    hits=[ns['get_max_cache_hit_length'](SimpleNamespace(num_tokens=n,prefix_cache_hit_limit=limit)) for n,limit in [(8,None),(9,None),(8,3),(9,0)]]
    return dict(states=states,hits=hits)

def schedule(cap=6,static=False):
    waiting=list(CONFIG)
    running=[]
    output={k:[] for k in CONFIG}
    computed={k:0 for k in CONFIG}
    t=0
    steps=[]
    while running or waiting:
        if not static or not running:
            while len(running)<2 and waiting:running.append(waiting.pop(0))
        budget=6
        new={}
        for name in running:
            debt=CONFIG[name][0]+len(output[name])-computed[name]
            count=min(debt,budget,cap)
            if count:
                new[name]=count
                budget-=count
        assert new
        duration=2+sum(new.values())
        t+=duration
        sample=[]
        for name,n in new.items():
            computed[name]+=n
            if computed[name]==CONFIG[name][0]+len(output[name]):
                sample.append(name)
                output[name].append(t)
                if len(output[name])==CONFIG[name][1]:running.remove(name)
        steps.append(dict(grant=new,end=t,sample=sample))
    work=sum(computed.values())
    assert work==sum(p+n-1 for p,n in CONFIG.values())==18
    return dict(steps=steps,out=output,total=t,work=work)

def pressure(capacity):
    # Two streams. A has priority, B is evicted if A needs its space. No prefix reuse on restart.
    config={'A':(4,6),'B':(4,5)}
    state={k:[0,0] for k in config} # computed count, emitted count
    active=list(config)
    rounds=[]
    cost=0
    while active:
        work={}
        dropped=[]
        for k in active:
            c,m=state[k]
            p,n=config[k]
            due=p+m
            pages=ceil(due/4)+sum(ceil(state[q][0]/4) for q in active if q!=k)
            if pages>capacity:
                if k!='A':continue
                dropped.append(['B',state['B'][0]])
                state['B'][0]=0
            work[k]=due-c
            state[k]=[due,m+1]
        assert work
        assert sum(ceil(state[k][0]/4) for k in active)<=capacity
        cost+=sum(work.values())
        rounds.append(dict(work=work,eviction=dropped))
        active=[k for k in active if state[k][1]<config[k][1]]
    return dict(work=cost,rounds=rounds)

if __name__=='__main__':
    frozen='--records' in sys.argv
    methods=json.loads(OUT.read_text())['source'] if frozen else upstream()
    assert methods['states']==[[0,1,2,3,4],[2,3,4],[2,3,4,0],[2,4,0],[2,4,0,1,3]]
    assert methods['hits']==[7,8,3,0]
    rows=dict(source=methods,fixed=schedule(6,True),fill=schedule(),cap=schedule(3),pages={str(c):pressure(c) for c in [3,4,5]})
    if frozen:assert rows==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(rows,indent=2)+'\n')
    for k,r in rows.items():print(k,r)
