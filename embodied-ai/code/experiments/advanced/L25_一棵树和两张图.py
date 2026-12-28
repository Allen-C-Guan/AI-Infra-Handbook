"""Test pinned SGLang radix methods with CPU metadata. Compare three small routing policies."""
import json,sys,hashlib,ast,random
from pathlib import Path
from array import array
from types import SimpleNamespace
from statistics import mean
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L25.json'

def source_case():
    import __future__,time,torch,msgspec
    from collections import defaultdict
    from dataclasses import dataclass
    from bisect import bisect_right
    idx=json.loads((ROOT/'fixtures/advanced/sg.json').read_text())
    def module(name):
        path='python/sglang/srt/'+name+'.py'
        b=(ROOT/'.cache/follow/sg/src'/path).read_bytes()
        assert hashlib.sha256(b).hexdigest()==idx['files'][path]['sha256']
        return ast.parse(b).body
    # No server, allocators or kernels. Only these data structures and original methods.
    nodes=[n for n in module('multimodal/cache/prefix_identity') if isinstance(n,ast.ClassDef) and n.name in ('MediaCacheSpan','MediaPrefixIdentity')]
    nodes.extend(n for n in module('mem_cache/utils') if isinstance(n,ast.FunctionDef) and n.name=='split_node_hash_value')
    for n in module('mem_cache/radix_cache'):
        if not isinstance(n,ast.ClassDef):continue
        if n.name in ('RadixKey','TreeNode'):nodes.append(n)
        if n.name=='RadixCache':
            nodes.extend(m for m in n.body if isinstance(m,ast.FunctionDef) and m.name in ('_match_prefix_helper','_split_node','_insert_helper','_inc_hit_count','inc_lock_ref','dec_lock_ref','_update_leaf_status','_delete_leaf'))
    ns=dict(__name__=__name__,dataclass=dataclass,bisect_right=bisect_right,hashlib=hashlib,
            defaultdict=defaultdict,array=array,msgspec=msgspec,time=time,
            IncLockRefResult=SimpleNamespace,DecLockRefResult=SimpleNamespace)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<checked-sglang>','exec',flags=__future__.annotations.compiler_flag),ns)
    identity,span,key,node=[ns[k] for k in ('MediaPrefixIdentity','MediaCacheSpan','RadixKey','TreeNode')]
    ns['EMPTY_MEDIA_PREFIX']=identity()
    head=node()
    methods={n.name:ns[n.name] for n in nodes if isinstance(n,ast.FunctionDef) and n.name!='split_node_hash_value'}
    tree=type('SmallTree',(),methods)()
    tree.root_node=head
    tree.disable=False
    tree.page_size=1
    tree.evictable_size_=tree.protected_size_=0
    tree.evictable_leaves=set()
    tree.kv_events=SimpleNamespace(record_store=lambda n:None)
    seq=lambda s:key(array('q',map(ord,s)))
    def snapshot(tag):
        return dict(tag=tag,free=tree.evictable_size_,protected=tree.protected_size_,
                    leaves=sorted(''.join(map(chr,n.key.token_ids)) for n in tree.evictable_leaves))
    _,a=tree._insert_helper(head,seq('abcdef'),torch.arange(6))
    history=[snapshot('insert A')]
    tree.inc_lock_ref(a)
    history.append(snapshot('pin A'))
    common,b=tree._insert_helper(head,seq('abcghi'),torch.arange(6,12))
    history.append(snapshot('insert B'))
    tree.inc_lock_ref(b)
    history.append(snapshot('pin B'))
    assert a.parent==b.parent and a.parent.lock_ref==2
    tree.dec_lock_ref(a)
    history.append(snapshot('release A'))
    assert a in tree.evictable_leaves
    tree._delete_leaf(a)
    history.append(snapshot('delete A'))
    prefix,end=tree._match_prefix_helper(head,seq('abcghz'))
    history.append(snapshot('split B'))
    assert end.lock_ref==1
    tree.dec_lock_ref(b)
    history.append(snapshot('release B'))
    assert [x['protected'] for x in history]==[0,6,6,9,6,6,6,0]
    assert torch.cat(prefix).tolist()==[0,1,2,9,10]
    def media(offset):
        ids=array('q',range(12))
        digest=lambda i:hashlib.sha256((ROOT/f'fixtures/control/{i}.png').read_bytes()).digest()
        def features(frame):
            return identity.from_spans([span(2,5,digest('0-55')),span(offset,offset+2,digest('1-'+frame))])
        x=key(ids,media_identity=features('55'))
        y=key(ids,media_identity=features('90'))
        return dict(raw=x.match(y),page4=x.match(y,4),tail=x[10:].match(y[10:]),no_media=key(ids).match(key(ids)))
    return dict(history=history,shared=common,prefix=torch.cat(prefix).tolist(),media=media(7))

def routing(rule):
    # Two replicas of a model. A fixed same-prompt burst; miss reads all 12 positions, hit reuses 10.
    arrivals=list(range(0,24,2))
    available=[0,0]
    ready=[0,None]
    rows=[]
    for t in arrivals:
        choices=[]
        for j in range(2):
            hit=ready[j] is not None and ready[j]<=t
            start=max(t,available[j])
            cost=3+(2 if hit else 12)
            end=start+cost
            rank={'queue':(start,j),'hit':(not hit,start,j),'finish':(end,j)}[rule]
            choices.append((rank,j,hit,end))
        _,j,hit,end=min(choices)
        if ready[j] is None:ready[j]=end
        available[j]=end
        rows.append(dict(a=t,r=j,hit=hit,d=end,lat=end-t))
    return dict(hits=sum(x['hit'] for x in rows),routes=[x['r'] for x in rows],last=max(available),
                mean=mean(x['lat'] for x in rows),worst=max(x['lat'] for x in rows),rows=rows)

if __name__=='__main__':
    frozen='--records' in sys.argv
    cases=json.loads(OUT.read_text())['source'] if frozen else source_case()
    assert cases['shared']==3 and cases['prefix']==[0,1,2,9,10]
    assert cases['media']==dict(raw=7,page4=4,tail=0,no_media=12)
    assert [z['free']+z['protected'] for z in cases['history']]==[6,6,9,9,9,6,6,6]
    routes={k:routing(k) for k in ['queue','hit','finish']}
    result=dict(source=cases,routes=routes)
    if frozen:assert json.loads(OUT.read_text())==result
    else:OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(cases)
    for k,v in routes.items():print(k,{t:x for t,x in v.items() if t!='rows'})
