"""Optional source-level lab. Evaluate only named definitions from byte-locked files.
No upstream import, GPU, package installation, HTTP client or request handling here.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import dataclass
from array import array
from collections.abc import Sized
import json,hashlib,sys,logging,ast,numpy as np

manifest={
 'vllm/v1/request.py':'d4d76f8fe04452018bf74995ddf9d48e9b0ad2d9ed9793b86604c014e812e8ff',
 'vllm/v1/core/kv_cache_utils.py':'9b2b1974bb8bd8b34b522e5a29b20d10e1d49110c12e105c3d107980e2f02d38',
 'vllm/v1/core/sched/scheduler.py':'fa0f7c2ef785b92d97542e9e071d94c0d9ac07a01c75233f22d58287fe744880',
 'vllm/v1/core/sched/utils.py':'751ec81a7d73b7a973e0de6d3cd6b15f043a1859f2a13ba2e4c5a1e6723909e6',
 'python/sglang/srt/mem_cache/radix_cache.py':'82cf08fa087bfe91a9302f5ab63f1c6d3b0925a35105491abcbaaa2bcf0b5d18',
 'earth2studio/run/work.py':'42a7fdcced7392b235a0c4cac52842dcb5d59a2fbca0d3980530d523b09996ab',
 'earth2studio/run/pipeline.py':'b30f9a3b8d9e4a64605650ac4fee57ccaf942121921935ab5b34ab611b8b582e'}
def pick(env,root,file,table):
    data=(root/file).read_bytes()
    if hashlib.sha256(data).hexdigest()!=manifest[file]:raise ValueError('wrong source '+file)
    nodes=ast.parse(data).body
    for owner,names in table.items():
        defs=nodes if not owner else next(n for n in nodes if isinstance(n,ast.ClassDef)and n.name==owner).body
        chosen=[next(q for q in defs if isinstance(q,(ast.ClassDef,ast.FunctionDef))and q.name==name) for name in names.split()]
        exec(compile(ast.Module(body=chosen,type_ignores=[]),file,'exec'),env)
def text(root):
    env=dict(NONE_HASH='root',BlockHash=lambda x:x,RequestStatus=NS(FINISHED_STOPPED='stop',FINISHED_LENGTH_CAPPED='length'))
    for f,c,n in [('request.py','Request','get_max_cache_hit_length'),
            ('core/kv_cache_utils.py','','hash_block_tokens'),
            ('core/sched/scheduler.py','Scheduler','_update_request_with_output'),
            ('core/sched/utils.py','','check_stop')]:
        pick(env,root,'vllm/v1/'+f,{c:n})
    sizes=[]
    for n,limit,bound in [(8,None,None),(9,None,None),(9,5,None),(9,None,3),(9,0,None)]:
        top=env['get_max_cache_hit_length'](NS(num_tokens=n,prefix_cache_hit_limit=limit),bound)
        sizes.append([n,limit,bound,top,top//4*4])
    def inputs(first,extra=None):
        key=env['hash_block_tokens']
        parent=key(tuple,None,first,extra)
        return key(tuple,parent,[5,6,7,8])
    k=inputs([1,2,3,4])
    assert k!=inputs([0,2,3,4])and k!=inputs([1,2,3,4],('A',))
    def returned(ids):
        r=NS(pooling_params=None,sampling_params=NS(eos_token_id=99,stop_token_ids_set=set(),min_tokens=0,repetition_detection=None),
             output_token_ids=[],status='running',num_tokens=8,num_output_tokens=0,max_tokens=4,num_computed_tokens=8+max(0,len(ids)-1),num_output_placeholders=len(ids))
        def append(t):
            r.output_token_ids.append(t);r.num_tokens+=1;r.num_output_tokens+=1
        r.append_output_token_ids=append
        out,done=env['_update_request_with_output'](NS(max_model_len=32),r,ids[:])
        return [ids,out,done,r.status,r.num_computed_tokens,r.num_output_placeholders]
    return dict(sizes=sizes,key=k,returned=[returned(v)for v in ([],[11],[11,99,42],[4,5,6,7])])

def tree(root):
    env=dict(IncLockRefResult=NS,DecLockRefResult=NS)
    pick(env,root,'python/sglang/srt/mem_cache/radix_cache.py',{'RadixKey':'_raw_len __len__ _check_compatible match match_at child_key_at',
        'RadixCache':'inc_lock_ref dec_lock_ref'})
    Key=type('Key',(),{k:env[k]for k in '_raw_len __len__ _check_compatible match match_at child_key_at'.split()})
    def key(last,salt):
        k=Key();k.limit=None;k.is_bigram=False;k.media_identity=NS(boundaries=())
        k.token_ids=array('q',[1,2,3,4,5,6,last,8]);k.extra_key='base';k.cache_salt=salt
        return k
    a,b,c=key(7,'A'),key(9,'A'),key(7,'B')
    match=[a.match(b,p)for p in (1,2,4,8)]
    try:a.match(c)
    except ValueError:reject=True
    else:raise AssertionError()
    assert a.child_key_at(0,4)!=c.child_key_at(0,4)
    top=object()
    trunk=NS(parent=top,key=[1,2,3,4],lock_ref=0)
    left=NS(parent=trunk,key=[5,6],lock_ref=0)
    right=NS(parent=trunk,key=[7,8],lock_ref=0)
    state=NS(disable=False,root_node=top,evictable_size_=8,protected_size_=0,_update_leaf_status=lambda n:None)
    history=[]
    for change,node in [('inc',left),('inc',right),('dec',left),('dec',right)]:
        d=env[change+'_lock_ref'](state,node)
        history.append([trunk.lock_ref,left.lock_ref,right.lock_ref,state.protected_size_,state.evictable_size_,d.delta])
    return dict(match=match,reject=reject,history=history)

def items(root):
    env=dict(logger=logging.getLogger('isolated'),dataclass=dataclass,np=np,__name__=__name__,Sized=Sized,rank_info=lambda:(0,1),
        _log_finished=lambda *a:None,_all_agree=lambda fn:fn())
    pick(env,root,'earth2studio/run/work.py',{'':'WorkItem work_items _unit_keys _resolve_members _validate_items'})
    pick(env,root,'earth2studio/run/pipeline.py',{'Pipeline':'run_items _run_item _run_round _mark_done'})
    jobs=env['work_items']([np.datetime64('2024-05-01'),np.datetime64('2024-05-02')],np.timedelta64(24,'h'),[8,2,5],2)
    def test(failure):
        events=[]
        def action(name):
            def f(*args):
                events.append(name)
                if failure==name:raise RuntimeError(name)
            return f
        runner=NS(run_item=lambda item:iter([{'field':12},{'field':24}]))
        pipe=NS(runner=runner,_outputs=NS(flush=action('flush')),scorer=NS(begin_item=action('begin'),finish_item=action('finish')),
            _frames={},_reduced={},_emit=lambda item,key,x:events.append(x),progress=NS(mark_done=action('mark')),sync=action('sync'))
        pipe._run_item=lambda task:env['_run_item'](pipe,task)
        pipe._mark_done=lambda task:env['_mark_done'](pipe,task)
        try:
            if failure=='simple':env['run_items'](pipe,jobs[:1])
            else:env['_run_round'](pipe,0,0,jobs)
        except RuntimeError as e:assert str(e)==failure
        return events
    return dict(units=[env['_unit_keys'](q)for q in jobs],trials={k:test(k)for k in ['simple','ok','flush','sync']})
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    vl,sg,es,out=map(Path,sys.argv[1:])
    report=dict(files=manifest,text=text(vl),tree=tree(sg),items=items(es))
    with out.open('x')as f:json.dump(report,f,indent=1)
