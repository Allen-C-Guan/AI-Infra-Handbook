"""Read pinned vLLM-Omni declarations, test two validation methods, then model a hypothetical split."""
from pathlib import Path
from types import SimpleNamespace as NS
import ast,__future__,json,sys,hashlib,heapq
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L27.json'
INDEX=json.loads((ROOT/'fixtures/advanced/omni.json').read_text())

def code(relative):
    k='vllm_omni/'+relative+'.py'
    src=(ROOT/'.cache/follow/omni/src'/k).read_bytes()
    assert hashlib.sha256(src).hexdigest()==INDEX['files'][k]['sha256']
    return ast.parse(src).body

def topology(model,name):
    node=next(n for n in code(f'model_executor/models/{model}/pipeline') if isinstance(n,ast.Assign)
              and n.targets[0].id==name)
    stages=next(k.value for k in node.value.keywords if k.arg=='stages')
    result=[]
    for item in stages.elts:
        fields={kw.arg:kw.value for kw in item.keywords}
        d={k:ast.literal_eval(fields[k]) for k in ['stage_id','model_stage','input_sources','final_output','final_output_type'] if k in fields}
        d.setdefault('final_output',False)
        d['input_sources']=list(d['input_sources'])
        d['execution_type']=fields['execution_type'].attr
        result.append(d)
    return result

def methods(file,cls,choose):
    c=next(t for t in code(file) if isinstance(t,ast.ClassDef) and t.name==cls)
    functions=[t for t in c.body if isinstance(t,ast.FunctionDef) and t.name in choose]
    ns={}
    exec(compile(ast.Module(body=functions,type_ignores=[]),file,'exec',flags=__future__.annotations.compiler_flag),ns)
    return type('Subset',(),{k:ns[k] for k in choose})()

def inspect():
    shapes={'qwen':topology('qwen3_omni','QWEN3_OMNI_PIPELINE'),'cos_policy':topology('cosmos3','COSMOS3_POLICY_PIPELINE'),
            'cos_media':topology('cosmos3','COSMOS3_OMNI_DEPLOY_PIPELINE')}
    validator=methods('config/stage_config','PipelineConfig',['get_validation_errors'])
    validator.live_session_config=None
    errors={}
    for k,v in shapes.items():
        validator.stages=[NS(**e) for e in v]
        assert not validator.get_validation_errors()
    for name,edges,final in [('missing',[[],[99]],1),('loop',[[],[1]],1),('no_final',[[],[0]],-1),
                             ('unreachable',[[],[2],[1]],2)]:
        validator.stages=[NS(stage_id=i,input_sources=row,final_output=i==final) for i,row in enumerate(edges)]
        errors[name]=validator.get_validation_errors()
    step=methods('diffusion/sched/step_scheduler','StepScheduler',['_get_total_steps','_sequence_length'])
    sizes=[step._get_total_steps(NS(sampling_params=NS(timesteps=t,sigmas=s,num_inference_steps=8)))
           for t,s in [([1,.75,.5,.25],[.7,.3],),(None,[.7,.3]),(None,None)]]
    return dict(shapes=shapes,errors=errors,steps=sizes)

def stages(n,encoder,link,gen,slots):
    # Integer us. Separate engines and link. Allocate a receiver slot before copying; hold to last read.
    transfer=finish=0
    available=[0]*slots
    rows=[]
    for k in range(n):
        encoded=(k+1)*encoder
        begin=max(encoded,transfer,heapq.heappop(available))
        transfer=begin+link
        start=max(transfer,finish)
        finish=start+gen
        heapq.heappush(available,finish)
        rows.append([encoded,begin,transfer,start,finish])
    def peak(a,b):
        vals=sorted([(r[a],1) for r in rows]+[(r[b],-1) for r in rows])
        cur=best=0
        for _,v in vals:
            cur+=v
            best=max(best,cur)
        return best
    return dict(rows=rows,first=rows[0][-1],last=finish,receiver_peak=peak(1,4),source_peak=peak(0,2))

def examples():
    d=json.loads((ROOT/'results/advanced/L22.json').read_text())['ledger']['video']
    buf=d['condition_kv_bytes']
    t=round(buf/2**30*1e6/64)+375
    slow=round(buf/2**30*1e6/8)+375
    assert t==16000
    out={}
    for a,b,name in [(24000,56000,'plain'),(15000,23000,'tuned')]:
        for cap in (1,2,8):
            out[name+str(cap)]=stages(8,a,t,b,cap)
            assert out[name+str(cap)]['receiver_peak']<=cap
    out['slow']=stages(8,15000,slow,23000,2)
    return dict(one_buffer_bytes=buf,transfer_us=t,slow_us=slow,split=out,both_replicas_us=320000)

if __name__=='__main__':
    frozen='--records' in sys.argv
    source=json.loads(OUT.read_text())['source'] if frozen else inspect()
    assert source['steps']==[4,2,8]
    assert [len(v) for v in source['shapes'].values()]==[3,1,1]
    assert list(map(bool,source['errors'].values()))==[True,True,True,False]
    result=dict(source=source,model=examples())
    if frozen:assert result==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(source)
    for key,r in result['model']['split'].items():
        print(key,{k:v for k,v in r.items() if k!='rows'})
