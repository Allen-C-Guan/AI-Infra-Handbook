"""End-to-end smoke test, locally generated random two-layer text model. No pretrained model download."""
from pathlib import Path
import os,json,sys,hashlib
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L32-llm.json'
W=ROOT/'.cache/follow/mini-qwen'

def fixture():
    import torch,transformers
    from transformers import Qwen3Config,Qwen3ForCausalLM
    torch.manual_seed(611)
    cfg=Qwen3Config(vocab_size=1024,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=128,max_position_embeddings=512,
            bos_token_id=1,eos_token_id=2,pad_token_id=0,tie_word_embeddings=False)
    cfg._attn_implementation='eager'
    m=Qwen3ForCausalLM(cfg).eval().to(dtype=torch.bfloat16)
    W.mkdir(parents=True,exist_ok=True)
    m.save_pretrained(W)
    m.float()
    rows=[]
    tokens=[3+(i*13)%923 for i in range(160)]
    for ids in [tokens,tokens,tokens[:128]+[456],tokens[:86]+[777]+tokens[87:]]:
        a=torch.tensor([ids])
        margins=[]
        with torch.no_grad():
            for _ in range(3):
                z=m(a,use_cache=False).logits[0,-1]
                scores,tops=z.topk(2)
                margins.append(float(scores[0]-scores[1]))
                a=torch.cat([a,tops[:1].view(1,1)],dim=1)
        rows.append(dict(ids=ids,expected=a[0,-3:].tolist(),margin=margins))
    (W/'fixture.json').write_text(json.dumps(rows))
    print('generated',sum(t.numel() for t in m.parameters()),[r['expected'] for r in rows])

def execute():
    from vllm import LLM,SamplingParams
    from vllm.platforms import current_platform
    llm=LLM(model=str(W),skip_tokenizer_init=True,trust_remote_code=False,dtype='bfloat16',
            max_model_len=512,max_num_seqs=4,max_num_batched_tokens=512,enable_prefix_caching=True,
            enforce_eager=True,kv_cache_memory_bytes=64*1024**2,gpu_memory_utilization=.1,
            distributed_executor_backend='uni',async_scheduling=False,seed=611)
    params=SamplingParams(temperature=0,max_tokens=3,ignore_eos=True,detokenize=False)
    d=dict(engine=version('vllm'),plugin=version('vllm-ascend'),platform=type(current_platform).__name__,
            weights=hashlib.sha256((W/'model.safetensors').read_bytes()).hexdigest(),items=[])
    for r in json.loads((W/'fixture.json').read_text()):
        result=llm.generate([{'prompt_token_ids':r['ids']}],params,use_tqdm=False)[0]
        row=dict(length=len(r['ids']),expected=r['expected'],margin=r['margin'],
                 tokens=list(result.outputs[0].token_ids),cached=result.num_cached_tokens)
        d['items'].append(row)
        print(row,flush=True)
    d['block_size']=llm.llm_engine.vllm_config.cache_config.block_size
    llm.llm_engine.engine_core.shutdown(timeout=60)
    return d

if __name__=='__main__':
    if '--build' in sys.argv:
        fixture()
        sys.exit(0)
    frozen='--records' in sys.argv
    r=json.loads(OUT.read_text()) if frozen else execute()
    if not frozen:OUT.write_text(json.dumps(r,indent=2)+'\n')
    assert r['platform']=='NPUPlatform' and len(r['items'])==4
    assert r['items'][0]['tokens']==r['items'][1]['tokens'] and r['items'][1]['cached']>0
    assert all(s['tokens']==s['expected'] for s in r['items']) and r['items'][-1]['cached']<128
    print('hits',[s['cached'] for s in r['items']],'equal',[s['expected']==s['tokens'] for s in r['items']])
