"""Workload shared by L33 and L34. Only the companion LeRobot v0.5.1 checkpoint on a local NPU."""
from pathlib import Path
import sys,inspect,textwrap,types
from time import perf_counter_ns as clock
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
from smol import build,inputs,OBS_LANGUAGE_TOKENS as LANG,OBS_LANGUAGE_ATTENTION_MASK as ATT
import torch,torch_npu
import lerobot.policies.smolvla.modeling_smolvla as impl
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

def nested(x):
    if isinstance(x,torch.Tensor):yield x
    if isinstance(x,dict):
        for v in x.values():yield from nested(v)
    if isinstance(x,(tuple,list)):
        for v in x:yield from nested(v)

def timed(f):
    torch.npu.synchronize()
    t=clock()
    x=f()
    torch.npu.synchronize()
    return x,(clock()-t)/1e6

class Actor:
    def __init__(self):
        self.dev='npu:0'
        torch.npu.set_device(0)
        self.net=build(self.dev)
        self.m=self.net.model
        assert self.net.config.num_steps==10
        self.orig=self.m.embed_suffix
        self.cache={}
    def load(self,i):
        if i not in self.cache:
            self.cache[i]=inputs(self.net,self.dev,i)
        return self.cache[i]
    def batch(self,idx):
        examples=[self.load(i) for i in idx]
        data={k:torch.cat([x[k] for x in examples],0) for k in examples[0]}
        noise=torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(4030+i)) for i in idx]).to(self.dev)
        return data,noise
    def reference(self,x,z):
        self.m.embed_suffix=self.orig
        return self.net.predict_action_chunk(x,noise=z)
    def prefix(self,x):
        images,masks=self.net.prepare_images(x)
        em,pad,att=self.m.embed_prefix(images,masks,x[LANG],x[ATT],state=self.net.prepare_state(x))
        _,kv=self.m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad,att),
                  position_ids=pad.cumsum(dim=1)-1,past_key_values=None,
                  inputs_embeds=[em,None],use_cache=True,fill_kv_cache=True)
        return pad,kv
    def specialize(self,z,t):
        # This literal mask depends only on the configured fixed chunk length.
        src=textwrap.dedent(inspect.getsource(self.orig))
        stmt='att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)'
        assert src.count(stmt)==1 and 'att_masks += [1] * self.config.chunk_size' in src
        mask=self.orig(z,t)[2][0].contiguous()
        env=dict(vars(impl),prebuilt_mask=mask)
        exec(src.replace(stmt,'att_masks = prebuilt_mask'),env)
        self.m.embed_suffix=types.MethodType(env['embed_suffix'],self.m)
        for l,r in zip(self.orig(z,t),self.m.embed_suffix(z,t),strict=True):
            assert torch.equal(l,r)
        return mask

class Block:
    """One statically allocated generation program. Refresh the complete per-request prefix each time."""
    def __init__(self,actor,x,z,k):
        assert 10%k==0
        self.actor=actor
        self.k=k
        dev=actor.dev
        self.batch=z.size(0)
        self.times=torch.tensor([1.+j*(-.1) for j in range(10)],dtype=torch.float32,device=dev).reshape(10,1).expand(10,self.batch).contiguous()
        self.t=self.times[:k].clone()
        self.x=z.clone()
        # Graph captures the address, not a Python reference to the constant.
        self.mask=actor.specialize(z,self.t[0])
        self.pad,self.kv=actor.prefix(x)
        self.prefix_bytes=sum(t.numel()*t.element_size() for t in nested(self.kv))
        def step_group():
            u=self.x
            for i in range(k):
                v=actor.m.denoise_step(self.pad,self.kv,u,self.t[i])
                u=u-.1*v
            return u
        stream=torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):step_group()
        torch.npu.synchronize()
        self.g=torch.npu.NPUGraph()
        begin=clock()
        with torch.npu.graph(self.g,stream=stream):self.output=step_group()
        torch.npu.synchronize()
        self.capture_ms=(clock()-begin)/1e6
    def run(self,x,z,refresh=True):
        if z.size(0)!=self.batch:return self.actor.reference(x,z)
        if refresh:
            pad,kv=self.actor.prefix(x)
            assert pad.shape==self.pad.shape
            self.pad.copy_(pad)
            for dst,src in zip(nested(self.kv),nested(kv),strict=True):
                assert dst.shape==src.shape and dst.dtype==src.dtype
                dst.copy_(src)
        u=z
        for i in range(0,10,self.k):
            self.x.copy_(u)
            self.t.copy_(self.times[i:i+self.k])
            self.g.replay()
            u=self.output
        return u[:,:,:7].clone()
