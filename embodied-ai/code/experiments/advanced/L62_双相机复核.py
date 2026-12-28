"""Real two-view prompted scoring. Compare swapped letter meanings, trace batch costs. Single episode."""
from pathlib import Path
import csv,json,sys,time,hashlib,random,statistics
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L62.json'
FRAMES=[0,20,40,55,58,134,65,72,86,104,120,122]
def run():
    import torch,torch_npu,transformers
    from transformers import AutoProcessor,SmolVLMForConditionalGeneration
    from PIL import Image
    torch.npu.set_device(0)
    torch.manual_seed(3162)
    src=ROOT/'data/vision500'
    proc=AutoProcessor.from_pretrained(src,local_files_only=True)
    net=SmolVLMForConditionalGeneration.from_pretrained(src,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').to('npu:0').eval()
    proc.image_processor.do_image_splitting=False
    proc.image_processor.size={'longest_edge':512}
    labels=[proc.tokenizer.encode(k,add_special_tokens=False) for k in ('A','B')]
    assert list(map(len,labels))==[1,1]
    batchlog=[]
    def make(mode,ids):
        desc=['wide open','nearly closed']
        if mode:desc.reverse()
        msg=[dict(role='user',content=[dict(type='image'),dict(type='image'),dict(type='text',text="Two views of the same robot. Are its gripper fingers A: "+desc[0]+" or B: "+desc[1]+"? Reply with A or B.")])]
        text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
        images=[[Image.open(ROOT/f'fixtures/control/{j}-{i}.png').convert('RGB') for j in (0,1)] for i in ids]
        data=proc(text=[text]*len(ids),images=images,return_tensors='pt',padding=True)
        result={k:v.to('npu:0',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in data.items()}
        if not batchlog:print(text[:300],labels,{k:v.shape for k,v in result.items()},flush=True)
        batchlog.append(dict(mode=mode,ids=ids,shapes={k:list(v.shape) for k,v in result.items()}))
        return result
    def scores(d):return net(**d,use_cache=False).logits[:,-1,:].float()[:,[labels[0][0],labels[1][0]]]
    votes=[]
    speed=[]
    with torch.inference_mode():
        for mode in (0,1):
            for b in (1,4):
                for i in range(0,12,b):
                    ids=FRAMES[i:i+b]
                    data=make(mode,ids)
                    ans=scores(data).cpu().tolist()
                    for j,v in zip(ids,ans):votes.append(dict(frame=j,mode=mode,batch=b,ab=v))
        side=[make(0,[j]) for j in FRAMES[:4]]
        full=make(0,FRAMES[:4])
        for i in range(7):
            for group in ((side,[full]) if i%2==0 else ([full],side)):
                torch.npu.synchronize()
                t=time.perf_counter_ns()
                for d in group:y=scores(d)
                torch.npu.synchronize()
                speed.append([len(group),(time.perf_counter_ns()-t)/1.e6])
    return dict(version=transformers.__version__,device=torch.npu.get_device_name(0),tokens=labels,inputs=batchlog,votes=votes,speed=speed)
def check(d):
    obs=list(csv.DictReader((ROOT/'results/episode.csv').open()))
    result={}
    for r in d['votes']:
        f=r['frame'];a,b=r['ab']
        gap=float(obs[f]['gap'])
        assert gap>.06 or gap<.015
        result[f,r['mode'],r['batch']]=(gap>.06, (a>=b) != bool(r['mode']),a-b)
    for b in (1,4):
        for mode in (0,1):
            rows=[result[f,mode,b] for f in FRAMES]
            print('batch',b,'mode',mode,'correct',sum(y==p for y,p,g in rows),'margins',[round(g,3) for y,p,g in rows])
        print('agreed',sum(result[f,0,b][1]==result[f,1,b][1] for f in FRAMES))
    print('same',sum(result[f,m,1][1]==result[f,m,4][1] for m in (0,1) for f in FRAMES))
    print('four serial / one batch',*[statistics.median(v for b,v in d['speed'] if b==n) for n in (4,1)])
    assert len(result)==48 and len(d['speed'])==14
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
