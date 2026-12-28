"""Retain only the facts used in the chapter. No model, weights or data are required."""
from pathlib import Path
import json,sys,hashlib,urllib.request
base=Path(__file__).resolve().parent
rev='dfea490b1e7b6545eb5c8b7a4ff9b05021cba098'
tag='eos_n260_ngc23.09_pytorch'
system=f'NVIDIA/systems/{tag}.json'
path=lambda i:f'NVIDIA/results/{tag}/strong/openfold/result_{i}.txt'
url='https://raw.githubusercontent.com/mlcommons/hpc_results_v3.0/'+rev+'/'
def sha(b):return hashlib.sha256(b).hexdigest()
def load(file):return json.loads(Path(file).read_text())
def save(file,obj):
    with Path(file).open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
info={'global_batch_size','target_avg_lddt_ca_value','precision','train_samples','eval_samples','initial_training_dataloader_type',
      'val_every_iters','number_of_ranks','submission_platform','number_of_nodes','accelerators_per_node','submission_division',
      'train_sequence_crop_size','init_checkpoint_sha256sum','val_max_sequence_length','train_max_pdb_release_date',
      'val_min_cameo_submission_date','val_max_cameo_submission_date'}
window={'init_start','init_stop','run_start','run_stop','staging_start','staging_stop','epoch_start','epoch_stop',
        'eval_start','eval_stop','eval_accuracy'}
class BadLog(ValueError):pass
def need(v,msg):
    if not v:raise BadLog(msg)
def parse(blob,i):
    facts={};rows=[]
    for line,data in enumerate(blob.decode().splitlines(),1):
        need(data.startswith(':::MLLOG '),'unexpected format')
        q=json.loads(data[9:])
        k=q['key'];m=q['metadata'];u=q['value']
        if k in info:
            need(k not in facts,'duplicate fact '+k)
            facts[k]=[line,u]
        if k not in window:continue
        need(m.get('instance',0)==0,'other instance')
        rows.append([line,k,q['time_ms'],m.get('epoch_num'),m.get('status')if k=='run_stop'else u])
    need(set(facts)==info,'missing facts')
    return dict(index=i,file=path(i),sha256=sha(blob),length=line,facts=facts,events=rows)
def extract(folder):
    blob=(folder/system).read_bytes();v=json.loads(blob)
    host={k:v[k]for k in ['submitter','division','system_name','number_of_nodes','accelerators_per_node',
         'accelerator_model_name','accelerator_memory_capacity','accelerator_interconnect','host_networking','framework']}
    host.update({k:v['other_software_stack'][k]for k in ['nccl_version','cuda_version']})
    return dict(commit=rev,system=dict(file=system,sha256=sha(blob),facts=host),
        runs=[parse((folder/path(i)).read_bytes(),i)for i in range(10)])
def fetch(d):
    d.mkdir()
    for k in [system]+[path(i)for i in range(10)]:
        p=d/k;p.parent.mkdir(parents=True,exist_ok=True)
        data=urllib.request.urlopen(urllib.request.Request(url+k,headers={'User-Agent':'Course-Log-Audit'}),timeout=30).read()
        with p.open('xb')as f:f.write(data)
if __name__=='__main__':
    folder=Path(sys.argv[1])
    if '--fetch'in sys.argv:fetch(folder)
    facts=extract(folder)
    if '--record'in sys.argv:save(base/'public.json',facts)
    else:need(facts==load(base/'public.json'),'source or extraction differs')
    print('Verified',rev,len(facts['runs']),'logs and one system record')
