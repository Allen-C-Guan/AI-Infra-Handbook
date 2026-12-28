"""Index the actual CPU records and the separately prepared converter input.
A missing trace or an unsuccessful route is never a zero-duration sample.
"""
import json,sys
from pathlib import Path

def table(folder):
    def read(name):return json.loads((folder/(name+'.json')).read_text())
    data=[]
    groups=[('mesh','implicit','implicit','all rows'),('mesh','explicit','explicit','all rows'),
      ('mesh','deliver','deliver','rows plus edges'),('fft','fft8','fft8','reconstructed field'),
      ('training','pin','pin','loss plus parameter gradient'),('time','last','last','last frame'),
      ('time','history','history','last frame and series'),('time','stop','predicate','one conditional step')]
    air=read('air')['cases']
    for file,key,route,scope in groups:
        sample=read(file)[key]
        expected=sample['outputs'][0]
        entry=dict(case=key,contract=scope,input=sample['inputs'][0]['digest'],output=expected['digest'])
        def add(platform,point,observed,proof,change,wait=None,stream=None,activity=None):
            data.append(dict(**entry,platform=platform,stage=point,observation=observed,source=proof,
                     scope_change=change,stream=stream,completion=wait,device_activity=activity))
        code=file+'.json#'+key
        add('CPU','capture',[g['ops'] for g in sample['graphs']],code+'.graphs',
            'only the primal/user loss' if key=='pin' else 'across both branches' if key=='stop' else None)
        add('CPU','lower',[[p['role'],p['pre_groups'],p['post_groups'],[c[1]for c in p['calls']]]
             for p in sample['programs']],code+'.programs','all captured programs')
        add('CPU','run',sample['events'],code+'.events','first input only','synchronous CPU return')
        for platform in ('CUDA','NPU'):
            add(platform,'run',None,None,'pending on corresponding hardware')
        ge=air[route]
        note={'pin':'explicit grad_and_value with [gradient,loss]; parameter requires_grad flags differ',
              'stop':'predicate subgraph only; it returns [bool,state]'}.get(key,'independent make_fx input to direct converter')
        if key=='pin':assert ge['cpu']['values']==expected['values'][::-1]
        elif key!='stop':assert ge['cpu']['values']==expected['values']
        add('GE','translate',dict(input_ops=ge['fx'],translated=len(ge['steps']),error=ge['error'],
            completed_ge_nodes=len(ge['ge']) if not ge['error']else None,host_output=ge['cpu']['digest']),
            'air.json#cases.'+route,note)
    return data

if __name__=='__main__':
    data=table(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x')as f:json.dump(data,f,indent=1)
    print(len(data),'positions')
