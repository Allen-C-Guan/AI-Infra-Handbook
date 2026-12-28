"""A second process observes actual TORCH_LOGS without reusing a Dynamo cache."""
import subprocess,sys,json,re,os
from pathlib import Path
def parse(lines):
    groups={}
    for s in lines:
        if s.startswith('PROBE '):
            g=groups[s.split()[1]]=[]
        elif s.startswith('REQUEST '):
            g.append(dict(input=s.split()[1],miss=[],guards=[]))
        elif '[__recompiles]'in s and ' - 'in s:
            code=s.split('[__recompiles]')[1].split('#')[0].strip()
            g[-1]['miss'].append(re.sub(' +',' ',code))
        elif '[__guards]' in s:
            v=s.split('[__guards]')[-1].split('#')[0].strip()
            x=re.search(r'(TENSOR_MATCH|LAMBDA_GUARD|EQUALS_MATCH|DUPLICATE_INPUT|NO_TENSOR_ALIASING): (.+)',v)
            if x and ("L['" in x.group(2) or 'check_no_aliasing' in x.group(2)):
                g[-1]['guards'].append(x.group(0).rstrip())
    return groups
if __name__=='__main__':
    dest=Path(sys.argv[2])
    fn=dest.with_suffix('.raw')
    env=dict(os.environ,TORCH_LOGS='guards,recompiles,dynamic')
    with fn.open('x')as f:
        subprocess.run([sys.executable,str(Path(__file__).with_name('observe.py')),sys.argv[1],'--log'],
            env=env,stderr=f,stdout=f,check=True)
    with dest.open('x')as f:json.dump(parse(fn.read_text().splitlines()),f,indent=1)
