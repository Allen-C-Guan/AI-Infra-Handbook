"""Run each case in a fresh process with a private work directory."""
from plan import *
import subprocess as sp

def main(root,dev,wait,seed):
    assert dev=='cpu'
    binary=Path(sys.argv[3]).resolve();base=Path(os.environ["ASCEND_HOME_PATH"])/'tools'
    out={}
    for label,chip in [('ascend910B1','Ascend910B1'),('ascend950pr_9599','Ascend950PR_9599')]:
        f=binary/'cpu'/('cpu_'+label)
        libs=[base/'tikicpulib/lib'/chip,base/'simulator'/chip/'lib',base/'tikicpulib/lib']
        env=dict(os.environ,LD_LIBRARY_PATH=os.pathsep.join([*map(str,libs),os.environ.get('LD_LIBRARY_PATH','')]))
        series=out[chip]=dict(binary=sha(f.read_bytes()),cases=[])
        for i,name in enumerate(PATTERNS):
            for mode in range(6):
                for split in range(1 if mode==5 else 2):
                    copies=1 if i!=1 else 3
                    args=(i,mode,split,copies,int(i==1 and mode!=5))
                    sub=root/f'{chip}-{i}-{mode}-{split}'
                    sub.mkdir()
                    with (sub/'run.log').open('xb') as h:
                        sp.run([str(f),*map(str,args)],cwd=sub,env=env,stdout=h,stderr=sp.STDOUT,timeout=90,check=True)
                    data=(sub/'run.log').read_bytes()
                    l,=[s for s in data.decode(errors='replace').splitlines()if 'MATCH ' in s]
                    vals=l.split('MATCH ')[1].split()
                    assert list(map(int,vals[:8]))==[*args,296*copies,5180*copies,320]
                    expected=reference((t.tensor([((k*13+7)%31-15)/8 for k in range(copies*5180)]).view(-1,37),
                        t.tensor(receiver(boundaries(name),copies)),t.zeros((copies*8,37))))[0]
                    assert list(map(float,vals[-2:]))==[float(expected[5,0]),float(expected[-1,-1])]
                    series['cases'].append(dict(args=args,match=vals,sha=sha(data)))
            print('checked',label,name,flush=True)
    return dict(targets=out)
if __name__=='__main__':serial(main)
