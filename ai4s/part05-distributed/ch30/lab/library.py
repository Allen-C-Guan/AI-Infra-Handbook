"""Build and run the four-rank FFTW MPI case. The recorded MPI bytes are not wire traffic."""
import os,sys,subprocess,hashlib
from layout import *
def run(d):
    work=Path(d).resolve()
    work.mkdir()
    base=Path(os.environ['FFTW_ROOT']).resolve()
    src=Path(__file__).resolve().with_name('slabs.c')
    subprocess.run(['mpicc','-O2','-Wall','-I'+str(base/'include'),str(src),
        '-L'+str(base/'lib'),'-Wl,-rpath,'+str(base/'lib'),'-lfftw3f_mpi','-lfftw3f','-lm','-o','probe'],cwd=work,check=True)
    with (work/'events.txt').open('x')as f:
        subprocess.run(['mpiexec','-n','4','./probe'],cwd=work,stdout=f,check=True,timeout=180)
    cases={}
    for line in (work/'events.txt').read_text().splitlines():
        row=line.split()
        assert len(row)==30
        x,y,z,swap,i,*s=map(int,row[:10])
        p,t,a,b,n=s
        create,energy,err,restore,filtered,wrong=map(float,row[10:16])
        name=f'{x}-{y}-{z}-{swap}'
        if name not in cases:
            cases[name]=dict(shape=[x,y,z],turned=bool(swap),plan=(work/('plan-'+name+'.txt')).read_text(),ranks=[])
        logs=[]
        for j in (16,23):
            fixed,vary,pairs,*counts=map(int,row[j:j+7])
            logs.append(dict(fixed=fixed,vary=vary,pairs=pairs,bytes=counts,remote=sum(counts)-counts[i]))
        assert n>=max(p*y,a*x)*(z//2+1)
        assert max(err,restore,filtered)<1e-5
        cases[name]['ranks'].append(dict(rank=i,x=p,x0=t,y=a,y0=b,allocate=n,planning_us=create,
          norm=energy,fft=err,identity=restore,average=filtered,wrong=wrong,mpi=logs))
    assert len(cases)==8
    for v in cases.values():
        rs=v['ranks']
        assert [r['rank']for r in rs]==list(range(4))
        v['remote']=[sum(r['mpi'][j]['remote']for r in rs)for j in range(2)]
    dump(work/'fftw.json',dict(source=hashlib.sha256(src.read_bytes()).hexdigest(),cases=cases))
if __name__=='__main__':run(sys.argv[1])
