"""Run the pinned upstream CPU integration tests and the CPU PI0.5 subset of library tests."""
import os,sys,json,hashlib,subprocess,tarfile,tempfile,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.cache/follow'
OUT=ROOT/'results/advanced/L26-apx.json'
REV='5f8f684f55b62afb460944ca4ff07548071a7415'
DIGEST='e21ba14156bf7ed13b182a268cdce354d0aa2b0ac3988e9e338fd684ca8a98db'

def collect():
    assert os.environ.get('APX_REV')==REV,'source common/advanced/rust.sh first'
    dst=Path(os.environ['APX_ROOT'])
    bundle=CACHE/'apx.tar.gz'
    if not bundle.exists():
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','180',
              'https://codeload.github.com/infinigence/ApxInf/tar.gz/'+REV,'-o',str(bundle)],check=True)
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==DIGEST
    if not dst.is_dir():
        with tarfile.open(bundle) as a:a.extractall(CACHE,filter='data')
    src=json.loads((ROOT/'fixtures/advanced/apx.json').read_text())
    for k,rec in src['files'].items():
        assert hashlib.sha256((dst/k).read_bytes()).hexdigest()==rec['sha256']
    data={'rev':REV,'cargo':subprocess.check_output(['cargo','--version'],text=True).strip()}
    for scope,flags in [('integration',['--test','cpu_pi05']),('library',['--lib','cpu_pi05::'])]:
        args=['cargo','test','--locked','-p','apxinf-model',*flags]
        with (CACHE/('apx-'+scope+'.log')).open('w') as log:
            text=subprocess.check_output(args,cwd=dst,stderr=log,text=True)
        data[scope]=dict(cmd=args,passed=sorted(re.findall('^test (.+?) \\.\\.\\. ok$',text,re.M)),
                         summary=next(r for r in text.splitlines() if r.startswith('test result:')))
    return data

if __name__=='__main__':
    frozen='--records' in sys.argv
    d=json.loads(OUT.read_text()) if frozen else collect()
    assert d['rev']==REV
    for key,n in [('integration',5),('library',12)]:
        assert len(d[key]['passed'])==n and f'{n} passed; 0 failed' in d[key]['summary']
        print(key,d[key]['summary'])
    assert 'cpu_checkpoint_matches_independent_reference' in d['integration']['passed']
    assert 'cpu_pi05::model::tests::intermediate_stages_match_independent_reference' in d['library']['passed']
    if not frozen:OUT.write_text(json.dumps(d,indent=2)+'\n')
