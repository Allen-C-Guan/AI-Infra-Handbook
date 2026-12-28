"""Real process exits at three different boundaries on artificial records."""
from story import *
import subprocess
def execute(path,seed):
    path.mkdir()
    out={k:run(path/k,seed,k)for k in schedules}
    for mode in ['slot','forget']:out[mode]=run(path/mode,seed,'move',mode)
    out['faults']=faults(path/'faults',seed)
    truth=out['plain']['frames']
    for k in ('move','back'):assert out[k]['frames']==truth
    for k in ('slot','forget'):
        out[k]['errors']={tag:abs(q['x']-truth[tag]['x'])for tag,q in out[k]['frames'].items()if q!=truth[tag]}
    for cut,rc in [('before',71),('after',72),('ack',73)]:
        p=path/cut
        z=subprocess.run([sys.executable,Path(__file__).with_name('story.py'),p,str(seed),cut],timeout=45)
        assert z.returncode==rc
        out[cut]=restart(p,seed)
        out[cut]['exit']=rc
        assert out[cut]['frames']==truth
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    folder=Path(sys.argv[1]).resolve()
    result=execute(folder,int(sys.argv[2]))
    (folder/'run.json').write_text(json.dumps(result,indent=1))
