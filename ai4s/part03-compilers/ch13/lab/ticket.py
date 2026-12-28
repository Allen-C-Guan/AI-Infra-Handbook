"""Assemble a reader-visible handoff from recorded decisions. No PyTorch import."""
from pathlib import Path
import json,sys
def build(root):
    def load(k):return json.loads((root/(k+'.json')).read_text())
    trials={k:load(k) for k in ['eager','capture','inductor']if (root/(k+'.json')).exists()}
    tests={}
    for name in ['inferred','guarded','tensor_if','declared','checked_size','compact']:
        stats={}
        for mode,v in trials.items():
            for opt,r in v['runs'][name].items():
                first=r['results'][0]
                err=first.get('error')
                stats[mode+'/'+opt]=dict(issued=len(r['graphs']),executed=[z['id']for z in r['calls']],
                    answer=first.get('values'),matches=[z.get('matched') for z in r['results']],
                    failure=err['type'] if err else None,origin=err['user']if err else None,
                    detail=err['reason']if err else None)
        tests[name]=stats
    matrix={}
    for mode in trials:
        q=load('repair-'+mode)
        matrix[mode]={}
        for name in ['plan','cond','where','bucket','custom']:
            z=q[name];runs=z['results']
            matrix[mode][name]=dict(issued=len(z['graphs']),accepted=[r['key']for r in runs if not r['train']and r.get('ok')],
                rejected=[r['key']for r in runs if 'error'in r],
                gradients=[r['key']for r in runs if 'grad'in r],
                failures=[r for r in runs if 'grad_error'in r or 'failure'in r])
    return dict(torch=trials['capture']['torch'],revision=trials['capture']['revision'],capture_settings=trials['capture']['config'],
        request=load('sample')['tail'],sequence=['tail','last','tail','one'],trials=tests,repairs=matrix)
if __name__=='__main__':
    with Path(sys.argv[2]).open('x')as f:json.dump(build(Path(sys.argv[1])),f,indent=1)
