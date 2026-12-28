"""Two-run CPU planning example. Only the measured workload/shape/training request may use it."""
from pathlib import Path
import sys,json,argparse,math

def table(files,n,order):
    if len(files)!=2:raise ValueError('two independent trials required')
    data=[json.loads(Path(f).read_text())for f in files]
    for attr in ('arch','torch','threads','backend','rounds'):
        if data[0][attr]!=data[1][attr]:raise ValueError('incompatible environments')
    groups=[next((g for g in x['groups'] if g['n']==n and g['derivative_order']==order),None)for x in data]
    if not all(groups):raise ValueError('unmeasured shape or order')
    if groups[0]['seed']==groups[1]['seed']:raise ValueError('use separate trial seeds')
    evidence=[]
    for name in groups[0]['candidates']:
        if name not in groups[1]['candidates']:continue
        pair=[x['candidates'][name]for x in groups]
        if not all(x['check']['accepted']for x in pair):continue
        evidence.append(dict(name=name,peak=max(q['memory']['peak']for q in pair),
           p90=max(q['p90']for q in pair),initial=max(q['initial']+q['wrapper_ns']/1000 for q in pair)))
    return evidence

def choose(rows,cap,steps=0,independent=True):
    if not independent:raise ValueError('point independence not certified')
    if cap<0 or steps<0:raise ValueError('nonnegative budgets required')
    qualified=[]
    for q in rows:
        if q['peak']>cap:continue
        score=q['p90'] if steps==0 else (q['initial']+(steps-1)*q['p90'])/steps
        qualified.append(dict(**q,score=score))
    return min(qualified,key=lambda q:(q['score'],q['peak'],q['name'])) if qualified else None

def replay(q,n,order):
    import torch as t
    from plans import example,run,compare,update,result
    from build import compile_at
    t.set_num_threads(1)
    m,z=example(n)
    want=run(z,m,'full',n,order)
    kind,width=q['name'].split('/')
    fn=compile_at(m,order,'directions','aot_eager') if kind=='graph' else None
    check=compare(result(m,update(m,z,kind,int(width),order,fn)),want)
    if not check['accepted']:raise ValueError('failed replay')
    return check

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cap',type=int,help='incremental CPU tensor allocation budget in bytes')
    parser.add_argument('--n',type=int,default=160)
    parser.add_argument('--order',type=int,default=2)
    parser.add_argument('--steps',type=int,default=0,help='0 for a warm request')
    parser.add_argument('--verify',action='store_true',help='requires enough space for the full oracle')
    parser.add_argument('--trials',type=Path,nargs=2)
    args=parser.parse_args()
    d=Path(__file__).resolve().parent
    rows=table(args.trials or [d.parent/'work'/f/'scan.json'for f in ('first','second')],args.n,args.order)
    chosen=choose(rows,args.cap,args.steps)
    response=dict(plan=chosen)
    if chosen and args.verify:response['verification']=replay(chosen,args.n,args.order)
    print(json.dumps(response))
if __name__=='__main__':main()
