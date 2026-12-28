"""Randomize the competing graph inputs in the same clock window. Keep all inputs resident."""
from workload import *
from measure import timing
def main(root,seed):
    dev,wait,about=context(True)
    root=Path(root).resolve();root.mkdir()
    keys=['base','permuted','hot','f32','f40','f64']
    data={k:problem(k)for k in keys}
    truth={k:gold(v) for k,v in data.items()}
    gs={k:prepare(v,dev)for k,v in data.items()}
    z=dict(about=about,seed=seed,windows={})
    for op in ['graph','train','gather','matrix']:
        batch=8 if op in ('graph','gather')else 1
        if op=='gather':ref={k:(v[0].index_select(0,v[1]),)for k,v in data.items()}
        else:ref={k:v[:1] if op=='graph'else v[:3] if op=='train'else v[3:]for k,v in truth.items()}
        def many(fn):
            for _ in range(batch):v=fn()
            return v
        jobs={k:lambda fn=gs[k][op]:many(fn) for k in keys}
        r=timing(jobs,wait,lambda k,v:compare(v,ref[k]),seed+len(z['windows']),reps=41)
        r['batch']=batch;z['windows'][op]=r
        print('MIX',op,[(k,round(r['median'][k]/batch,3))for k in keys],flush=True)
    save(root/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
