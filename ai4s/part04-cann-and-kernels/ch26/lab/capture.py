"""Application run by msprof. Mark each submission by its position and expected program name."""
from trials import *

def child(root,seed,path):
    dev,wait,meta=setup(True)
    lib=load_bridge(path)
    note=[];groups={};answer={}
    for name in ('even','skew','hot'):
        data,gold=fill(dev,name,2048,2)
        request=jobs(candidates(data,name),data)['front']
        groups[name]=request;answer[name]=gold
    rng=random.Random(seed)
    for i in range(7):
        for group in ('skew','even','hot'):
            keys=['whole','rotate','split','page','serial','two','lookahead','barrier']
            rng.shuffle(keys)
            for key in keys:
                y=groups[group][key]();wait()
                verify(y,answer[group])
                note.append([i,group,key])
                del y
    save(Path(root)/'order.json',dict(sequence=note,about=meta,lib=lib))
if __name__=='__main__':child(sys.argv[1],int(sys.argv[2]),sys.argv[3])
