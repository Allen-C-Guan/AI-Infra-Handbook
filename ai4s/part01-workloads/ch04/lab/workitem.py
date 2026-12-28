"""Optional direct observation of the upstream Earth2Studio work module, from a verified local file."""
from pathlib import Path
import importlib.util,importlib.metadata,hashlib,json,sys
import numpy as np
EXPECTED='42a7fdcced7392b235a0c4cac52842dcb5d59a2fbca0d3980530d523b09996ab'

def main(path,target):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=EXPECTED:raise ValueError('work.py does not match the inspected file')
    spec=importlib.util.spec_from_file_location('upstream_work',path)
    pkg=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=pkg
    spec.loader.exec_module(pkg)
    starts=[np.datetime64('2020-01-01T00'),np.datetime64('2020-01-01T12')]
    horizon=np.timedelta64(24,'h')
    rows={}
    for k in (1,2,3):
        items=pkg.work_items(starts,horizon,members=[3,7,9],member_batch=k)
        member=7
        g=next(i for i in items if i.time==starts[0] and member in i.member_ids)
        rows[str(k)]=dict(tasks=[(str(i.time),list(i.member_ids)) for i in items],
            per_rank=[len(pkg.distribute_work(items,r,3)) for r in range(3)],
            group_head=g.member_ids[0],
            individual_seed=pkg.member_seed(91,starts[0],member),
            head_seed=pkg.member_seed(91,starts[0],g.member_ids[0]))
    try:pkg.work_items(starts,horizon,members=[3,7,7])
    except ValueError as e:bad=str(e)
    else:raise AssertionError
    assert rows['2']['per_rank']==[2,1,1]
    with target.open('x')as f:json.dump(dict(revision='afcd58c7bfc7cd7397d16874af9c9b5464c61dc8',
        sha256=digest,loguru=importlib.metadata.version('loguru'),groups=rows,duplicate=bad),f,indent=2)
    print(rows['2'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
