"""msprof application mode. Run only after the matching tests without instrumentation."""
from clocks import *
import subprocess as sp
mapping=dict(whole=['ReceiverTree'],rotate=['ReceiverTree'],split=['ReceiverTree','JoinFour'],
    page=['ReceiverPage'],serial=['ReceiverOne'],two=['ReceiverTwo'],lookahead=['ReceiverAhead'],barrier=['ReceiverFence'])
def extract(path):
    order=load(path/'order.json')
    summary,=path.rglob('op_summary*.csv')
    ops={y for a in mapping.values()for y in a}
    with summary.open() as f:
        rows=[row for row in csv.DictReader(f)if row['OP Type']in ops]
    rows.sort(key=lambda r:D(r['Task Start Time(us)'].strip()))
    index=0;records=[]
    for turn,pattern,tag in order['sequence']:
        group=[]
        for want in mapping[tag]:
            row=rows[index];index+=1
            assert row['OP Type']==want and row['Task Type']=='AI_VECTOR_CORE'
            group.append({k:v.strip()for k,v in row.items() if k.startswith('aiv_') or k in
                ('Task Duration(us)','Task Start Time(us)','Task ID','Stream ID','Block Num','OP Type')})
        records.append(dict(turn=turn,pattern=pattern,tag=tag,tasks=group))
    assert index==len(rows)==189 and len(records)==168
    return dict(records=records,csv=sha(summary.read_bytes()),order=order)
def launch(root,binary,seed):
    data={}
    for tag,name in [('pipe','PipeUtilization'),('memory','Memory')]:
        p=root/tag;p.mkdir()
        program=[sys.executable,'-u',str(Path(__file__).with_name('capture.py').resolve()),str(p),str(seed),str(binary)]
        if any(' 'in f for f in program):raise ValueError('choose a path without spaces for msprof')
        sp.run(['msprof','--application='+' '.join(program),'--output='+str(p),
             '--ai-core=on','--aic-metrics='+name,'--task-time=on'],check=True)
        data[tag]=extract(p)
    return data
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();root.mkdir()
    save(root/'result.json',launch(root,Path(sys.argv[3]).resolve(),int(sys.argv[2])))
