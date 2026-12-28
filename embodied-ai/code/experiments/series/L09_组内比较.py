"""Scalar oracle versus fixed RLinf GRPO. Actor filtering is independently modelled."""
import json,math,sys,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'results/series/L09.json'


def oracle(values,size,filtering):
    if size<2 or len(values)%size:
        raise ValueError("Need whole groups of at least two")
    weights=[]
    for i in range(0,len(values),size):
        row=values[i:i+size]
        m=statistics.mean(row)
        scale=statistics.stdev(row)
        valid=not filtering or .5<=m<=4.5
        weights.extend([(x-m)/(scale+1e-6)*valid for x in row])
    return weights


def sources():
    base=[5.]*8+[0.]*8
    order=[a for i in range(8) for a in (i,i+8)]
    shuffled=[base[i] for i in order]
    yield 'hand', [1.,0.,0.,0.],4,False
    yield 'correct',base,8,False
    yield 'crossed',shuffled,8,False
    yield 'correct_filter',base,8,True
    yield 'crossed_filter',shuffled,8,True
    yield 'restored',[v for _,v in sorted(zip(order,shuffled))],8,True
    yield 'one_win',[5.]+[0.]*7,8,True
    yield 'two_groups',[5.]+[0.]*7+[0.]*7+[5.],8,True
    yield 'swap_groups',[0.]*7+[5.]*2+[0.]*7,8,True


def component(device):
    import torch
    from rlinf.algorithms.advantages import compute_grpo_advantages
    result={}
    for name,values,size,filtering in sources():
        x=torch.tensor(values,device=device).float().view(-1,size)
        mu=x.mean(dim=1)
        keep=((mu>=.5)&(mu<=4.5)) if filtering else torch.ones_like(mu,dtype=torch.bool)
        mask=keep.repeat_interleave(size).reshape(1,-1)
        adv,ret=compute_grpo_advantages(rewards=x,loss_mask=mask,group_size=size)
        assert ret is None
        result[name]=dict(adv=adv.flatten().cpu().tolist(),groups=int(keep.sum()))
    return result


if __name__=='__main__':
    records='--records' in sys.argv
    samples=({dev:component(dev) for dev in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
             if not records else json.loads(OUT.read_text())['component'])
    ref={}
    for name,values,size,filtering in sources():
        ref[name]=oracle(values,size,filtering)
        for measured in samples.values():
            assert max(abs(x-y) for x,y in zip(measured[name]['adv'],ref[name],strict=True))<3e-5
    assert not any(ref['restored']) and all(ref['crossed_filter'])
    assert ref['two_groups']==ref['swap_groups'][8:]+ref['swap_groups'][:8]
    for items,group in [([1],1),([1,2,3],2)]:
        try:
            oracle(items,group,True)
        except ValueError:
            continue
        raise AssertionError('bad group accepted')
    info={str(p):{str(g):1-p**g-(1-p)**g for g in (2,4,8,16,32)}
          for p in (.01,.1,.5,.9)}
    result=dict(reference=ref,component=samples,mixed_probability=info)
    if not records:OUT.write_text(json.dumps(result,indent=2)+'\n')
    print('L09',list(samples),[round(ref[name][0],6) for name in ref])
