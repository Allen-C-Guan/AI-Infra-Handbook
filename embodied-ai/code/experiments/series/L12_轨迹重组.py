"""Two instrumented checks: offline audit and real ChunkJoiner on controlled fragments."""
from pathlib import Path
import statistics
import json,sys
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/series'


def episode_checks():
    a=[json.loads((S/'libero'/f'member{i}.json').read_text()) for i in range(8)]
    assert {v['member'] for v in a}==set(range(8))
    assert len({v['image'] for v in a})==len({v['initial'] for v in a})==1
    blocks=[b for e in a for b in e['blocks']]
    ends=[e['blocks'][-1]['m'] for e in a]
    for e in a:
        assert sum(b["m"] for b in e['blocks'])==e["steps"]
        for j,b in enumerate(e['blocks']):
            assert b['j']==j and 0<b['m']<=8
            assert len(b['feedback'])==b['m']
            assert len(b['old'])==len(b['ids'])==len(b['cmd'])==8
            assert all(len(x)==7 for x in b['ids'])
            if j<len(e['blocks'])-1:
                assert b['m']==8
        assert e['success']==e['blocks'][-1]['feedback'][-1]['success']
    lengths=[e['steps'] for e in a]
    return dict(steps=lengths,m_final=ends,success=[int(e['success']) for e in a],
                executed=sum(lengths),planned=len(blocks)*8,
                block_count=len(blocks),unique_initial_tokens=len({tuple(sum(e['blocks'][0]['ids'],[])) for e in a}),
                calls_total=sum(b['pred_s'] for b in blocks),env_total=sum(b['env_s'] for b in blocks),
                calls_p50=statistics.median(b['pred_s'] for b in blocks),
                window_total=sum(e["elapsed_s"] for e in a))


def assembly():
    import torch
    from rlinf.data.schema.embodied_types import TrajectoryKey,TrajectorySource,EnvTransition,EnvPart,PolicyPart,PolicyOutput
    from rlinf.data.schema.embodied_trajectory import ChunkJoiner
    from rlinf.algorithms.utils import preprocess_embodied_advantages_inputs
    def make(side,k,start,size,reset=True):
        src=TrajectorySource(key=TrajectoryKey(step_id=7,epoch_id=1,env_rank=0,stage_id=0,chunk_id=k),
                             size=size,offset=start)
        ids=torch.arange(start,start+size)[:,None]+k*10
        if side=='P':
            return PolicyPart(sources=[src],obs={'slot':ids},
                              output=PolicyOutput(forward_inputs={'token':ids.clone()}))
        return EnvPart(sources=[src],transition=EnvTransition(rewards=ids.float()),
                       initial_transition=EnvTransition() if not k and reset else None)
    j=ChunkJoiner(4)
    seq=[('P',0,2,2),('E',1,0,4),('E',0,0,4),('P',1,0,4),('P',0,0,2)]
    out=[]
    for event,part in enumerate(seq,1):
        for x in j.push(make(*part)):
            slot=x.policy.obs['slot'].flatten()
            assert torch.equal(slot.float(),x.env.transition.rewards.flatten())
            out.append([event,x.key.chunk_id,slot.tolist()])
            j.acknowledge(x.key)
    assert out==[[4,1,[10,11,12,13]],[5,0,[0,1,2,3]]]
    issues={}
    for mode in ('no_initial','overlap'):
        j=ChunkJoiner(4)
        try:
            if mode=='no_initial':
                j.push(make('P',0,0,4))
                j.push(make('E',0,0,4,False))
            else:
                j.push(make('P',0,0,2))
                j.push(make('P',0,1,2))
        except ValueError as err:
            issues[mode]=str(err)
    assert len(issues)==2
    x=torch.tensor([[[0.,1.],[10.,11.]],[[2.,3.],[12.,13.]]])
    y=preprocess_embodied_advantages_inputs(rewards=x,dones=torch.zeros(3,2,2,dtype=torch.bool),
            loss_mask=torch.ones_like(x,dtype=torch.bool),loss_mask_sum=None,values=None,
            reward_type='action_level',adv_type='grpo')
    assert y['rewards'].tolist()==[[0,10],[1,11],[2,12],[3,13]]
    return dict(sequence=seq,arrival=out,issues=issues,correct=y['rewards'].tolist(),
                wrong=x.reshape(4,2).tolist())


if __name__=='__main__':
    frozen='--records' in sys.argv
    target=S/'L12.json'
    result=dict(episodes=episode_checks(),component=json.loads(target.read_text())['component'] if frozen else assembly())
    if frozen:
        assert result==json.loads(target.read_text())
    else:
        target.write_text(json.dumps(result,indent=2)+'\n')
    print(result)
