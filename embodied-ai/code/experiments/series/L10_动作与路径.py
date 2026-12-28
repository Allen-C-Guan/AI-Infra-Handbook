"""Action blocks, clipping, hidden paths. Checks upstream preprocessing on CPU."""
from itertools import product
from pathlib import Path
import sys,math,json
OUT=Path(__file__).resolve().parents[2]/"results/series/L10.json"


def oracle():
    # first two steps are used, third is generated but cancelled.
    ratios=[[1.5,.6],[1.1,1.1],[.5,.5]]
    def clip_positive(r):return min(r,1.2)
    tokens=[v for row in ratios[:2] for v in row]
    actions=[math.prod(row) for row in ratios]
    candidates=dict(components=sum(map(clip_positive,tokens))/4,
                    actions=sum(map(clip_positive,actions[:2]))/2,
                    prefix=clip_positive(math.prod(actions[:2])),
                    entire=clip_positive(math.prod(actions)))
    assert abs(candidates['actions']-1.05)<1e-12 and abs(candidates['prefix']-1.089)<1e-10
    # P(z) and P(a=1|z) for two hidden routes z=0,1.
    old=[[.5,.5],[.8,.2]]
    new=[[.25,.75],[.6,.4]]
    paths=[]
    for z,a in product([0,1],repeat=2):
        def joint(theta):return theta[0][z]*(theta[1][z] if a else 1-theta[1][z])
        paths.append(dict(z=z,a=a,old=joint(old),new=joint(new),ratio=joint(new)/joint(old)))
    hits=[r for r in paths if r['a']]
    clipped_path=sum(r['old']*clip_positive(r['ratio']) for r in hits)
    marginal=sum(r['new'] for r in hits)/sum(r['old'] for r in hits)
    assert abs(clipped_path-.27)<1e-10 and abs(marginal-.9)<1e-10
    rewards=[0,.2,1]
    prefix_values=[sum(.9**j*r for j,r in enumerate(rewards[:m])) for m in range(4)]
    return dict(ratios=ratios,action_ratios=actions,surrogate=candidates,paths=paths,
                endpoint_ratio_for_a1=marginal,expected_success_clipped_path=clipped_path,
                expected_success_clipped_endpoint=.5*clip_positive(marginal),
                reward_prefix=prefix_values)


def upstream(ref):
    from rlinf.algorithms.utils import preprocess_loss_inputs
    import torch
    x=torch.tensor(ref['ratios'],dtype=torch.float32)[None]
    out={}
    for level in ('token_level','action_level','chunk_level'):
        grouped=level=='chunk_level'
        a=torch.ones(1,1 if grouped else 3)
        mask=torch.tensor([[True]] if grouped else [[True,True,False]])
        res=preprocess_loss_inputs(logprobs=torch.log(.5*x),old_logprobs=torch.log(.5*torch.ones_like(x)),
              logprob_type=level,advantages=a,loss_mask=mask,
              reward_type='chunk_level' if grouped else 'action_level',single_action_dim=2)
        r=(res['logprobs']-res['old_logprobs']).exp()
        out[level]=dict(shape=list(r.shape),ratios=r.flatten().tolist(),mask=res['loss_mask'].tolist())
    return out


if __name__=='__main__':
    ref=oracle()
    snapshot='--records' in sys.argv
    actual=json.loads(OUT.read_text())['upstream'] if snapshot else upstream(ref)
    for level,flat in [('token_level',sum(ref['ratios'],[])),('action_level',ref['action_ratios']),
                       ('chunk_level',[ref['surrogate']['entire']])]:
        assert max(abs(x-y) for x,y in zip(flat,actual[level]['ratios'],strict=True))<1e-5
    if not snapshot:OUT.write_text(json.dumps(dict(oracle=ref,upstream=actual),indent=2)+'\n')
    print(ref['surrogate'],actual)
