"""Separate control for a trusted non-negative [2,E] list.
Only used in the two closed edge programs after validating the host data.
"""
import torch as t
from operator import getitem
from torch.fx import Node
from rewrite import backend,snapshot
def normalise(gm,examples,log):
    graph=gm.graph
    found=[]
    for n in graph.nodes:
        if n.target is not getitem:continue
        x,i=n.args
        if not(isinstance(i,Node)and i.target is getitem):continue
        ix,r=i.args
        if not(type(r)is int and r in (0,1)and ix.op=='placeholder'):continue
        val=ix.meta.get('example_value')
        if not(isinstance(val,t.Tensor) and val.ndim==2 and val.dtype==t.long and val.shape[0]==2):continue
        found.append((n,x,i,ix,r))
    if len(found)!=2 or found[0][3]is not found[1][3] or [v[-1] for v in found]!=[0,1]:
        raise ValueError('an experiment outside the verified edge-only pair')
    for old,x,i,_,_ in found:
        with graph.inserting_before(old):
            v=graph.call_function(t.index_select,(x,0,i))
        old.replace_all_uses_with(v)
        graph.erase_node(old)
    graph.lint();gm.recompile()
    log[-1]['selected']=2
def closed(records,enabled,target,select=False,detail=True):
    def consume(gm,inputs):
        if select:
            normalise(gm,inputs,records)
            if detail:records[-1]['sent']=snapshot(gm)
        return target(gm,inputs)
    return backend(records,enabled,consume,detail=detail)
