"""A paired first-order step. Both the input and the replicated channel weight need gradients."""
from operator30 import *
def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    cases={}
    for j,(s,k)in enumerate([((8,12,15),4),((24,32,64),8)]):
        cases['x'.join(map(str,s))]=case(team,dev,sync,s,seed+j,k,['pencil','pad','early','slab'],True,
            reps=13 if dev!='cpu'else 7)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
