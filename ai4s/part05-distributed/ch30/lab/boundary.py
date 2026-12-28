"""Separate caller layout from the algorithm's native entry and exit."""
from operator30 import *
def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    cases={}
    for j,shape in enumerate(((16,24,32),(32,48,126),(64,96,128),(64,96,16),(16,24,512))):
        for old in (False,True):
            key='x'.join(map(str,shape))+('/x'if old else '/xy')
            cases[key]=case(team,dev,sync,shape,seed+j,shape[2]//2+1,
                ['slab','pencil'],False,old,19 if dev!='cpu'else 7)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
