"""Distinct input shards, distinct upstream rows, one shared weight."""
from grid import *
def run(i,n,dev,p,seed,sync):
    cases={}
    for tag,sz in [('small',128),('field',1024)]:
        for name,nl in [('linear',False),('activation',True)]:
            cases[tag+'/'+name]=assess(i,dev,seed+sz,sync,sz,128,16,nl,False,True)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
