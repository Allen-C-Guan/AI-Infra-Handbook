"""Three selection rules, identical user streams. All synthetic clocks are labelled."""
from dispatch import *
def sets():
    return [('nine',nine(),dict(age=1)),('other_due',[replace(x,due=4 if x.key.request=='A' else 5)for x in nine()],dict(age=1)),
            ('two',mixed(),{}),('three',mixed(),dict(cap=3)),('single',mixed(),dict(cap=1)),
            ('four',mixed(),dict(cap=4)),('bucket',mixed(),dict(bucket=True)),('less',mixed(),dict(allowance=4)),
            ('short',compact(),{}),('reverse',compact(True),{}),('steady',same(),{}),
            ('shape',buckets(),{}),('padded',buckets(),dict(bucket=True)),
            ('volume',mixed(),dict(clock='volume')),('ten',stream(10),dict(cap=1)),('unfair',stream(10),dict(cap=1,age=99))]
def check_signature():
    out={}
    x=compact()[0]
    for attr,new in dict(model='other',version='v2',device='elsewhere',precision='fp64',layout='tile',
                         grad='input',interface='attempt',calls=3,scale=-2).items():
        y=replace(x,key=Key('Z',0),**{attr:new})
        pair=replay([x,y],'fill')['batches'][0]['plan']
        out[attr]=pair
        assert len(pair)==(2 if attr=='scale'else 1)
    return out
def review():
    curves=[]
    for n in (0,2,4,6,10,16,22):
        for age in (1,2,3,99):
            v=replay(stream(n),'age',age=age,cap=1)
            row=v['rows']['L0']
            curves.append([n,age,row['end'],row['longest'],row['preempt'],v['passed']])
    return dict(traces={k:{policy:replay(work,policy,**cfg)for policy in policies}for k,work,cfg in sets()},
                curves=curves,compatibility=check_signature())
if __name__=='__main__':
    import json,sys
    with open(sys.argv[1],'x')as f:json.dump(review(),f,indent=1)
