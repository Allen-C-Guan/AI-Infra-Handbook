"""Cross-check matched controls, order-sensitive and permutation-invariant contracts."""
from specimen import *
from ownership import versions
from observe import probe,examples
def neighborhood(xs):
    a,b=xs[:2]
    p,u,v=b;_,i,j=a
    k=(work(*b)-work(p,i,j)).abs().argmax().item()
    def lines(i,j):
        return [dict(src=int(s),delta=(p[s]-p[k]).tolist(),value=(p[s]-p[k]).square().sum().item())
                for s in i[j==k]]
    return dict(target=k,old=lines(i,j),actual=lines(u,v))
def control():
    p,i,j=examples()['base']
    big=p.new_zeros(20)
    wide=big.as_strided(p.shape,(5,2),0)
    wide.copy_(p)
    shifted=big.new_zeros((5,2))[1:];shifted.copy_(p)
    both=probe([('original',(p,i,j)),('offset',(shifted,i,j)),('stride',(wide,i,j))],'static')
    k=i.clone()
    same=probe([('two objects',(p,i,k)),('same object',(p,i,i)),('independent again',(p,i,k))],'static')
    return dict(layout=both,identity=same)
def motion():
    # Integer coordinates in units of 1/8, strictly less than the physical cutoff.
    cutoff=8;skin=4
    def neighbors(p,c):return [(k,j)for k,x in enumerate(p)for j,y in enumerate(p)if k<j and abs(x-y)<c]
    start=[0,9,22]
    cand=neighbors(start,cutoff+skin)
    samples=[]
    for p in (start,[1,8,22],[1,10,21],[0,12,19]):
        dist=max(abs(x-y)for x,y in zip(start,p))
        exact=neighbors(p,cutoff)
        retained=[pair for pair in cand if pair in exact]
        samples.append(dict(points=p,delta=dist,can_reuse=2*dist<skin,true=exact,from_old=retained,
           values=[(p[k]-p[j])**2 for k,j in retained]))
    return dict(start=start,cutoff=cutoff,skin=skin,candidates=cand,events=samples)
def physical():
    p,i,j=versions()['base']
    # Non-constant per-slot metadata must travel with the permutation.
    weight=t.tensor([[1.],[2.],[3.],[4.]])
    perm=t.tensor([3,2,0,1])
    def msg(tail,head,w):
        return p.new_zeros((4,1)).index_add(0,head,w*geometry(p,tail,head)).flatten().tolist()
    return dict(base=msg(i,j,weight),together=msg(i[perm],j[perm],weight[perm]),alone=msg(i[perm],j[perm],weight))
def main(root,out):
    t.set_num_threads(1)
    xs=inputs(root,2)
    dump(out,dict(near=neighborhood(xs),control=control(),motion=motion(),weights=physical()))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
