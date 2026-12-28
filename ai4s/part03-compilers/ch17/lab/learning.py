"""Test optimizer ownership, continuation and checkpointed backward on the complete stock model."""
from model import *
from observe import profile
from collections import Counter
import copy
def reconcile(kind,source,opt,dataset):
    m=make(kind)
    split=kind=='switch'
    transfer(m,split,source)
    r={}
    if split:
        try:m.load_state_dict(source.state_dict(),strict=True)
        except RuntimeError as err:r['rejected']=str(err)[:430]
        else:raise AssertionError
        try:optimizer(m).load_state_dict(copy.deepcopy(opt.state_dict()))
        except ValueError as err:r['rejected_opt']=str(err)
        else:raise AssertionError
        # load_state_dict can have copied compatible tensors before rejecting the rest.
        m=make(kind)
        transfer(m,split,source)
    target=optimizer(m)
    if split:migrate(m,True,target,source,opt)
    else:target.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert max(states(m,split,target,source,opt).values())==0
    ids=[id(p)for p in m.parameters()]
    records=[]
    fn=t.compile(m,backend=backend(records,True),fullgraph=True,dynamic=False)if kind=='fx'else m
    old=make();transfer(old,False,source)
    oldopt=optimizer(old);oldopt.load_state_dict(copy.deepcopy(opt.state_dict()))
    r['steps']=[]
    for i in range(2):
        truth=learn(old,old,*dataset)
        v=learn(m,fn,*dataset)
        grad={k:p.grad for k,p in old.named_parameters()}
        z=dict(outputs=compare(v[:4],truth[:4],atol=5e-5),
           grad=max(errors(m,split,grad,lambda p:p.grad,atol=5e-5)))
        oldopt.step();target.step()
        z['parameters']=max(errors(m,split,dict(old.named_parameters()),atol=3e-5))
        z['states']=states(m,split,target,old,oldopt)
        assert ids==[id(p)for p in m.parameters()]==[id(p)for p in target.param_groups[0]['params']]
        r['steps'].append(z)
    r.update(layout=describe(m,target),graphs=records)
    return r
def checkpointed(kind,segments,data,baseline):
    m=make(kind,segments)
    split=kind=='switch'
    transfer(m,split,baseline)
    on=Counter();hooks=[]
    phase='forward'
    for j,layer in enumerate(m.processor.processor_layers):
        def mark(module,inp,idx=j):
            on[f'{phase}/{idx}']+=1
        hooks.append(layer.register_forward_pre_hook(mark))
    x,e,g,q=data
    x=x.detach().requires_grad_();e=e.detach().requires_grad_()
    permanent={v.untyped_storage().data_ptr()for v in [x,e,q,g.edge_index,*m.parameters()]}
    saved={};tape=[]
    def pack(v):
        st=v.untyped_storage()
        if st.data_ptr()not in permanent and st.nbytes():saved[st.data_ptr()]=st.nbytes()
        tape.append([list(v.shape),nbytes(v)])
        return v.detach()
    with t.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
        y=m(x,e,g);loss=(y*q).sum()
    phase='backward';loss.backward()
    for h in hooks:h.remove()
    expected=learn(baseline,baseline,*data)
    grad={n:p.grad for n,p in baseline.named_parameters()}
    err=compare([y,loss,x.grad,e.grad],expected[:4],atol=5e-5)
    maxgrad=max(errors(m,split,grad,lambda p:p.grad,atol=5e-5))
    m.zero_grad(set_to_none=True)
    got,mem=profile(lambda:learn(m,m,*data),'checkpoint')
    return dict(visits=dict(on),requests=tape,saved=sum(saved.values()),alloc=mem,errors=err,grad=maxgrad)
def run(out):
    t.set_num_threads(1)
    z=version()
    src=make()
    opt=optimizer(src)
    learn(src,src,*inputs(mode='random'));opt.step()
    z['before']=describe(src,opt)
    z['resume']={}
    for k in ('manual','switch','fx'):
        t._dynamo.reset()
        r=z['resume'][k]=reconcile(k,src,opt,inputs())
        print('STATE',k,r['steps'],flush=True)
    z['checkpoints']={}
    for k in ('plain','switch'):
        for c in (0,1,2):
            r=z['checkpoints'][f'{k}_{c}']=checkpointed(k,c,inputs(),src)
            print('CHECK',k,c,r['visits'],r['saved'],r['alloc']['peak'],flush=True)
    save(out,z)
if __name__=='__main__':run(sys.argv[1])
