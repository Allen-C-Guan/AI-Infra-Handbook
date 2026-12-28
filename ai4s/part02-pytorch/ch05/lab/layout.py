"""Storage IDs are local to one run. Raw addresses are retained only to test relative offsets."""
import torch,sys,json
from pathlib import Path
from torch.profiler import profile,ProfilerActivity,record_function
from batch import pack,samples,run

def trace():
    root=torch.arange(24,dtype=torch.float32)
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True,profile_memory=True)as p:
        with record_function('layout/slice'):part=root[4:16]
        with record_function('layout/view'):q=part.view(3,4)
        with record_function('layout/swap'):tr=q.transpose(0,1)
        with record_function('layout/expand'):e=tr.expand(2,4,3)
        with record_function('layout/compact'):c=e.contiguous()
        with record_function('layout/again'):c2=c.contiguous()
        with record_function('layout/flat'):flat=tr.reshape(-1)
    obs=[root,part,q,tr,e,c,c2,flat];memo={};data={}
    for label,t in zip(['root','slice','view','transpose','expand','contiguous','again','flat'],obs):
        st=t.untyped_storage()
        ptr=st.data_ptr()
        data[label]=dict(storage=memo.setdefault(ptr,len(memo)),shape=list(t.shape),
            stride=list(t.stride()),offset=t.storage_offset(),storage_bytes=st.nbytes(),
            logical=t.numel()*t.element_size(),first_delta=t.data_ptr()-ptr,contig=t.is_contiguous())
        assert t.data_ptr()-ptr==t.storage_offset()*t.element_size()
    assert c2 is c and c.data_ptr()!=e.data_ptr()
    assert tr[2,1]==e[1,2,1]==c[1,2,1]==10
    try:tr.view(-1)
    except RuntimeError as err:failure=str(err)
    else:raise AssertionError
    assert flat.tolist()==[4,8,12,5,9,13,6,10,14,7,11,15]
    x=torch.arange(12).reshape(3,4)[:,::2]
    assert not x.is_contiguous() and x.view(-1).stride()==(2,)
    spans=[dict(op=v.name,bytes=v.cpu_memory_usage,own=v.self_cpu_memory_usage,
                parent=v.cpu_parent.name if v.cpu_parent else None)
           for v in p.events() if v.name.startswith('layout/') or v.name in
           ('aten::clone','aten::empty','aten::copy_','aten::contiguous','aten::reshape')]
    return dict(path=data,flat=flat.tolist(),view_error=failure,regular_stride=x.stride(),events=spans)

def masks(size=4,batch=2,heads=3):
    table=torch.arange(size*size,dtype=torch.float32).view(size,size)
    valid=torch.ones(batch,1,1,size,dtype=torch.bool)
    valid[0,0,0,1]=False
    valid[1,0,0,2]=False
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True,profile_memory=True)as p:
        with record_function('mask/view'):
            both=table.expand(batch,heads,-1,-1)
        with record_function('mask/full'):
            full=both.masked_fill(~valid,0.)
        with record_function('mask/group'):
            compact=table.view(1,1,size,size).masked_fill(~valid,0.)
        with record_function('mask/expand'):
            shared=compact.expand(-1,heads,-1,-1)
        with record_function('mask/merge'):
            flat=shared.reshape(batch*heads,size,size)
    assert torch.equal(full,shared) and torch.equal(flat,full.flatten(0,1))
    def info(x):
        return dict(shape=x.shape,stride=x.stride(),bytes=x.untyped_storage().nbytes())
    assert compact.data_ptr()==shared.data_ptr()!=flat.data_ptr()
    assert both.data_ptr()==table.data_ptr()!=full.data_ptr()
    assert full[0,0,0,1]!=full[1,0,0,1] and full[0,0,0,2]!=full[1,0,0,2]
    return dict(tables={k:info(x)for k,x in [('input',table),('view',both),('full',full),
                ('group',compact),('shared',shared),('merged',flat)]},
                current={v.name:v.cpu_memory_usage for v in p.events()if v.name.startswith('mask/')},
                first_row=full[:,0,0,:4].tolist())

def representations():
    # A chain of length 9 supplies 5 complex bins; retain the original length for inverse.
    src=torch.arange(9,dtype=torch.float32)
    freq=torch.fft.rfft(src)
    pair=torch.view_as_real(freq)
    r=torch.view_as_complex(pair)
    assert r.data_ptr()==freq.data_ptr()==pair.data_ptr()
    torch.testing.assert_close(torch.fft.irfft(r,n=9),src)
    bad={}
    for tag,x in [('offset',torch.arange(11,dtype=torch.float32)[1:].view(5,2)),
                  ('stride',torch.arange(10,dtype=torch.float32).view(2,5).t()),
                  ('row',torch.arange(15,dtype=torch.float32).view(5,3)[:,:2])]:
        try:torch.view_as_complex(x)
        except RuntimeError as e:bad[tag]=dict(shape=x.shape,stride=x.stride(),offset=x.storage_offset(),error=str(e))
        else:raise AssertionError
    # Copy x[component pair] with an odd offset to independent, aligned storage.
    u=torch.arange(11,dtype=torch.float32)[1:].view(5,2)
    assert u.contiguous()is u
    z=torch.view_as_complex(u.clone(memory_format=torch.contiguous_format))
    assert z[0]==1+2j
    # Two independent vectors in a plane; swapping two axes does not change their lengths.
    vec=torch.tensor([[1.,2.],[3.,4.]])
    R=torch.tensor([[0.,-1.],[1.,0.]])
    correct=vec@R.t()
    swapped=vec.t().contiguous()
    wrong=swapped@R.t()
    assert vec.shape==swapped.shape and not torch.equal(correct,wrong)
    assert torch.equal((R@swapped).t(),correct)
    return dict(half=freq.shape,real_stride=pair.stride(),bins_without_n=len(torch.fft.irfft(r)),
                bad=bad,rotated=correct.tolist(),wrong=wrong.tolist())

def check_layout(t):
    # Deliberately conservative output contract, not an overlap decision procedure.
    if t.device.type!='cpu' or t.layout!=torch.strided or t.numel()==0:
        raise ValueError('only nonempty CPU outputs')
    if any(n>1 and s==0 for n,s in zip(t.shape,t.stride())):raise ValueError('broadcast')
    if not t.is_contiguous() or t.storage_offset()!=0 or t.untyped_storage().nbytes()!=t.numel()*t.element_size():
        raise ValueError('not a full compact buffer')

class Slot:
    """One cooperative producer, one outstanding reader. Not a thread-safe lock."""
    def __init__(self,n):
        self.x=torch.empty(n);self.gen=0;self.busy=False
        check_layout(self.x)
    def publish(self,v):
        if self.busy:raise RuntimeError('reader pending')
        if v.shape!=self.x.shape or v.dtype!=self.x.dtype:raise ValueError('output type')
        self.x.copy_(v);self.gen+=1;self.busy=True
        return self.gen,self.x.view_as(self.x)
    def finish(self,token):
        if not self.busy or token!=self.gen:raise RuntimeError('stale completion')
        self.busy=False

def lifetime():
    p=pack(samples());y,ok=run(p)
    raw=y.clone();reader=raw[:3]
    raw.copy_(y+10)
    assert reader.tolist()==[11.,13.,10.]
    q=Slot(len(y));k,v=q.publish(y)
    try:q.publish(y+10)
    except RuntimeError as e:blocked=str(e)
    else:raise AssertionError
    old=v.clone()
    q.finish(k);k2,v2=q.publish(y+10)
    try:q.finish(k)
    except RuntimeError as e:duplicate=str(e)
    else:raise AssertionError
    assert q.busy and torch.equal(old,y)
    q.finish(k2)
    examples={'zero':torch.ones(1,2).expand(3,2),'overlap':torch.arange(3.).as_strided((2,2),(1,1)),
              'crop':torch.arange(8.)[2:6],'transpose':torch.arange(6.).view(2,3).t()}
    rejected={}
    for name,t in examples.items():
        try:check_layout(t)
        except ValueError as e:rejected[name]=dict(reason=str(e),stride=t.stride(),code=int(torch._debug_has_internal_overlap(t)))
        else:raise AssertionError
    # No overlapping writes are performed. Probe the same offset in the read-only sample.
    t=examples['overlap']
    assert t[0,1].data_ptr()==t[1,0].data_ptr()
    return dict(raw=reader.tolist(),safe=old[:3].tolist(),valid=ok[:3].tolist(),
                blocked=blocked,duplicate=duplicate,guards=rejected)

if __name__=='__main__':
    torch.set_num_threads(1)
    records=dict(torch=torch.__version__,storage=trace(),mask=masks(),big=masks(128,3,8),
                 layout=representations(),handoff=lifetime())
    with Path(sys.argv[1]).open('x')as f:json.dump(records,f,indent=2)
    print(records['mask']['current'],records['big']['current'],records['handoff'])
