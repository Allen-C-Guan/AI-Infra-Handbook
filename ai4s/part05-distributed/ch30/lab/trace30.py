"""Capture separately from benchmark samples. Use each rank's own time base."""
from operator30 import *
from packed import tune
import csv,warnings
from decimal import Decimal as D

def extract(p,order):
    f,=(p/'profile').rglob('trace_view.json')
    c=f.with_name('kernel_details.csv')
    data=sorted((q for q in json.loads(f.read_text(),parse_float=str)if q.get('ph')=='X'),key=lambda z:D(z['ts']))
    with c.open()as file:kerns=sorted(csv.DictReader(file),key=lambda z:D(z['Start Time(us)']))
    windows=[z for z in data if z['name'].startswith('transform/')]
    assert [w['name'][10:]for w in windows]==order
    results=[]
    for w in windows:
        a=D(w['ts']);b=a+D(w['dur'])
        ev=[];tasks=[]
        for z in data:
            tick=D(z['ts'])
            if not a<=tick<b or tick+D(z['dur'])>b+D('.05'):continue
            n=z['name']
            if n.startswith(('c10d::','hcom_all','HcclAll','aten::fft','aten::_fft','aclRfft','aclFft','aclIrfft')):
                args={k:v for k,v in z.get('args',{}).items()if k in ('alg_type','count','rank_size','data_type','Input Dims')}
                ev.append([n,str(tick-a),str(z['dur']),args])
        for q in kerns:
            tick=D(q['Start Time(us)'])
            if a<=tick<b and tick+D(q['Duration(us)'])<=b+D('.05'):
                tasks.append([q['Type'],str(tick-a),q['Duration(us)'],q['Input Shapes'].strip('"'),q['Stream ID']])
        results.append(dict(job=w['name'][10:],us=w['dur'],events=ev,tasks=tasks))
    return dict(windows=results,trace=sha(f.read_bytes()),table=sha(c.read_bytes()))

def run(i,n,dev,p,seed,sync):
    assert dev!='cpu'
    import torch_npu
    q=torch_npu.profiler
    teams=Teams(i)
    val=problem((16,24,32),seed)
    methods=['pencil','pad','early','separate','restore','slab']
    ops={name:Block(teams,val,4,name,dev)for name in methods}
    ops['packed']=tune(Block(teams,val,4,'early',dev))
    ops['train']=ops['pencil']
    physical=[]
    for length in (7,8,9,32,126,128,512,513):
        x=t.arange(3*8*12*length).reshape(3,8,12,length).float()%7
        v=x.to(dev);sync()
        with warnings.catch_warnings(record=True)as warns:
            warnings.simplefilter('always')
            z=t.fft.rfft(v);sync()
        diff=float((t.view_as_real(z).cpu()-t.view_as_real(t.fft.rfft(x))).abs().max())
        physical.append(dict(n=length,logical=list(z.shape),stride=z.stride(),
            storage=z.untyped_storage().nbytes(),bytes=z.numel()*z.element_size(),
            error=diff,warnings=list(dict.fromkeys(str(v.message)[:220] for v in warns))))
    order=[]
    opts=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
          schedule=q.schedule(wait=0,warmup=1,active=1,repeat=1),
          experimental_config=opts,on_trace_ready=q.tensorboard_trace_handler(str(p/'profile')))as trace:
        for iteration in (0,1):
            for name,op in ops.items():
                sync();dist.barrier();sync()
                with t.profiler.record_function(('transform/'if iteration else 'prepare/')+name):
                    a=op(name=='train');sync()
                del a
                if iteration:order.append(name)
            trace.step()
    stamps={k:[s for s in t._C._dispatch_dump_table('aten::'+k).splitlines()
        if s.startswith('PrivateUse1:')]for k in ('fft_rfft','_fft_r2c','_fft_c2c','_fft_c2r')}
    return dict(physical=physical,dispatch=stamps,**extract(p,order))
if __name__=='__main__':trial(run)
