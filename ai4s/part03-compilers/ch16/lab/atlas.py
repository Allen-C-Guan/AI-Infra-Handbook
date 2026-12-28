"""Relative to one collection, e.g. first/. A missing measurement must stay missing."""
from reference import *
def atlas():
    a=[]
    def add(name,source,decl,lower,late,dispatch,event,peak,note):
        def pos(v):return None if v is None else v.split('#')[0]+'.json#/'+v.split('#')[1]
        a.append(dict(name=name,source=source,**{k:pos(v)for k,v in zip(
          ['input','conversion','optimized_or_generated','dispatch','execution','allocator'],[decl,lower,late,dispatch,event,peak])},boundary=note))
    for k in ['direct32','direct64','broadcast64','slots64','direct64-train','ring','history','objective']:
        p='inductor#cases/'+k+'/'
        add('Inductor CPU / '+k,'program.py + induct.py',p+'fx',p+'paths',p+'programs',p+'log',p+'executions',p+'memory',
            '程序内查 post、wrapper 和 kernels。分配是观测窗内 CPU 张量增量。')
    for f,keys in [('jsparse',['direct32','direct64','slots64']),('j1',['batch_scan','batch_history','batch_gradient']),
                ('j4',['batch_scan','space_scan','space_four','space_unroll','space_gradient','batch_gradient'])]:
        for k in keys:
            p=f+'#runs/'+k+'/'
            add('XLA CPU / '+f+' / '+k,'xla.py',p+'jaxpr',p+'stable',p+'after',p+'trace/cpu_execute',p+'trace',None,
                '同级 before 为编译前快照。memory 仅为编译估算，作用域为单分片。稀疏项执行窗只含输出表。')
    for k in ['direct32','direct64','zero32','zero64','broadcast64','slots64','slots32','direct64-train','ring','by_slices','slice_history','split_loss']:
        p='ge#cases/'+k+'/'
        sparse=k in ['direct32','direct64','zero32','zero64','broadcast64','slots64','slots32']
        add('TorchAir / '+k,'program.py + ge.py + build.py + tasks.py',p+'dynamo',p+'stages',
            ('build#'+k+'/Build/ops')if sparse else None,p+'order'if k!='ring'else None,
            'events#tasks'if k!='ring'else None,'events#cases/'+k if k!='ring'else None,
            '转换异常，未提交。'if k=='ring'else '按 case='+k+' 取同步窗。训练包括用例的图外动作。只看预热后分配增量。')
    for k in ('roll','roll_grad','gather','gather_grad'):
        add('局部试验 / '+k,'rotate.py',None,'rotation#cases/'+k+'/stages',None,None,'rotation#tasks',None,
            '按 case='+k+' 取任务。未另取 Build、分派与峰值。')
    add('CUDA 对照','未实测',None,None,None,None,None,None,'缺平台记录。')
    return a
def resolve(z,p):
    f,s=p.split('#/')
    v=z[f[:-5]]
    for part in s.split('/'):v=v[int(part)if isinstance(v,list)else part]
    return v
if __name__=='__main__':dump(sys.argv[1],atlas())
