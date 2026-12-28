"""Measure target allocation separately from the incoming copies. Use only locally created states."""
from ledger import *
def run(dev,seed):
    sync=(lambda:None)if dev=='cpu'else t.npu.synchronize
    rng=t.Generator().manual_seed(seed)
    source=[t.randint(-16,17,(1024,1024),generator=rng).float()/16 for _ in range(4)]
    cases={}
    for m in ('duplicate','stage','piece','direct'):
        sync()
        if dev!='cpu':t.npu.reset_peak_memory_stats()
        start=counters(dev)
        data=[t.empty_like(x,device=dev)for x in source]
        scope=list(data)
        if m=='duplicate':
            tmp=[x.to(dev,copy=True)for x in source]
            for a,b in zip(data,tmp):a.copy_(b)
            del a,b
            scope.extend(tmp)
            del tmp
        elif m=='stage':
            tmp=t.empty_like(data[0])
            for j in range(4):
                tmp.copy_(source[j])
                data[j].copy_(tmp)
            scope.append(tmp)
            del tmp
        elif m=='piece':
            tmp=t.empty_like(data[0][:128])
            for j in range(4):
                for p in range(0,1024,128):
                    tmp.copy_(source[j][p:p+128])
                    data[j][p:p+128].copy_(tmp)
            scope.append(tmp)
            del tmp
        else:
            for j in range(4):data[j].copy_(source[j])
        sync()
        end=counters(dev)
        audit=Ledger().snapshot({str(i):v for i,v in enumerate(scope)})
        del scope
        sync()
        held=counters(dev)
        assert all(t.equal(x.cpu(),y)for x,y in zip(data,source))
        cases[m]=dict(allocated=audit['unique'],before=start,after=end,held=held,digest=[stamp(v)['sha']for v in data])
        del data
    return cases
if __name__=='__main__':
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0'
    save(sys.argv[1],run(dev,int(sys.argv[2])))
