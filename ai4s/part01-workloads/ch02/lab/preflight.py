"""Write admission receipts *before* the device boundary. Optional device probe for one accepted group."""
from argparse import ArgumentParser
from pathlib import Path
import torch,json,hashlib
from work import stream,meta,merged,work,CAP

def receipt(selected):
    if not selected or len(selected)!=len(set(selected)):raise ValueError('unique, nonempty IDs')
    jobs={j.name:j for j in stream()}
    parts=[jobs[k].data for k in selected]
    rows=[]
    for k,p in zip(selected,parts):
        rows.append(dict(request=k,relation=hashlib.sha256(p.edge_index.numpy().tobytes()).hexdigest(),
                         steps=jobs[k].steps,**meta(p)))
    cost=sum(v['bytes']for v in rows)
    return dict(operation='one explicit message step',jobs=rows,requested=cost,limit=CAP,
                allow=cost<=CAP),parts

def main(a):
    torch.set_num_threads(1)
    ticket,parts=receipt(a.ids)
    with a.out.open('x')as f:
        def log(d):
            f.write(json.dumps(d)+'\n')
            f.flush()
        log(ticket)
        if not ticket['allow']:
            print('rejected',a.ids,ticket['requested'])
            return
        batch,ptr=merged(parts)
        ref,slots=work(batch.x,batch.edge_index,True)
        assert sum(slots.values())==ticket['requested']
        log(dict(cpu_verified=True,ptr=ptr,slots=slots))
        if a.device=='cpu':return
        if not a.device.startswith('npu:') or not a.device[4:].isdigit():
            raise ValueError('pass cpu or an assigned npu:N')
        import torch_npu
        dev=a.device
        torch.npu.set_device(dev)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(dev)
        before=torch.npu.memory_allocated(dev)
        with torch.inference_mode():
            out,_=work(batch.x.to(dev),batch.edge_index.to(dev))
            torch.npu.synchronize()
            peak=torch.npu.max_memory_allocated(dev)
            reserved=torch.npu.max_memory_reserved(dev)
            torch.testing.assert_close(out.cpu(),ref,atol=1e-4,rtol=1e-5)
        log(dict(device=dev,torch=torch.__version__,extension=torch_npu.__version__,
                 before=before,peak=peak,reserved=reserved,compared=True))

if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--device',default='cpu')
    cli.add_argument('--ids',default='AB')
    cli.add_argument('--out',type=Path,required=True)
    main(cli.parse_args())
