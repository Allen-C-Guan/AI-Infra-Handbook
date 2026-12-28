"""Call paths are recorded independently of all clocks."""
import torch as t

def event_paths(jobs,sync):
    report={}
    for k,f in jobs.items():
        with t.autograd.profiler.profile(use_kineto=False,record_shapes=True)as prof:
            v=f();sync()
        report[k]=[[e.name,e.input_shapes]for e in prof.function_events if
              any(q in e.name.lower()for q in ('aten::mm','matmul','alltoall','all_to_all','aten::relu','index_add'))]
        del v
    return report
