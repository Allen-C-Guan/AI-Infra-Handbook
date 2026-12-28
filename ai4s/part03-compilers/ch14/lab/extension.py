"""Isolated, process-local conversion. Use only for the single checked application below."""
from subject import *
from air14 import trial
from contextlib import contextmanager

def setup():
    import torch_npu
    if t.npu.device_count()!=1:raise RuntimeError("expose a single assigned NPU")
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair
    return torchair
@contextmanager
def installed(nodes,edges):
    # Narrow diagnostic scope. Hosts validate *every* input before device placement.
    from torchair._ge_concrete_graph import fx2ge_converter as converter,ge_apis as ge
    from torchair._ge_concrete_graph.ge_converter.aten import repeat_interleave
    op=t.ops.aten.repeat_interleave.Tensor
    old=op._ge_converter
    def alt(repeats,*,output_size=None,meta_outputs=None):
        if (not 1<=nodes<=4096 or not 1<=edges<=65536 or type(output_size)!=int or
            output_size!=edges or repeats.dtype!=ge.DataType.DT_INT64 or list(repeats.symsize)!=[nodes]):
            raise ValueError("uncovered input to diagnostic converter")
        labels=ge.Const(list(range(nodes)),dtype=ge.DataType.DT_INT64)
        return ge.RepeatInterleave(labels,repeats,axis=0)
    try:
        converter.register_fx_node_ge_converter(op)(alt)
        yield
    finally:
        op._ge_converter=old
def main(path):
    torchair=setup()
    from torchair import npu_fx_compiler as compiler
    from torchair._ge_concrete_graph import fx2ge_converter as converter
    with installed(4,3):
        r=trial('dual','npu:0',torchair,compiler,converter)
    dump(path,r)
    print('EXTENSION',r['steps'],str(r['attempts'])[:600],flush=True)
if __name__=='__main__':main(sys.argv[1])
