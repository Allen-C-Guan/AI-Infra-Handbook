"""Use the wheel's torchgen to generate only one structured operator family."""
from pathlib import Path
import torchgen,hashlib,json,sys
from torchgen.gen import parse_native_yaml,get_grouped_native_functions,dest,Target,SelectiveBuilder
from torchgen.model import NativeFunctionsGroup,DispatchKey
def main(out):
    pkg=Path(torchgen.__file__).parent
    folder=pkg/'packaged/ATen/native'
    yaml=folder/'native_functions.yaml'
    tags=folder/'tags.yaml'
    digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in
        (yaml,tags,pkg/'gen.py',pkg/'dest/register_dispatch_key.py')}
    dataset=parse_native_yaml(str(yaml),str(tags))
    groups=get_grouped_native_functions(dataset.native_functions)
    family,=[q for q in groups if isinstance(q,NativeFunctionsGroup)
             and str(q.functional.func.name)=='index_add']
    results={}
    for key in [DispatchKey.CPU,DispatchKey.CUDA,DispatchKey.CompositeExplicitAutogradNonFunctional]:
        def generate(target):
            gen=dest.RegisterDispatchKey(dataset.backend_indices[key],target,SelectiveBuilder.get_nop_selector(),
                    rocm=False,symint=True,class_method_name=None,skip_dispatcher_op_registration=False)
            return '\n'.join(gen(family))
        body=generate(Target.ANONYMOUS_DEFINITION)
        reg=generate(Target.REGISTRATION)
        info=dict(sha=hashlib.sha256(body.encode()).hexdigest(),
                  branches=[s.strip()for s in body.splitlines() if any(k in s for k in
                         ('wrapper_', 'op.meta(', 'op.impl(', 'at::index_add_out', 'return op.' ))],
                  entries=[s.strip() for s in reg.splitlines() if 'index_add' in s])
        results[key.name]=info
        if len(sys.argv)>2:
            path=Path(sys.argv[2])/(key.name+'.txt')
            with path.open('x')as f:f.write(body+'\n'+reg+'\n')
    with out.open('x')as f:json.dump(dict(inputs=digests,generated=results),f,indent=2)
    print({k:len(v['entries'])for k,v in results.items()})
if __name__=='__main__':main(Path(sys.argv[1]))
