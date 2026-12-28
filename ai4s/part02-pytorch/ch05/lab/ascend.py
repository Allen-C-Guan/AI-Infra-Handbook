"""Author probe for an installed Ascend extension and CANN headers. No NPU calls."""
import hashlib,json,os,sys
from pathlib import Path
import torch

def schema():
    found={}
    for name in ['get_npu_format','npu_format_cast','get_storage_size']:
        op='npu::'+name
        try:handle=torch._C._dispatch_find_schema_or_throw(op,'')
        except RuntimeError:found[name]=None;continue
        found[name]=dict(schema=str(handle.schema()),
            private=torch._C._dispatch_has_kernel_for_dispatch_key(op,'PrivateUse1'))
    return found

before=schema()
import torch_npu
after=schema()
h=Path(os.environ['ASCEND_TOOLKIT_HOME'])
d={file:hashlib.sha256((h/'include'/file).read_bytes()).hexdigest()for file in
   ('aclnn/acl_meta.h','acl/acl_base_rt.h')}
result=dict(torch=torch.__version__,torch_npu=torch_npu.__version__,toolkit=h.name,sha256=d,
            before=before,after=after)
with Path(sys.argv[1]).open('x')as f:json.dump(result,f,indent=1)
print(result)
