"""Generate six concrete SIMT entry points. All addresses are derived from the public descriptor."""
from plan import *
from subprocess import run
import subprocess as sp
import re
def emit(p):
    dims=p['dims']
    assert dims==[8,4,24,19] and p['layout']=='mul' and len(p['rows'])==86
    head=['#include "kernel_operator.h"','#include "simt_api/asc_simt.h"',
          '// All kernels use a grid-stride loop.']
    dispatch=[]
    cases=[(i,'out')for i in range(4)]+[(3,'in'),(3,'gather')]
    for num,(free,mode)in enumerate(cases):
        label=f'Exchange{free}_{mode}'
        args=[k for k in range(4)if k!=free]
        source='__gm__ float* a,__gm__ float* b,__gm__ float* c,__gm__ float* z,__gm__ int32_t* src,int n'
        call='a,b,c,z,src,n'
        lines=[f'__simt_vf__ __aicore__ LAUNCH_BOUND(128) void {label}Body({source}) {{',
            '  int lane=AscendC::Simt::GetBlockIdx()*AscendC::Simt::GetThreadNum()+AscendC::Simt::GetThreadIdx();',
            '  int step=AscendC::Simt::GetBlockNum()*AscendC::Simt::GetThreadNum();',
            '  for(int e=lane;e<n;e+=step){']
        # Load one row of the three known operands, then contract into the fourth.
        for k,x in zip(args,'abc'):
            row='src[e]' if mode=='gather' and k==0 else 'e'
            for j in range(dims[k]):
                lines.append(f'    float f{k}_{j}={x}[{row}*{dims[k]}+{j}];')
        for j in range(dims[free]):lines.append(f'    float d{j}=0.0f;')
        for rec in sorted(p['rows'],key=lambda r:r[0 if mode=='in'else free]):
            terms='*'.join(f'f{k}_{rec[k]}' for k in args)
            lines.append(f'    d{rec[free]}+={terms}*({float(rec[4]):.10e}f);')
        for j in range(dims[free]):lines.append(f'    z[e*{dims[free]}+{j}]=d{j};')
        lines+=['  }','}',f'__attribute__((aiv)) __global__ __aicore__ void {label}({source}){{',
                f'  AscendC::Simt::VF_CALL<{label}Body>(AscendC::Simt::Dim3{{128}}, {call});','}']
        head+=lines
        dispatch.append(f'    case {num}: {label}<<<blocks,nullptr,stream>>>({call});break;')
    head+=['extern "C" int launch24(void* stream,float* a,float* b,float* c,float* z,int32_t* src,int n,int op){',
        '  if(n<=0||n>1048576||!a||!b||!c||!z||(op==5&&!src))return -1;',
        '  int blocks=(n+127)/128;if(blocks>64)blocks=64;',
        '  switch(op){',*dispatch,'    default:return -2;','  }','  return 0;','}']
    return '\n'.join(head)+'\n'

def build(root):
    root=Path(root).resolve();root.mkdir()
    p=compile_table()
    code=emit(p)
    (root/'table.asc').write_text(code)
    toolkit=Path(os.environ['ASCEND_HOME_PATH'])
    run(['bisheng','-fPIC','-O2','-std=c++17','-x','asc','--npu-arch=dav-3510','-I'+str(toolkit/'aarch64-linux/asc/include'),
         '-c','table.asc','-o','table.o'],cwd=root,check=True)
    run(['g++','-shared','-Wl,-z,defs','-o','table.so','table.o','-L'+str(toolkit/'lib64'),
         '-lascendc_runtime','-lascendcl','-lruntime','-lprofapi','-lunified_dlog','-lmmpa','-lc_sec','-ldl'],cwd=root,check=True)
    output=dict(table=signature(p),source=sha(code.encode()),binary=sha((root/'table.so').read_bytes()),
                comp=sp.check_output(['bisheng','--version'],text=True).splitlines()[:3])
    save(root/'build.json',output)
if __name__=='__main__':build(sys.argv[1])
