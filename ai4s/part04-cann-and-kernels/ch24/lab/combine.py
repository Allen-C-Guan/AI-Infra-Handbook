"""Two derivative programs for the same fixed descriptor. No implicit symmetric factors."""
from generate import *
from kernel import Engine
import ctypes as c

def code(p):
    assert p['layout']=='mul' and p['dims']==[8,4,24,19]
    sizes=p['dims']
    result=['#include "kernel_operator.h"','#include "simt_api/asc_simt.h"']
    for level,label in ((1,'AllAdjoints'),(2,'MixedAdjoints')):
        inputs='abcd' if level==1 else 'abcdijk'
        outputs='uvw' if level==1 else 'uvws'
        args=inputs+outputs
        sig=', '.join('__gm__ float* '+s for s in args)+', int n'
        seq=','.join(args)+',n'
        result += [f'__simt_vf__ __aicore__ LAUNCH_BOUND(128) void {label}Body({sig}){{',
          '  int id=AscendC::Simt::GetBlockIdx()*AscendC::Simt::GetThreadNum()+AscendC::Simt::GetThreadIdx();',
          '  int step=AscendC::Simt::GetBlockNum()*AscendC::Simt::GetThreadNum();',
          '  for(int e=id;e<n;e+=step){']
        for h,s in enumerate(inputs):
            for j in range(sizes[h%4]):
                result.append(f'    float {s}{j}={s}[e*{sizes[h%4]}+{j}];')
        for h,s in enumerate(outputs):
            for j in range(sizes[h]):result.append(f'    float {s}{j}=0.f;')
        for row in p['rows']:
            for dest,name in enumerate(outputs):
                # First derivative: omit the owner. Second: substitute exactly one probe.
                def monomial(slot):
                    return '*'.join(inputs[h if h!=slot else h+4]+str(row[h])
                                    for h in range(4) if h!=dest)
                expr=monomial(-1)if level==1 else ' + '.join(monomial(h)for h in range(3)if h!=dest)
                result.append(f'    {name}{row[dest]}+=({expr})*({row[4]:.10e}f);')
        for h,s in enumerate(outputs):
            for j in range(sizes[h]):result.append(f'    {s}[e*{sizes[h]}+{j}]={s}{j};')
        host=', '.join('float* '+s for s in args)
        result+=['  }','}',f'__attribute__((aiv)) __global__ __aicore__ void {label}({sig}){{',
            f'  AscendC::Simt::VF_CALL<{label}Body>(AscendC::Simt::Dim3{{128}},{seq});','}',
            f'extern "C" int back{level}(void* stream,{host},int n){{',
            '  if(n<1||n>1048576)return 1;',
            '  int blocks=(n+127)/128;if(blocks>64)blocks=64;',
            f'  {label}<<<blocks,nullptr,stream>>>({seq});return 0;','}']
    return '\n'.join(result)+'\n'

def compile_both(folder):
    root=Path(folder).resolve()
    build(root)
    p=compile_table();src=code(p)
    (root/'deriv.asc').write_text(src)
    toolkit=Path(os.environ['ASCEND_HOME_PATH'])
    run(['bisheng','-fPIC','-O2','-std=c++17','-x','asc','--npu-arch=dav-3510','-I'+str(toolkit/'aarch64-linux/asc/include'),
         '-c','deriv.asc','-o','deriv.o'],cwd=root,check=True)
    run(['g++','-shared','-Wl,-z,defs','-o','deriv.so','deriv.o','-L'+str(toolkit/'lib64'),
         '-lascendc_runtime','-lascendcl','-lruntime','-lprofapi','-lunified_dlog','-lmmpa','-lc_sec','-ldl'],cwd=root,check=True)
    save(root/'deriv.json',dict(table=signature(p),source=sha(src.encode()),binary=sha((root/'deriv.so').read_bytes())))

class Pull(t.autograd.Function):
    @staticmethod
    def forward(ctx,engine,*inputs):
        ctx.save_for_backward(*inputs)
        ctx.engine=engine
        return engine.derive(1,inputs)
    @staticmethod
    def backward(ctx,*probe):
        if t.is_grad_enabled():raise RuntimeError("two derivative levels only")
        return (None,*ctx.engine.derive(2,(*ctx.saved_tensors,*probe)))

class Product(t.autograd.Function):
    @staticmethod
    def forward(ctx,engine,x,y,w):
        ctx.save_for_backward(x,y,w);ctx.engine=engine
        return engine.raw(3,(x,y,w),3)
    @staticmethod
    def backward(ctx,g):
        return (None,*Pull.apply(ctx.engine,*ctx.saved_tensors,g))

class Joined(Engine):
    def __init__(self,folder,keep=False):
        super().__init__(folder,keep)
        root=Path(folder).resolve();self.deriv=load(root/'deriv.json')
        if self.record['table']!=self.deriv['table'] or self.deriv['source']!=sha(code(compile_table()).encode()):
            raise ValueError("incompatible derivative table")
        if self.deriv['binary']!=sha((root/'deriv.so').read_bytes()):raise ValueError("unexpected binary")
        self.back=c.CDLL(str(root/'deriv.so'))
        for f,n in ((self.back.back1,8),(self.back.back2,12)):
            f.argtypes=[c.c_void_p]*n+[c.c_int];f.restype=c.c_int
    def derive(self,level,values,guard=False):
        if t.npu.current_stream()!=self.stream:raise RuntimeError("wrong stream")
        if level not in (1,2) or len(values)!=(4 if level==1 else 7):raise ValueError('arity')
        n=values[0].size(0)
        if not 1<=n<=1048576:raise ValueError('length')
        for i,v in enumerate(values):
            if (v.size()!=(n,self.dims[i%4]) or v.device!=t.device('npu:0') or
                    v.dtype!=t.float32 or v.layout!=t.strided):raise ValueError('type or dimension')
        args=[x.contiguous()for x in values]
        shapes=self.dims[:3 if level==1 else 4]
        buf=[values[0].new_empty((n+2*int(guard),w)) for w in shapes]
        if guard:
            for a in buf:a.fill_(777.)
        out=[v[1:-1]for v in buf]if guard else buf
        launch=self.back.back1 if level==1 else self.back.back2
        if launch(t.npu.current_stream().npu_stream,*(v.data_ptr() for v in args+out),n):raise RuntimeError('launch')
        if guard:
            t.npu.synchronize()
            assert all((v[0]==777).all()and(v[-1]==777).all()for v in buf)
        if self.history is not None:self.history.append(5+level)
        return tuple(out)
    def __call__(self,x,y,w):
        return Product.apply(self,x,y,w)

if __name__=='__main__':compile_both(sys.argv[1])
