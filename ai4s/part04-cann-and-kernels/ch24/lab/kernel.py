"""One small trilinear operator. No global registrations or graph compiler support."""
from plan import *
from generate import emit
import ctypes as c
class Apply(t.autograd.Function):
    @staticmethod
    def forward(ctx,engine,axis,mode,*args):
        ctx.engine=engine;ctx.axis=axis
        ctx.save_for_backward(*args)
        return engine.raw(axis,args,mode)
    @staticmethod
    def backward(ctx,g):
        # Every slot can be the missing one. Keep the other three in their original order.
        args=list(ctx.saved_tensors)
        values=args[:ctx.axis]+[g]+args[ctx.axis:]
        back=[]
        for i in range(4):
            if i==ctx.axis:continue
            if ctx.needs_input_grad[3+len(back)]:
                back.append(Apply.apply(ctx.engine,i,i,*(values[:i]+values[i+1:])))
            else:back.append(None)
        return None,None,None,*back

class Engine:
    def __init__(self,folder,keep=False):
        root=Path(folder).resolve()
        self.record=load(root/'build.json')
        p=compile_table()
        if signature(p)!=self.record['table'] or sha(emit(p).encode())!=self.record['source']:
            raise ValueError("descriptor or generator does not match")
        if sha((root/'table.so').read_bytes())!=self.record['binary']:raise ValueError('library mismatch')
        self.dims=p['dims']
        self.lib=c.CDLL(str(root/'table.so'))
        self.launch=self.lib.launch24
        self.launch.argtypes=[c.c_void_p]*6+[c.c_int]*2
        self.launch.restype=c.c_int
        self.history=[] if keep else None
        self.stream=t.npu.current_stream()
    def raw(self,axis,args,mode,index=None,guard=False):
        if not (0<=axis<=3 and (mode==axis or axis==3 and mode in (4,5))):raise ValueError('unsupported program')
        if t.npu.current_stream()!=self.stream:raise ValueError('bind one stream')
        sizes=self.dims[:axis]+self.dims[axis+1:]
        n=args[1].size(0)
        if not 1<=n<=1048576:raise ValueError('edge range')
        if (index is not None)!=(mode==5):raise ValueError('index mode')
        for k,(v,w)in enumerate(zip(args,sizes,strict=True)):
            if (v.shape!=(n if index is None or k else index.nodes,w) or v.dtype!=t.float32 or
                    v.device!=t.device('npu:0') or v.layout!=t.strided):raise ValueError('invalid operand')
        if index is not None and index.n!=n:raise ValueError('wrong index size')
        packed=[a.contiguous()for a in args]
        room=t.empty((n+2*int(guard),self.dims[axis]),device=args[0].device,dtype=t.float32)
        y=room[1:-1] if guard else room
        if guard:room.fill_(777.)
        # A pointer for the current stream drains queued submissions on this build.
        stream=t.npu.current_stream().npu_stream
        pointer=index.pointer() if index is not None else None
        if self.launch(stream,*(v.data_ptr()for v in packed),y.data_ptr(),pointer,n,mode):
            raise RuntimeError('launch arguments rejected')
        if guard:
            t.npu.synchronize()
            assert (room[0]==777).all()and(room[-1]==777).all()
        if self.history is not None:self.history.append(mode)
        return y
    def __call__(self,x,y,w,mode=3):
        return Apply.apply(self,3,mode,x,y,w)

class Sources:
    def __init__(self,ids,nodes):
        if (ids.device.type!='cpu' or ids.ndim!=1 or ids.dtype!=t.int64 or not 1<=nodes<=1048576
            or not 1<=ids.numel()<=1048576 or int(ids.min())<0 or int(ids.max())>=nodes):
            raise ValueError('invalid sources')
        self.n=ids.numel();self.nodes=nodes
        self.__data=ids.int().contiguous().to('npu:0')
        self.__version=self.__data._version
    def pointer(self):
        if self.__version!=self.__data._version:raise ValueError('changed index')
        return self.__data.data_ptr()
    def read(self,engine,x,y,w):
        if any(a.requires_grad for a in (x,y,w)):raise ValueError('forward only')
        return engine.raw(3,(x,y,w),5,self)
def main(root,dev,wait,seed):
    assert dev!='cpu'
    t.set_default_dtype(t.float64)
    engine=Engine(sys.argv[3],True)
    p=compile_table();ref=native();indexed=Indexed(p,dev,t.float32)
    rows={}
    for n in (1,13,127,128,129,8193):
        base=samples(p,n);q=convert(base,dev,t.float32);gold=gradients(ref,base)
        errs={}
        for mode in (3,4):
            engine.history.clear()
            v=gradients(lambda x,y,w:engine(x,y,w,mode),q)
            errs[mode]=dict(diff=check_all(v,gold),calls=engine.history[:])
        errs['indexed']=check_all(gradients(indexed,q),gold)
        g=gold[0].float().to(dev);arr=[*q,g]
        guards=[]
        for i in range(4):
            known=arr[:i]+arr[i+1:]
            value=engine.raw(i,known,i,guard=True)
            guards.append(diff(value,indexed.free(i,*known)))
        ids=t.arange(n,dtype=t.long)*3%n
        out=Sources(ids,n).read(engine,*q)
        check=diff(out,ref(base[0][ids],*base[1:]))
        rows[n]=dict(errors=errs,guards=guards,gather=check)
        print(n,max(z[0]for z in errs[3]['diff']),check[0],flush=True)
    bad=[]
    for tag,fn in [('negative',lambda:Sources(t.tensor([-1]),1)),('end',lambda:Sources(t.tensor([1]),1)),
          ('shape',lambda:engine(q[0][:,:7],q[1],q[2])),
          ('dtype',lambda:engine(q[0].half(),q[1],q[2])),
          ('grad_read',lambda:Sources(ids,n).read(engine,q[0].requires_grad_(),*q[1:]))]:
        try:fn()
        except ValueError:bad.append(tag)
        else:raise AssertionError(tag)
    return dict(cases=rows,build=engine.record,rejected=bad)
if __name__=='__main__':serial(main)
