"""A stream-bound laboratory fixture. Not a dispatcher or training registration."""
from clocking import *
from tasks import *
import ctypes as c

def library(path):
    lib=c.CDLL(str(Path(path).resolve()/'parcel.so'))
    lib.call20.argtypes=[c.c_void_p]*5+[c.c_int]*5
    lib.call20.restype=c.c_int
    return lib

def check_layout(x,copies):
    if (type(copies)!=int or not 1<=copies<=4096 or x.device!=t.device('npu:0')
        or x.dtype!=t.float32 or x.shape!=(copies*E,F) or not x.is_contiguous()
        or x.data_ptr()%4 or x.requires_grad):raise ValueError('need device-0 contiguous FP32 messages, detached')

class Bound:
    """Keep all buffers alive. No storage rebinding or external edits during use."""
    def __init__(self,lib,name,kind,x,copies):
        self.plan=build(name,kind);self.x=x;self.copies=copies
        check_layout(x,copies)
        self.stream=t.npu.current_stream()
        self.launch=lib.call20
        self.slots=self.plan['slots']
        words=self.plan['words']
        assert len(words)<=24
        self.words=t.tensor(words+[0]*(24-len(words)),device='npu',dtype=t.int32)
        self.box,self.y=guard(N*F*copies,device='npu')
        self.sbox,self.tmp=guard(max(1,self.slots)*F*copies,device='npu')
        self.args=(self.stream.npu_stream,x.data_ptr(),self.words.data_ptr(),self.tmp.data_ptr(),self.y.data_ptr(),
                   copies,self.slots,self.plan['merge'])
    def pointer(self):
        # This property access drains queued host submissions on the tested build.
        stream=t.npu.current_stream().npu_stream
        if stream!=self.args[0]:raise RuntimeError('stay on the bound stream')
        return stream
    def run(self,mode=0,rotate=False):
        if mode==1:self.y.zero_()
        if self.launch(self.pointer(),*self.args[1:],mode,int(rotate)):raise RuntimeError('launch rejected')
        return self.y
    def fresh(self,x,mode=0,rotate=False):
        # A fresh result for eager calls. The scratch is sequenced on this single stream.
        check_layout(x,self.copies)
        if mode not in (0,1):raise ValueError('fresh only returns a complete result')
        y=t.empty((self.copies*N,F),device=self.x.device,dtype=t.float32)
        if mode==1:y.zero_()
        if self.launch(self.pointer(),x.data_ptr(),self.words.data_ptr(),self.tmp.data_ptr(),y.data_ptr(),
              self.copies,self.slots,self.plan['merge'],mode,int(rotate)):raise RuntimeError('fresh launch rejected')
        return y

def batch_check(lib,name,copies,variant=0):
    data=make(name,copies,variant)
    ref,_=reference(data)
    gx,x=guard(copies*E*F,device='npu')
    x.copy_(data[0])
    results={}
    for kind in ('cycle','whole','cut32','cut35'):
        bound=Bound(lib,name,kind,x,copies)
        values={}
        for mode in ([0,1] if bound.slots else [0]):
            for rot in [False,True]:
                print('audit',name,copies,kind,mode,rot,flush=True)
                bound.y.fill_(313.);bound.tmp.fill_(777.)
                bound.run(mode,rot)
                t.npu.synchronize()
                accept(bound.box,ref)
                accept(gx,data[0])
                expected=t.full(bound.tmp.shape,777.)
                if bound.slots and mode==0:
                    for w in sum(bound.plan['teams'],[]):
                        if w.slot:expected[w.slot-1::bound.slots]=data[0].view(copies,E,F)[:,w.lo:w.hi].sum(1)
                accept(bound.sbox,expected)
                values[str(mode)+'_'+str(rot)]=dict(result=digest(bound.y),scratch=digest(bound.tmp),
                              first=bound.tmp[:bound.slots,0].cpu().tolist())
        z=bound.fresh(x);t.npu.synchronize();check(z,ref)
        assert bound.y.data_ptr()!=z.data_ptr()
        if bound.slots:
            # Without a base reset, atomic accumulation retains old values in the split row.
            bound.y.fill_(17.)
            assert bound.launch(bound.pointer(),*bound.args[1:],1,0)==0
            t.npu.synchronize()
            expected=ref.clone();expected[bound.plan['merge']::N]+=17.
            accept(bound.box,expected)
            values['stale']=expected[bound.plan['merge'],:4].tolist()
            # Stage boundary check: only the split row remains untouched.
            bound.y.fill_(17.);bound.tmp.fill_(777.)
            bound.run(2);t.npu.synchronize()
            expected=ref.clone();expected[bound.plan['merge']::N]=17.
            accept(bound.box,expected)
            bound.run(3);t.npu.synchronize();accept(bound.box,ref)
        results[kind]=values
    return results
def main(root):
    root=Path(root);dev,wait,meta=setup(True)
    lib=library(root)
    z=dict(about=meta,cases={},binary=sha((root/'parcel.so').read_bytes()),
           source=sha(Path(__file__).with_name('parcel.asc').read_bytes()),
           version=(root/'version.txt').read_text().splitlines()[0],space=[q for q in (root/'space.txt').read_text().splitlines() if q.startswith('RA ')])
    for c in [1,33,512]:
        for name in PATTERNS:
            rec=batch_check(lib,name,c)
            z['cases'][f'{name}_{c}']=rec
            print('CHECK',name,c,rec['cut32']['0_False']['first'],flush=True)
    save(root/'device.json',z)
if __name__=='__main__':main(sys.argv[1])
