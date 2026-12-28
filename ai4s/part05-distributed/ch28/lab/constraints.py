"""Call the C multi-constraint entry in the pinned, locally built PyMetis extension on Linux."""
import ctypes as c
import numpy as np
import pymetis as pm
from importlib.metadata import version

def multi(a,b,weights,p,vol,limit):
    if version('pymetis')!='2025.2.2':raise RuntimeError('verify this ABI against the tested release')
    mod=pm._internal
    if mod._idx_type_width()!=64:raise RuntimeError('expected 64-bit idx_t')
    lib=c.CDLL(mod.__file__)
    I=c.c_int64;ptr=c.POINTER(I)
    init=lib.METIS_SetDefaultOptions
    init.argtypes=[ptr];init.restype=c.c_int
    part=lib.METIS_PartGraphKway
    # tpwgts and ubvec are NULL, no Python representation assumed for real_t.
    part.argtypes=[ptr]*8+[c.c_void_p,c.c_void_p,ptr,ptr,ptr];part.restype=c.c_int
    n,cols=weights.shape
    assert 1<p<n and 1<=cols<=3 and len(a)==len(b)
    key=np.sort(np.asarray(a,dtype=np.int64)*n+b)
    assert np.array_equal(key,np.sort(b.astype(np.int64)*n+a))
    assert len(np.unique(key))==len(a) and not np.any(a==b)
    assert min(a)>=0 and min(b)>=0 and max(a)<n and max(b)<n
    def address(x):return x.ctypes.data_as(ptr)
    row=np.asarray(np.r_[0,np.bincount(a,minlength=n).cumsum()],dtype=np.int64)
    adj=np.ascontiguousarray(key%n,dtype=np.int64)
    w=np.ascontiguousarray(weights,dtype=np.int64)
    assert w.min()>=0 and w.sum(0).min()>0
    options=(I*40)()
    if init(options)!=1:raise RuntimeError('options')
    options[pm.OptionKey.SEED]=28
    options[pm.OptionKey.OBJTYPE]=pm.ObjType.VOL if vol else pm.ObjType.CUT
    if limit is not None:options[pm.OptionKey.UFACTOR]=limit
    out=np.empty(n,dtype=np.int64)
    cost=I()
    status=part(c.byref(I(n)),c.byref(I(cols)),address(row),address(adj),address(w),None,None,
                c.byref(I(p)),None,None,options,c.byref(cost),address(out))
    if status!=1 or out.min()<0 or out.max()>=p:raise RuntimeError('partition failure',status)
    return out.astype(np.int32),int(cost.value)
