"""Station IDs are an index. Units, frames and interval meanings are separate contracts."""
import json,sys
from pathlib import Path
import numpy as np
import xarray as xr
from batch import samples

def check():
    a,_=samples()
    ids=list(a.source)
    def row(values,kind='point',unit='m/s',bounds=(720,720)):
        return xr.DataArray(np.array(values,dtype='float32'),dims=['station'],
            coords={'station':ids,'minute':720},
            attrs=dict(units=unit,method=kind,interval=bounds,frame='ENU'))
    instant=row([0,2,np.nan,6])
    left=row([0,0,np.nan,2],'mean',bounds=(660,690)).assign_coords(minute=690)
    right=row([2,4,np.nan,6],'mean',bounds=(690,720))
    mean=row((left.values+right.values)/2,'mean',bounds=(660,720))
    cm=row([0,200,np.nan,600],unit='cm/s')
    shuffled=instant.sel(station=[19,11,13,17])
    try:xr.align(instant,shuffled,join='exact')
    except ValueError as e:failed=type(e).__name__
    else:raise AssertionError
    xr.testing.assert_identical(shuffled.sel(station=ids),instant)
    xr.align(instant,cm,mean,join='exact')
    np.testing.assert_allclose(cm.values/100,instant.values)
    assert np.isnan(instant.values[2])
    np.testing.assert_equal(np.nan_to_num(instant.values),a.x.numpy())
    np.testing.assert_equal(np.isfinite(instant.values),a.valid.numpy())
    def read(t):return [float(x) if np.isfinite(x) else None for x in t.values]
    return dict(xarray=xr.__version__,station=ids,instant=read(instant),left=read(left),
                right=read(right),hour=read(mean),cm=read(cm),shuffled=read(shuffled),
                exact_permuted=failed,exact_others=True)

if __name__=='__main__':
    result=check()
    with Path(sys.argv[1]).open('x')as f:json.dump(result,f,indent=1)
    print(result)
