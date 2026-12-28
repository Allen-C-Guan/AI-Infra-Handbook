"""Independent xarray check with a checkout of the pinned WeatherBench 2 source."""
import sys,math
from pathlib import Path
import weather as w
root=Path(sys.argv[1]).resolve()
if w.sha((root/'weatherbench2/metrics.py').read_bytes())!='ec3a23425be4536c48b4a298452e06ae40e0c08bb15b12d1812eec32d5b734c7':raise ValueError('please use pinned metrics')
sys.path.insert(0,str(root))
from weatherbench2 import metrics
import numpy as np,xarray as xr
out=[]
for k in range(6):
    arr=np.asarray(w.errors(k))
    f=xr.Dataset(dict(field=(['init_time','prediction_timedelta','latitude','longitude'],arr)),
                 coords=dict(init_time=[0,1],prediction_timedelta=np.asarray(w.leads,dtype='timedelta64[h]').astype('timedelta64[ns]'),
                             latitude=w.lat,longitude=[0.,180.]))
    t=xr.zeros_like(f)
    a=np.sqrt(metrics.MSE().compute(f,t)['field']).values
    b=metrics.RMSESqrtBeforeTimeAvg().compute(f,t)['field'].values
    v=w.science()['models'][k]['curves']
    np.testing.assert_allclose(a,v['fixed'],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(b,v['early_root'],rtol=1e-12,atol=1e-12)
    out.append(dict(index=k,mse_first=a.tolist(),root_first=b.tolist()))
w.save(sys.argv[2],dict(version='87a0abd2c86cf54471757d9b23e1a53a282f2861',xarray=xr.__version__,
     modules={p:w.sha((root/'weatherbench2'/p).read_bytes())for p in ['metrics.py','utils.py','thresholds.py','regions.py','__init__.py']},
     source=w.sha(Path(__file__).read_bytes()),program=w.sha(Path(w.__file__).read_bytes()),rows=out))
