"""Optional refresh from a separately downloaded immutable NetCDF example."""
from pathlib import Path
import base64,hashlib,json,sys,zlib
import numpy as np
from scipy.io import netcdf_file
url='https://raw.githubusercontent.com/pydata/xarray-data/a35297e9da2cc99c811014f0c8a4297345a5c28d/air_temperature.nc'
digest='c606b89c35970a2983b914b76df4adbb409003ef34aa7cfd7f582e41f307482b'
def extract(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('source file changed')
    with netcdf_file(path,'r',mmap=False) as f:
        t,y,x,a=[f.variables[k]for k in ('time','lat','lon','air')]
        assert a.dimensions==('time','lat','lon') and a.units==b'degK'
        raw=np.array(a[:96,:24,:48],dtype='<i2').tobytes()
        return dict(url=url,sha256=digest,attribution='NCEP reanalysis air temperature, NOAA PSL, Boulder, Colorado, USA, via pydata/xarray-data',
          origin=t.units.decode(),calendar=t.calendar.decode(),hours=t[:96].astype(int).tolist(),
          lat=y[:24].tolist(),lon=x[:48].tolist(),unit=a.units.decode(),factor=float(a.scale_factor),
          shape=[96,24,48],raw_sha256=hashlib.sha256(raw).hexdigest(),
          i16le=base64.b64encode(zlib.compress(raw,9)).decode())
if __name__=='__main__':
    with Path(sys.argv[2]).open('x')as f:json.dump(extract(sys.argv[1]),f,indent=1)
