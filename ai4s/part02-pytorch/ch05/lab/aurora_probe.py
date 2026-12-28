"""Optional, separate process. Pass an audited checkout's aurora/ source directory."""
import hashlib,types,sys,json,importlib
from datetime import datetime
from dataclasses import replace
from pathlib import Path
import torch
import scipy

def main(src,out):
    digests={'batch':'a31c565037d51718cc45ef5259006a2d3f2165663d285fe4c7cb151a18376532',
             'normalisation':'917c48b6744c5a5907c20587652a86c20c4883a4b9aafad2ae36620eb65007df'}
    # Import only audited sources in an isolated interpreter. No model initialisation.
    package=types.ModuleType('aurora')
    package.__path__=[]
    sys.modules['aurora']=package
    for k in ('normalisation','batch'):
        p=src/(k+'.py')
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digests[k]:raise ValueError(str(p))
        mod=types.ModuleType('aurora.'+k);mod.__file__=str(p);mod.__package__='aurora'
        sys.modules[mod.__name__]=mod
        setattr(package,k,mod)
        exec(compile(data,str(p),'exec'),vars(mod))
    m=package.batch
    meta=m.Metadata(lat=torch.linspace(80,-80,5),lon=torch.arange(4.)*90,
                    time=(datetime(2025,2,1,12),),atmos_levels=(500,850))
    b=m.Batch({'2t':torch.arange(40.).view(1,2,5,4)}, {'z':torch.arange(20.).view(5,4)},
              {'t':torch.arange(80.).view(1,2,2,5,4)},meta)
    cropped=b.crop(2)
    tile=m.tile_batch(cropped,2)
    def desc(obj):
        x=obj.surf_vars['2t']
        return dict(grid=obj.spatial_shape,surface=x.shape,static=obj.static_vars['z'].shape,
                    upper=obj.atmos_vars['t'].shape,lat=obj.metadata.lat.tolist(),
                    times=len(obj.metadata.time),stride=x.stride(),storage=x.untyped_storage().nbytes(),
                    same_static=obj.static_vars['z'].data_ptr()==b.static_vars['z'].data_ptr(),
                    same_surface=x.data_ptr()==b.surf_vars['2t'].data_ptr())
    assert cropped.spatial_shape==(4,4) and desc(cropped)['same_surface']
    assert desc(tile)['same_static'] and not desc(tile)['same_surface']
    assert torch.equal(m.split_batch(tile,2)[1].surf_vars['2t'],cropped.surf_vars['2t'])
    fail={}
    for k,fn in [('lat',lambda:replace(meta,lat=meta.lat.flip(0))),
                 ('time',lambda:replace(b,metadata=replace(meta,time=()))),
                 ('levels',lambda:replace(b,metadata=replace(meta,atmos_levels=(500,))))]:
        try:fn()
        except ValueError as e:fail[k]=str(e)
        else:raise AssertionError
    data=dict(torch=torch.__version__,scipy=scipy.__version__,hashes=digests,original=desc(b),
              cropped=desc(cropped),tiled=desc(tile),rejected=fail)
    with out.open('x')as f:json.dump(data,f,indent=1)
    print(data['cropped'],data['tiled'])

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
