"""Build a portable evidence packet using fresh chapter runs in ai4s."""
import json,hashlib,sys
from pathlib import Path
def extract(book):
    out={}
    for group in ('first','second'):
        files={}
        def read(number,name):
            key=next(book.glob(f'part*/ch{number}/work/{group}/{name}.json')).relative_to(book).as_posix()
            b=(book/key).read_bytes()
            files[key]=hashlib.sha256(b).hexdigest()
            return json.loads(b)
        def times(blob,names):
            data=blob.get('us',blob.get('samples'))
            samples={k:data[k]for k in names}
            order=[[k for k in row if k in names]for row in blob['orders']]
            assert all(len(v)==len(order)for v in samples.values())
            return dict(order=order,samples=samples)
        a=read(26,'trials')['records']['skew_2048']
        fleet=read(26,'industry')
        b=fleet['cases']['skew_2048']
        assert a['input']==b['inputs']
        rows=dict(main=times(a['times']['front'],['index','page','two','matrix','whole','rotate','split']),
                  other=times(b['times']['front'],['page','matrix','flat']))
        large={}
        for k in ('base','fx'):
            u=read(17,'cold_'+k)
            large[k]=[u['first']['max_allocated']-u['before']['allocated'],
                      u['after_drop']['allocated']-u['before']['allocated'],
                      u['second']['max_allocated']-u['after_drop']['allocated']]
        net=read(17,'whole_npu')
        f,g=net['phases'].values()
        entry=dict(files=files,rows=rows,inputs=a['input'],large=large,package=net['packages'],
            infer=times(f['timing'],['base','fx','switch_jit']),
            train=times(g['timing'],['select_base','select_fx']),
            failures={k:v['failure'][1].splitlines()[0]for k,v in g['cases'].items()if v.get('failure')})
        u=read(41,'d-identity')['tracks']
        entry['geometry']={k:[v[1][0]for v in u[k]['rows']]for k in ('direct','shape','two')}
        r=read(26,'metrics')['pipe']['records']
        entry['stages']={k:[[float(t['Task Duration(us)'])for t in item['tasks']]for item in r
                        if item['pattern']=='skew'and item['tag']==k and item['turn']>0]for k in ('whole','split')}
        rawpath=f'part04-cann-and-kernels/ch26/work/{group}/fallback.txt'
        raw=(book/rawpath).read_bytes()
        files[rawpath]=hashlib.sha256(raw).hexdigest()
        entry['routing']=dict(warnings=[line.split("'")[1]for line in raw.decode().splitlines()if 'will fall back'in line],
             grad={k:x['natural_grad']for k,x in b['grad'].items()},
             tasks=[t['Type']for w in fleet['events']['windows']for t in w['tasks']if 'SegmentCsrKernelEntry' in t['Type']])
        out[group]=entry
    return out
if __name__=='__main__':
    with Path(sys.argv[2]).open('x')as f:json.dump(extract(Path(sys.argv[1])),f,indent=1)
