"""NPU cache intervention. Empty A, reuse A, empty B, separate worker processes."""
from pathlib import Path
import json,os,sys,subprocess,time,hashlib,re,collections
def census():
    d=Path(os.environ['ASCEND_CACHE_PATH'])/'kernel_cache'
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(d.rglob('*.o'))}
def visit(src,dest):
    from specimen import inputs,reference,make,compatible,dump,t
    from device import setup
    from unittest.mock import patch
    air,_=setup()
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    xs=inputs(src,9)
    expected=[reference(x)[0]for x in xs]
    devices=[tuple(v.to('npu:0')for v in row)for row in xs]
    t.npu.synchronize()
    backend=air.get_npu_backend()
    stages=[]
    def receive(gm,args):
        row['received']=True
        return backend(gm,args)
    original=G.compile
    def compile_graph(self,*args,**kw):
        first=not self._is_compiled
        begin=time.perf_counter_ns()
        y=original(self,*args,**kw)
        us=(time.perf_counter_ns()-begin)/1e3
        if first:row['ge_us']=us
        return y
    fn=make('static',receive)
    initial=prev=census()
    with patch.object(G,'compile',compile_graph):
        for k in (0,1,7,8,0):
            row=dict(index=k,received=False)
            stages.append(row)
            begin=time.perf_counter_ns()
            value=fn(*devices[k])
            t.npu.synchronize()
            row['total_us']=(time.perf_counter_ns()-begin)/1e3
            row['diff']=compatible(value.cpu(),expected[k])
            now=census()
            row.update(add=[s for s in now if s not in prev],changed=[s for s in now if s in prev and now[s]!=prev[s]])
            prev=now
    dump(dest,dict(before=initial,after=prev,stages=stages))
def test(src,root):
    root=root.resolve();root.mkdir()
    case={}
    for tag,store in [('empty','A'),('reuse','A'),('other','B')]:
        d=root/store;d.mkdir(exist_ok=True)
        env=dict(os.environ,ASCEND_CACHE_PATH=str(d),TORCHINDUCTOR_CACHE_DIR=str(root/('cache-'+tag)))
        out=root/(tag+'.json')
        with out.with_suffix('.log').open('x')as stream:
            subprocess.run([sys.executable,__file__,str(src),str(out),'worker'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        case[tag]=z=json.loads(out.read_text())
        print(tag,len(z['before']),len(z['after']),[(r['index'],r['received'],len(r['add']),r.get('ge_us'))for r in z['stages']],flush=True)
    with (root/'result.json').open('x')as stream:json.dump(case,stream,indent=1)
if __name__=='__main__':
    (visit if len(sys.argv)==4 else test)(Path(sys.argv[1]),Path(sys.argv[2]))
