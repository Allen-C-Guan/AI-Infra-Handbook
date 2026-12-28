"""Control the byte-table contents while varying only their address spacing."""
from packet import *
def main(root,seed):
    dev,wait,meta=setup(True)
    folder=Path(root).resolve()
    lib=c.CDLL(str(folder/'packet.so'));lib.launch19.argtypes=[c.c_void_p]*4+[c.c_int]*2
    lib.launch19.restype=c.c_int
    count=2048
    v=t.arange(count*64*37,dtype=t.float32).reshape(-1,37)
    x=v.to(dev)
    buf=t.full((count*128*37+64,),-999.,device=dev)
    data,ids=maps(32,True);ans=v[t.from_numpy(ids)]
    table=encode(data)
    replicated=np.tile(table,count)
    y=buf[32:-32].view(-1,37)
    idx=t.from_numpy(ids).to(dev)
    jobs={'native':lambda:t.index_select(x,0,idx,out=y),
        'one':bind(lib,32,True,table,x,buf),
        'copies':bind(lib,32,False,replicated,x,buf)}
    for fn in jobs.values():
        buf.fill_(-999.);wait();check(fn(),ans);wait()
        assert bool((buf[:32]==-999).all()and(buf[-32:]==-999).all())
    tm=timing(jobs,wait,seed,41,16)
    capture=profile(jobs,folder/'equal',n=13,seed=seed)
    for fn in jobs.values():wait();check(fn(),ans)
    print('EQUAL',tm['median'],flush=True)
    save(folder/'replicas.json',dict(about=meta,expect=info(ans),table=sha(table.tobytes()),copies=sha(replicated.tobytes()),
         clock=tm,profile=capture,binary=sha((folder/'packet.so').read_bytes())))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
