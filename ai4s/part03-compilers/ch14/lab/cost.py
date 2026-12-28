"""For each recorded network independently force one internal edge across the cut."""
from split import *
def force(net,node):
    g=nx.DiGraph()
    for u,v,c in net['edges']:g.add_edge(u,v,capacity=math.inf if c=='inf' else c)
    a=node+'_in';b=node+'_out'
    assert g.has_edge(a,b)
    cap=g[a][b]['capacity']
    g.add_edge(net['source'],a,capacity=math.inf)
    g.add_edge(b,net['sink'],capacity=math.inf)
    new=nx.minimum_cut_value(g,net['source'],net['sink'])
    return dict(weight=cap,forced_total=new)
def analyze(name,n,e,f,kind,budget):
    q=probe(name,'cut',[(n,e,f,kind)],budget)
    r=q['attempts'][0]
    assert r['matches'],r
    if name=='bonus':assert r['dw']==build(n,e,f,kind)[-1].tolist()
    fw=q['graphs']['fw']
    bw=q['graphs']['bw']
    op='aten.repeat_interleave.Tensor'
    which='fw'if op in fw['ops']else 'bw'
    assert fw['ops'].count(op)+bw['ops'].count(op)==1
    outputs=q['executions'][0]['outputs'][1:]
    inputs={v['storage']for v in r['inputs']}
    saved={v['storage']:v['extent']for v in outputs}
    for flow in q['networks']:
        flow['options']={k:force(flow,k)for k in ('primals_3','repeat_interleave')}
    return dict(model=name,n=n,e=e,f=f,kind=str(kind),budget=budget,location=which,dw=r.get('dw'),
        loss=r['loss'],saved=outputs,logical=sum(v['bytes']for v in outputs),held=sum(saved.values()),
        new=sum(v for k,v in saved.items()if k not in inputs),fw=fw['code'],bw=bw['code'],networks=q['networks'])
def main(path):
    t.set_num_threads(1)
    tests=[('dual',n,e,2,t.long,1.)for n in (4,8)for e in (2,3,4,5,6,8,9,12,24,64)]
    tests+=[('bonus',4,e,2,t.long,1.)for e in (2,3,4,5,8)]
    tests+=[('dual',4,e,2,t.int32,1.)for e in (3,4,5)]
    tests+=[('dual',4,3,f,t.long,b)for f,b in [(8,1.),(2,0.),(2,.5)]]
    results=[]
    for spec in tests:
        r=analyze(*spec)
        print(spec,r['location'],r['logical'],r['new'],[v['value']for v in r['networks']],flush=True)
        results.append(r)
    dump(path,results)
if __name__=='__main__':main(sys.argv[1])
