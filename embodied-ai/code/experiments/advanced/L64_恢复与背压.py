"""One-sink transaction example, two interrupted commits. Backpressure modeled by admission credits."""
from pathlib import Path
import sys,sqlite3,json,hashlib,tempfile,time,statistics
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L64-sink.json'
def sha(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sink(p,version,fail,dbfile):
    def open_store():
        db=sqlite3.connect(dbfile)
        db.execute('pragma synchronous=FULL')
        db.execute('pragma temp_store=MEMORY')
        db.execute('create table if not exists samples (version text,seq int, k text, payload text, digest text, ok int, primary key(version,seq),unique(version,k))')
        return db
    db=open_store()
    seen=[]
    def commit(db,j,inject=None,changed=False):
        row=p[j]
        key=sha([version,1283,row['pts'],row['size'],[0,1]])
        valid=(row['id']%13!=0)
        data=row if valid else dict(id=row['id'],error='withheld_view')
        body=json.dumps(data,sort_keys=True,separators=(',',':'))
        if changed:body+=' '
        old=db.execute('select digest,k from samples where version=? and seq=?',(version,j)).fetchone()
        if old:
            if old!=(sha(body),key):raise ValueError('key reused for different content')
            return 'duplicate'
        db.execute('insert into samples values(?,?,?,?,?,?)',(version,j,key,body,sha(body),int(valid)))
        if inject=='before':
            db.close()
            return 'unconfirmed'
        db.commit()
        if inject=='after':
            db.close()
            return 'unconfirmed'
        return 'ok'
    begin=time.perf_counter_ns()
    for j in range(len(p)):
        tag={9:'before',19:'after'}.get(j) if fail else None
        state=commit(db,j,tag)
        if state=='unconfirmed':
            db=open_store()
            seen.append([j,db.execute('select count(*) from samples where version=?',(version,)).fetchone()[0],commit(db,j)])
    write_ns=time.perf_counter_ns()-begin
    start=time.perf_counter_ns()
    rows=db.execute('select seq,k,payload,digest,ok from samples where version=? order by seq',(version,)).fetchall()
    assert len(rows)==len(p) and all(s[0]==i and s[3]==sha(s[2]) for i,s in enumerate(rows))
    selected=[json.loads(s[2]) for s in rows if s[4]]
    assert selected==[r for r in p if r['id']%13]
    read_ns=time.perf_counter_ns()-start
    try:commit(db,0,changed=True)
    except ValueError:pass
    else:raise AssertionError
    db.close()
    return dict(valid=len(selected),hash=sha(rows),loss=seen),[write_ns,read_ns]
def credits(cap):
    # An item needs a credit until its ordered result is consumed.
    clock=0
    out=[]
    next_id=0
    flight={}
    peak=0
    while len(out)<64:
        while len(flight)<cap and next_id<64:
            flight[next_id]=clock+(28 if next_id in (0,21,42) else 2)
            next_id+=1
        peak=max(peak,len(flight))
        ready=flight.pop(len(out))
        clock=max(clock,ready)+1
        out.append(clock)
    return [cap,peak,out[-1]]
def run():
    p=json.loads(P.with_name('L64.json').read_text())['reference']
    cache=ROOT/'.cache/follow'
    cache.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        records=[]
        for j in range(5):
            file=str(Path(tmp)/str(j))
            normal,a=sink(p,'v1',False,file)
            failed,b=sink(p,'v1',True,file+'b')
            new,_=sink(p,'v2',False,file)
            assert normal['hash']==failed['hash']!=new['hash']
            records.append((a,b))
    return dict(normal=normal,failed=failed,new=new,credits=[credits(k) for k in (1,4,8,16,64)]),records
if __name__=='__main__':
    d,t=run()
    assert d['failed']['valid']==59 and d['failed']['loss']==[[9,9,'ok'],[19,20,'duplicate']]
    if '--records' in sys.argv:
        raw=json.loads(P.read_text())
        assert d==raw['proof']
        t=raw['ns']
    else:P.write_text(json.dumps(dict(proof=d,ns=t),indent=2)+'\n')
    print(d['failed'],d['credits'],[[round(statistics.median(r[i][k] for r in t)/1e6,3) for k in (0,1)] for i in (0,1)])
