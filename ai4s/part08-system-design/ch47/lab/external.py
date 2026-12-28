"""A separate evaluation service and its client. SQLite receipt plus delayed reply and retry."""
from protocol import digest,wire
import sqlite3,json,math
from dataclasses import dataclass,asdict,replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event

@dataclass(frozen=True)
class Evaluation:
    observation:str
    revision:str
    field:tuple
    theta:tuple
    unit:str
    evaluator:str='square-v1'
    def body(self):
        if self.unit not in ('m2','cm2')or self.evaluator!='square-v1':raise ValueError('unknown observable')
        if len(self.field)!=2 or len(self.theta)!=1 or not all(map(math.isfinite,self.field+self.theta)):raise ValueError('payload')
        return dict(observation=self.observation,revision=self.revision,input=digest(self.field),
                    theta=self.theta,unit=self.unit,evaluator=self.evaluator)
    def key(self):return digest(self.body())

def external(db,job,gate=None,drop=False):
    # Pure evaluation. A duplicate may recompute it. Published receipts must agree.
    key=job.key();body=wire(job.body())
    value=(job.field[0]*job.theta[0]-job.field[1])**2
    if job.unit=='cm2':value*=10000
    resp=wire(dict(id=key,value=value,unit=job.unit))
    cx=sqlite3.connect(db)
    try:
        with cx:
            added=cx.execute('INSERT OR IGNORE INTO results VALUES(?,?,?,?)',(job.observation,key,body,resp)).rowcount
            row=cx.execute('SELECT id,body,response FROM results WHERE obs=?',(job.observation,)).fetchone()
            if row!=(key,body,resp):raise ValueError('intent reused')
    finally:cx.close()
    if gate:
        gate[0].set()
        if not gate[1].wait(15):raise TimeoutError('held reply')
    if drop:raise ConnectionError('receipt lost')
    return json.loads(resp),added

def case(db):
    def refused(fn):
        try:fn()
        except ValueError as e:return str(e)
        raise AssertionError('expected validation error')
    db=str(db)
    cx=sqlite3.connect(db)
    cx.execute("CREATE TABLE results(obs TEXT PRIMARY KEY,id TEXT UNIQUE,body TEXT,response TEXT)")
    a=Evaluation('scan-1','field-v1',(2.,3.),(1.,),'m2')
    b=replace(a,observation='scan-2',theta=(2.,))
    c=replace(a,observation='scan-3',unit='cm2')
    d=replace(a,observation='scan-4',revision='field-v2')
    ledger={};arrivals=[]
    def consume(expected,row):
        res,added=row
        if res['id']!=expected.key() or res['unit']!=expected.unit:raise ValueError('foreign reply')
        first=res['id']not in ledger
        if ledger.setdefault(res['id'],res)!=res:raise ValueError('conflict')
        arrivals.append([expected.observation,res['value'],added,first])
    gate=Event(),Event()
    with ThreadPoolExecutor(max_workers=2)as pool:
        late=pool.submit(external,db,a,gate)
        try:
            assert gate[0].wait(10)
            second=pool.submit(external,db,b).result()
            wrong=refused(lambda:consume(a,second))
            consume(b,second)
            consume(a,external(db,a))
        finally:gate[1].set()
        consume(a,late.result())
        try:external(db,c,drop=True)
        except ConnectionError:pass
        else:raise AssertionError('lost reply required')
        consume(c,external(db,c))
        consume(d,external(db,d))
    mismatch=refused(lambda:external(db,replace(a,unit='cm2')))
    unknown=refused(lambda:external(db,replace(a,unit='m')))
    rows=cx.execute('SELECT obs,id,body,response FROM results ORDER BY obs').fetchall()
    cx.close()
    assert len(rows)==len(ledger)==4 and len(arrivals)==5
    assert [u[1]for u in arrivals]==[1.,1.,1.,10000.,1.]
    return dict(requests=[asdict(x)for x in (a,b,c,d)],arrivals=arrivals,receipts=rows,
                conflict=mismatch,wrong=wrong,unit=unknown)
