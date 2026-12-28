"""Event time and available time; immutable manifests; descendant closure for a two-parent sample."""
import sqlite3,sys,json
from pathlib import Path
P=Path(__file__).resolve().parents[2]/'results/advanced/L59-late.json'
def run():
    db=sqlite3.connect(':memory:')
    db.executescript("""
    CREATE TABLE objects(id TEXT PRIMARY KEY,available INT NOT NULL);
    CREATE TABLE edge(parent TEXT,child TEXT,PRIMARY KEY(parent,child));
    CREATE TABLE label(id TEXT PRIMARY KEY,item TEXT,event_tick INT,available INT,value TEXT);
    """)
    def add(i,t,*parents):
        for p in parents:
            assert db.execute("select available from objects where id=?",(p,)).fetchone()[0]<=t
        db.execute('insert into objects values(?,?)',(i,t))
        db.executemany("insert into edge values(?,?)",[(p,i) for p in parents])
    add('1283',1)
    add('1287',1)
    add('A',2,'1283')
    add('B',2,'1287')
    add('mixed',3,'A','B')
    add('mixed_view',4,'mixed')
    add('train_v1',6,'mixed_view')
    add('policy_v1',7,'train_v1')
    add('B_only',7,'B')
    db.executemany('insert into label values(?,?,?,?,?)',[('weak','A',55,3,'closing'),('review','A',55,9,'closing_only')])
    def at(t):
        return db.execute("SELECT id,value FROM label WHERE item='A' AND available<=? ORDER BY available DESC,id LIMIT 1",(t,)).fetchone()
    def invalid(i):
        rows=db.execute("""WITH RECURSIVE bad(id) AS
        (SELECT ? UNION SELECT child FROM edge JOIN bad ON edge.parent=bad.id)
        SELECT id FROM bad ORDER BY id""",(i,)).fetchall()
        return [r[0] for r in rows]
    revoked=invalid('1283')
    report=dict(old=at(6),new=at(10),revoked=revoked,retained=[i for i, in db.execute('select id from objects order by id') if i not in revoked])
    db.close()
    return json.loads(json.dumps(report))
if __name__=='__main__':
    d=run()
    assert 'policy_v1' in d['revoked'] and 'B_only' in d['retained'] and d['old']!=d['new']
    print(d)
    if '--records' in sys.argv:assert d==json.loads(P.read_text())
    else:P.write_text(json.dumps(d,indent=2)+'\n')
