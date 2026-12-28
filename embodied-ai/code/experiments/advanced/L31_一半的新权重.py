"""The pinned PhyAI control methods around a fault-injectable 2-parameter entry. No external server."""
import ast,hashlib,sys,json,threading,__future__,math
from pathlib import Path
from enum import Enum
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L31.json'
class Probe:
    def __init__(self):
        self.w=dict(a=2,b=3)
    def step(self,x):return self.w['a']*x+self.w['b']
    def begin_weight_update(self):self.loaded=set()
    def update_weights(self,weights):
        self.w.update(weights)
        self.loaded.update(weights)
    def finish_weight_update(self):
        if self.loaded!={'a','b'}:raise ValueError('incomplete probe')
        return True
    def abort_weight_update(self):self.loaded.clear()

def core():
    file='phyai/src/phyai/engine.py'
    d=json.loads((ROOT/'fixtures/advanced/phy.json').read_text())
    raw=(ROOT/'.cache/follow/phy/src'/file).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==d['files'][file]['sha256']
    nodes=[]
    for n in ast.parse(raw).body:
        if isinstance(n,ast.ClassDef) and n.name=='_WeightUpdateState':nodes.append(n)
        if isinstance(n,ast.ClassDef) and n.name=='EngineCore':
            fs=[f for f in n.body if isinstance(f,ast.FunctionDef) and f.name in
             ('step','version','_require_usable','begin_weight_update','update_weights','finish_weight_update','_abort_weight_update_locked','abort_weight_update')]
            nodes.extend(fs)
    ns={'Enum':Enum}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),file,'exec',flags=__future__.annotations.compiler_flag),ns)
    c=type('Core',(),{f.name:ns[f.name] for f in fs})()
    c._weight_update_state=ns['_WeightUpdateState'].IDLE
    c._version=7
    c._closed=False
    c._model_lock=threading.Lock()
    c._weight_update_lock=threading.Lock()
    c._dumper=None
    c.entry=Probe()
    return c

def control():
    result={}
    for mode in ('clean','abort','short','ok'):
        c=core()
        c.begin_weight_update()
        assert c._model_lock.locked()
        if mode!='clean':c.update_weights({'a':4})
        if mode=='ok':c.update_weights({'b':1})
        if mode in ('clean','abort'):c.abort_weight_update()
        else:
            try:c.finish_weight_update(version=8)
            except ValueError:assert mode=='short'
        assert not c._model_lock.locked()
        try:accepted=[c.step(x) for x in [1,2]]
        except RuntimeError as ex:
            assert 'partially applied' in str(ex)
            accepted=None
        result[mode]=dict(version=c.version,state=c._weight_update_state.value,params=c.entry.w,read=accepted)
    return result

def two_slots():
    pins={7:set(['A'])}
    ready=7
    slots={7:(2,3)}
    def compute(v,x):
        a,b=slots[v]
        return a*x+b
    trace=[]
    def mark(name):trace.append([name,ready,len(slots),sum(len(v) for v in pins.values())])
    mark('start')
    slots[8]=(4,1)
    pins[8]=set()
    mark('built')
    ready=8
    pins[8].add('B')
    mark('published')
    assert len(slots)==2 and pins[7]
    # A is cancelled, but its device read is pending.
    mark('cancel A')
    old=compute(7,2)
    stored=compute(ready,2)
    pins[7].remove('A')
    del slots[7],pins[7]
    mark('last reader')
    slots[9]=(8,1)
    mark('admit 9')
    return dict(old=old,new=stored,trace=trace)

def training():
    # One fixed event; compare a change in the denominator with the same numerator.
    def actor(p,old):
        r=p/old
        grad=-r*(1-p) if r<1.28 else 0.
        return dict(ratio=r,gradient=grad)
    # Normal with fixed standard deviation and point x=.25
    def density(mean):return -.5*((.25-mean)/.10)**2
    return dict(good=actor(.69,.60),wrong=actor(.69,.50),
            correct_ratio=math.exp(density(.22)-density(.2)),wrong_ratio=math.exp(density(.22)-density(.1)))

if __name__=='__main__':
    saved='--records' in sys.argv
    native=json.loads(OUT.read_text())['control'] if saved else control()
    assert native['clean']['read']==[5,7] and native['ok']['read']==[5,9] and native['ok']['version']==8
    for k in ['abort','short']:
        assert native[k]['read'] is None and native[k]['state']=='poisoned' and native[k]['version']==7
    r=dict(control=native,slots=two_slots(),training=training())
    if saved:assert r==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(r,indent=2)+'\n')
    print(r)
