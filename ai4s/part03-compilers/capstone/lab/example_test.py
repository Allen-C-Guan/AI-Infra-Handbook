"""Replay the printed tutorial snippet and its refusal. CPU-only."""
from pathlib import Path
import sys,re
from query import *
def check():
    if not __debug__:raise RuntimeError('enable assertions')
    code,=re.findall(r'^```python\n(.*?)^```',(Path(__file__).resolve().parents[1]/'README.md').read_text(),re.M|re.S)
    env={}
    exec(compile(code,'README.md','exec'),env)
    assert env['log'][0]['unchanged'] and len(env['answers'])==2
    x=env['args']
    x[-1][0]=128
    try:env['ask'](*x)
    except ValueError as exc:assert str(exc)=='range'
    else:raise AssertionError('invalid coordinate was accepted')
    print('example',digest(code.encode()))
if __name__=='__main__':check()
