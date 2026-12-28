"""Direct in-process test of keyed backpressure. No simulated network timings."""
import asyncio
import json
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parents[2]/'results/series/channel.json'


def collect():
    from rlinf.scheduler.channel.channel_worker import LocalChannel
    ch=LocalChannel(maxsize=1)
    def state():return [ch.qsize(k) for k in ('a','b')]
    result=[]
    ch.put((17,0),1,'a',nowait=True)
    result.append(['a0',state()])
    try:ch.put((17,1),1,'a',nowait=True)
    except asyncio.QueueFull:result.append(['a1 full',state()])
    ch.put((41,0),1,'b',nowait=True)
    result.append(['b0',state()])
    try:ch.get('wrong',nowait=True)
    except asyncio.QueueEmpty:result.append(['wrong empty',state()])
    assert ch.get('a',nowait=True)==(17,0)
    ch.put((17,1),1,'a',nowait=True)
    result.append(['a0 consumed, a1 sent',state()])
    assert ch.get('b',nowait=True)==(41,0)
    assert ch.get('a',nowait=True)==(17,1)
    result.append(['empty',state()])
    return result


if __name__=="__main__":
    recorded="--records" in sys.argv
    events=json.loads(OUT.read_text()) if recorded else collect()
    assert [s for _,s in events]==[[1,0],[1,0],[1,1],[1,1],[1,1],[0,0]]
    if not recorded:OUT.write_text(json.dumps(events,indent=2)+'\n')
    print(events)
