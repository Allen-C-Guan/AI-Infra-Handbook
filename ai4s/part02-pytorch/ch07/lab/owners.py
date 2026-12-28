"""Rebuild storage ownership after each event from the compact, tensor-free log."""
import argparse
from pathlib import Path
import json

def timeline(events):
    live = {}
    seen = set()
    for pos,e in enumerate(events,1):
        k = e['ticket']
        if e['kind']=='pack':
            assert k not in seen
            seen.add(k)
            live[k]=e
        ref=live[k]
        if e['kind']=='drop':
            del live[k]
        assert e['kind'] in ('pack','read','drop')
        owners = [i for i,a in live.items() if a['storage']==ref['storage']]
        sizes = {a['storage']:a['storage_bytes'] for a in live.values() if not a['parameter']}
        assert sum(sizes.values())==e['live']
        yield {**ref, **e, 'event':pos, 'owners_after':owners,
               'nonparameter_storages':len(sizes),
               'nonparameter_tickets':sum(not a['parameter'] for a in live.values())}
    assert not live

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('events',type=Path)
    ap.add_argument('--policy',default='full')
    ap.add_argument('--storage',type=int)
    ap.add_argument('--event',type=int)
    args=ap.parse_args()
    rows=json.loads(args.events.read_text())[args.policy]
    for item in timeline(rows):
        if args.storage is not None and item['storage']!=args.storage:continue
        if args.event is not None and item['event']!=args.event:continue
        print(json.dumps(item,ensure_ascii=False))
