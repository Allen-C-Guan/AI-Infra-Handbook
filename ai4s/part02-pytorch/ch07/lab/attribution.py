"""Read the different storage footprints behind equivalent programs."""
import torch as t
from compare import path,inputs
from pathlib import Path
import sys,json,collections
def main():
    m,x=inputs();results={}
    for kind in ('eager','separate','packed'):
        g=path(m,x,kind,True)[2]
        by_storage={}
        for item in g['events']:
            if item['kind']=='pack' and item['ticket'] in g['peak_tickets']:
                s=by_storage.setdefault(item['storage'],dict(size=item['storage_bytes'],readers=[]))
                s['readers'].append([item['ticket'],item['shape'],item['stride'],item['offset']])
        sizes=collections.Counter(v['size']for v in by_storage.values())
        assert sum(k*v for k,v in sizes.items())==g['peak']
        results[kind]=dict(sizes=sizes,storages=by_storage)
    return results
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(main(),indent=2))
