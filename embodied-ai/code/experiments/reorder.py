"""Read a bounded lookahead sorted by physical frame. Restore the permutation before delivery."""

import hashlib
import random
from pathlib import Path

import benchmark as b
import numpy as np
from benchmark import clock, dump, plan


def run(fmt, ids, w):
    r = b.Reader(fmt)
    r.read([4, 6])
    total = 0
    positions = list(range(len(ids)))
    out = np.empty((len(ids), 2, 256, 256, 3), dtype=np.uint8)
    t0 = clock()
    for start in range(0, len(ids), w):
        tile = positions[start : start + w]
        order = sorted(tile, key=ids.__getitem__) if w > 1 else tile
        for cam, track in enumerate(r.streams):
            for j in order:
                k = ids[j]
                # Advance without RGB conversion to the next requested frame in this GOP.
                if (
                    w > 1
                    and track.expect is not None
                    and track.expect < k
                    and k // 16 == (track.expect - 1) // 16
                ):
                    while track.expect < k:
                        assert next(track.it).pts == track.expect * track.dt
                        track.expect += 1
                        total += 1
                out[j, cam], n = track.read(k)
                total += n
    dt = clock() - t0
    r.close()
    return dict(
        lookahead=w,
        rate=len(ids) / dt,
        amplification=total / (len(ids) * 2),
        frames=total,
        digest=hashlib.sha256(memoryview(out)).hexdigest(),
    )


if __name__ == "__main__":
    b.blobs = {
        "g16": [(Path("fixtures/control") / f"g16-{c}.mp4").read_bytes() for c in (0, 1)]
    }
    stats = []
    for rep in range(3):
        ids = plan("random", 512, 384, 42 + rep)
        windows = [1, 8, 64, 384]
        random.Random(17 + rep).shuffle(windows)
        group = [dict(rep=rep, **run("g16", ids, w)) for w in windows]
        assert len(set(x["digest"] for x in group)) == 1
        stats += group
        dump("reorder.csv", stats)
        print(group)
