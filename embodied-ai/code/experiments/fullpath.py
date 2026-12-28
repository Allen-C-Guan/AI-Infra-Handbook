"""Single thread, local files to a contiguous batch. Linux page cache left intact."""

import time

import benchmark as b
import numpy as np
import pyarrow.parquet as pq
from series import CAMS, IDS, records, table

out = []
b.rows, _ = records()
for rep in range(4):
    for fmt in ["png", "mp4"] if rep % 2 else ["mp4", "png"]:
        ids = b.plan("random", len(b.rows), 512, 2026 + rep)
        org = "lerobot" if fmt == "mp4" else "HuggingFaceVLA"
        start = time.perf_counter()
        t = table(org)
        meta = pq.read_table(
            f"data/{org}/meta/episodes/chunk-000/file-000.parquet",
            columns=["episode_index", "length"],
        )
        indices = np.where(np.isin(t["episode_index"].to_numpy(), list(IDS)))[0]
        assert len(indices) == len(b.rows)
        if fmt == "png":
            b.images = [[t[c][int(i)].as_py()["bytes"] for i in indices] for c in CAMS]
        r = b.Reader(fmt)
        opened = time.perf_counter()
        for j in range(0, len(ids), 8):
            x, m = r.read(ids[j : j + 8])
            if j == 0:
                first = time.perf_counter()
        end = time.perf_counter()
        out.append(
            dict(
                rep=rep,
                fmt=fmt,
                setup_ms=1000 * (opened - start),
                first_ms=1000 * (first - start),
                throughput=len(ids) / (end - start),
            )
        )
        r.close()
        b.images = None
        del t
        print(out[-1])
b.dump("fullpath.csv", out)
