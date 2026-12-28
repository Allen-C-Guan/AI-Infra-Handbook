"""Download only the slices needed for the two chapters, never the whole dataset."""

import concurrent.futures
import hashlib
import io
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

rev = {
    "lerobot": "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
    "HuggingFaceVLA": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
}
pinned = json.loads(Path("experiments/data.lock.json").read_text())
assert pinned["revisions"] == rev


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(org, path):
    f = Path("data") / org / path
    expected = pinned["files"].get(str(f))
    if f.exists() and f.stat().st_size > 100 and (not expected or sha(f) == expected):
        return f
    f.parent.mkdir(exist_ok=True, parents=True)
    for i in range(5):
        u = f"https://huggingface.co/datasets/{org}/libero/resolve/{rev[org]}/{path}"
        try:
            tmp = f.with_suffix(f.suffix + ".part")
            with urllib.request.urlopen(u, timeout=80) as src, tmp.open("wb") as o:
                while block := src.read(2**20):
                    o.write(block)
            assert tmp.stat().st_size > 100
            if path.endswith("parquet"):
                pq.ParquetFile(tmp)
            if expected and sha(tmp) != expected:
                raise ValueError(f"Checksum mismatch: {f}")
            tmp.rename(f)
            print(f, f.stat().st_size, flush=True)
            return f
        except Exception as e:
            print(path, repr(e)[:140], flush=True)
            time.sleep(1 + 2 * i)
    raise RuntimeError(path)


def jobs(ids):
    fs = set()
    for org in rev:
        es = pq.read_table(
            get(org, "meta/episodes/chunk-000/file-000.parquet")
        ).to_pylist()
        get(org, "meta/info.json")
        get(org, "meta/tasks.parquet")
        for idx in ids:
            e = es[idx]
            for key in ["data"] + (
                ["videos/observation.images.image", "videos/observation.images.image2"]
                if org == "lerobot"
                else []
            ):
                chunk = e[key + "/chunk_index"]
                fi = e[key + "/file_index"]
                path = f"{key}/chunk-{chunk:03}/file-{fi:03}." + (
                    "mp4" if key.startswith("videos") else "parquet"
                )
                fs.add((org, path))
    return sorted(fs)


def png_range(i):
    path = f"data/chunk-000/file-{i:03}.parquet"
    org = "HuggingFaceVLA"
    f = Path("data") / org / path
    if f.exists():
        pf = pq.ParquetFile(f)
    else:
        u = f"https://huggingface.co/datasets/{org}/libero/resolve/{rev[org]}/{path}"
        for size in (32768, 262144, 1048576):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(u, headers={"Range": f"bytes=-{size}"}),
                    timeout=45,
                ) as r:
                    if r.status != 206:
                        raise ValueError("Server ignored range")
                    raw = r.read()
                assert raw[-4:] == b"PAR1"
                n = struct.unpack("<I", raw[-8:-4])[0] + 8
                if len(raw) < n:
                    continue
                pf = pq.ParquetFile(io.BytesIO(b"PAR1" + raw[-n:]))
                break
            except Exception as err:
                print(f"footer {i}: {err}")
        else:
            pf = pq.ParquetFile(get(org, path))
    col = pf.schema.names.index("episode_index")
    stats = [
        pf.metadata.row_group(j).column(col).statistics
        for j in range(pf.num_row_groups)
    ]
    return min(x.min for x in stats), max(x.max for x in stats)


def physical(ids):
    left, right = 0, 376
    # The pinned export uses sorted, contiguous row groups. Validate again after decoding.
    bounds = {}
    while left < right:
        mid = (left + right) // 2
        bounds[mid] = png_range(mid)
        if bounds[mid][1] < min(ids):
            left = mid + 1
        else:
            right = mid
    jobs = []
    while left <= 376:
        a, b = bounds.get(left) or png_range(left)
        bounds[left] = (a, b)
        if a > max(ids):
            break
        jobs.append(("HuggingFaceVLA", f"data/chunk-000/file-{left:03}.parquet"))
        print("actual", left, a, b, flush=True)
        if b > max(ids):
            break
        left += 1
    for i in (55, 56):
        bounds[i] = png_range(i)
    Path("results/footer.json").write_text(json.dumps(bounds, indent=2, sort_keys=True))
    return jobs


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    ids = range(1283, 1299)
    inspect = "--inspect-footer" in sys.argv
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda x: get(*x), jobs(ids)))
    # Default to the locked file list, so an existing copy works completely offline.
    if inspect:
        physical(ids)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f: get(*f.split("/", 2)[1:]), pinned["files"]))
    for i in (55, 56, 311, 312, 313, 314):
        print("PNG", i, png_range(i))
    assert all(sha(Path(path)) == digest for path, digest in pinned["files"].items())
    Path("results/data.json").write_text(json.dumps(pinned, indent=2))
