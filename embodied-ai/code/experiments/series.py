"""Small, auditable paired reader for the pinned LIBERO subset."""

from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

cv2.setNumThreads(1)
CAMS = ("observation.images.image", "observation.images.image2")
IDS = range(1283, 1299)
FILES = range(311, 315)
VFILES = [Path(f"data/lerobot/videos/{cam}/chunk-000/file-028.mp4") for cam in CAMS]


def table(org, cols=None):
    return pq.read_table(
        [
            str(Path("data") / org / f"data/chunk-000/file-{i:03}.parquet")
            for i in FILES
        ],
        columns=cols,
        use_threads=False,
    )


def records():
    ep = pq.read_table(
        "data/lerobot/meta/episodes/chunk-000/file-000.parquet"
    ).to_pylist()
    png = table("HuggingFaceVLA")
    raw = table("lerobot")
    rows = raw.to_pylist()
    other = png.select(raw.column_names).to_pylist()
    assert len(rows) == len(other)
    indices = []
    chosen = []
    for i, r in enumerate(rows):
        e = r["episode_index"]
        if e not in IDS:
            continue
        assert r == other[i], (r, other[i])
        m = ep[e]
        assert r["index"] == m["dataset_from_index"] + r["frame_index"]
        assert abs(r["timestamp"] * 10 - r["frame_index"]) < 1e-4
        starts = [round(m[f"videos/{cam}/from_timestamp"] * 10) for cam in CAMS]
        assert starts[0] == starts[1] and all(
            m[f"videos/{c}/file_index"] == 28 for c in CAMS
        )
        r["pts_index"] = starts[0] + r["frame_index"]
        indices.append(i)
        chosen.append(r)
    assert len(chosen) == sum(ep[i]["length"] for i in IDS)
    assert np.all(np.diff([r["pts_index"] for r in chosen]) == 1)
    return chosen, [[png[c][i].as_py()["bytes"] for i in indices] for c in CAMS]


def rgb(buf):
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR_RGB)


class Track:
    """Seek only on a discontinuity. Count all output frames, including discarded ones."""

    def __init__(self, f):
        self.file = av.open(str(f) if isinstance(f, Path) else f)
        self.s = self.file.streams.video[0]
        self.s.thread_count = 1
        self.dt = 1 / (self.s.average_rate * self.s.time_base)
        assert int(self.dt) == self.dt and self.s.average_rate == 10
        self.expect = None

    def read(self, index):
        if index != self.expect:
            self.file.seek(
                int(index * self.dt), stream=self.s, backward=True, any_frame=False
            )
            self.it = self.file.decode(self.s)
        for count, fr in enumerate(self.it, 1):
            if fr.pts < index * self.dt:
                continue
            assert fr.pts == index * self.dt, (index, fr.pts, self.dt)
            self.expect = index + 1
            return fr.to_ndarray(format="rgb24"), count
        raise IndexError(index)

    def close(self):
        self.file.close()
