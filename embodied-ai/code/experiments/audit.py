import csv
import json
from pathlib import Path

import av
import numpy as np
from series import IDS, VFILES, Track, records, rgb


def encode(bufs, path, g):
    with av.open(str(path), mode="w") as out:
        s = out.add_stream("libsvtav1", rate=10)
        s.width = s.height = 256
        s.pix_fmt = "yuv420p"
        s.gop_size = g
        s.options = {
            "preset": "11",
            "crf": "30",
            "svtav1-params": f"lp=2:keyint={g}:scd=0",
        }
        for i, b in enumerate(bufs):
            fr = av.VideoFrame.from_ndarray(rgb(b), format="rgb24")
            fr.pts = i
            for pkt in s.encode(fr):
                out.mux(pkt)
        for pkt in s.encode(None):
            out.mux(pkt)


def stats(f):
    with av.open(str(f)) as c:
        s = c.streams.video[0]
        keys = [round(p.pts * s.time_base * 10) for p in c.demux(s) if p.is_keyframe]
        return dict(
            frames=s.frames,
            bytes=f.stat().st_size,
            timebase=str(s.time_base),
            keys=len(keys),
            spacing=sorted(set(map(int, np.diff(keys)))),
            codec=s.codec_context.name,
        )


def audit():
    rows, images = records()
    root = Path("results")
    episode = [r for r in rows if r["episode_index"] == 1283]
    with open(root / "episode.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "frame",
                "t",
                "global",
                "pts_index",
                "x",
                "y",
                "z",
                "rx",
                "ry",
                "rz",
                "q1",
                "q2",
                "gap",
                "ax",
                "ay",
                "az",
                "arx",
                "ary",
                "arz",
                "g",
            ]
        )
        for r in episode:
            state = r["observation.state"]
            w.writerow(
                [
                    r["frame_index"],
                    r["timestamp"],
                    r["index"],
                    r["pts_index"],
                    *state,
                    state[6] - state[7],
                    *r["action"],
                ]
            )
    d = Path("fixtures/control")
    d.mkdir(exist_ok=True)
    info = dict(
        paired=len(rows),
        episodes=[min(IDS), max(IDS)],
        tasks=sorted(set(r["task_index"] for r in rows)),
        video_start=rows[0]["pts_index"],
        video_end=rows[-1]["pts_index"],
        cameras=[],
    )
    for cam, bufs in enumerate(images):
        assert all(b.startswith(b"\x89PNG") for b in bufs)
        # Keep original PNG bytes. No recompression for printed stills or playback.
        for i in range(len(episode)):
            (d / f"{cam}-{i}.png").write_bytes(bufs[i])
        tr = Track(VFILES[cam])
        err = []
        mse = []
        shift = []
        prev = None
        for r, b in zip(rows, bufs):
            x = rgb(b).astype("float32")
            y, n = tr.read(r["pts_index"])
            assert x.shape == y.shape == (256, 256, 3)
            err.append(float(np.mean(abs(x - y))))
            mse.append(float(np.mean((x - y) ** 2)))
            if prev is not None and r["frame_index"] > 0:
                shift.append(float(np.mean(abs(x - prev))))
            prev = y
        tr.close()
        v = dict(
            source=stats(VFILES[cam]),
            png_bytes=sum(map(len, bufs)),
            png512=sum(map(len, bufs[:512])),
            mae=float(np.mean(err)),
            worst_mae=max(err),
            psnr=float(10 * np.log10(255**2 / np.mean(mse))),
            prev_mae=float(np.mean(shift)),
        )
        info["cameras"].append(v)
        print(v, flush=True)
    (root / "audit.json").write_text(json.dumps(info, indent=2))
    for cam, bufs in enumerate(images):
        for g in (2, 16):
            path = d / f"g{g}-{cam}.mp4"
            encode(bufs[:512], path, g)
            v = stats(path)
            tr = Track(path)
            v["mae"] = float(
                np.mean(
                    [
                        np.mean(abs(tr.read(i)[0].astype("float32") - rgb(bufs[i])))
                        for i in range(512)
                    ]
                )
            )
            tr.close()
            info["cameras"][cam][f"g{g}"] = v
            print(v, flush=True)
    (root / "audit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    audit()
