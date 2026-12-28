"""Run via common/env.sh. Measure hot inputs, then SGD steps. One device only."""

import argparse
import csv
import random
import resource
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from series import VFILES, Track, records, rgb, table

B = 8


def dump(path, items):
    with open("results/" + path, "w") as out:
        w = csv.DictWriter(out, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def plan(kind, n, count, seed):
    rng = np.random.default_rng(seed)
    if kind == "seq":
        return list(range(count))
    if kind == "random":
        return rng.permutation(n)[:count].tolist()
    # Non-overlapping 4-step windows, no crossing episode boundaries.
    good = [
        i
        for i in range(0, n - 3, 4)
        if rows[i]["episode_index"] == rows[i + 3]["episode_index"]
    ]
    starts = rng.choice(good, size=count // 4, replace=False)
    return [int(i + j) for i in starts for j in range(4)]


class Reader:
    def __init__(self, fmt):
        self.fmt = fmt
        self.offset = 0
        self.streams = []
        if fmt == "mp4":
            self.streams = [Track(f) for f in VFILES]
            self.offset = rows[0]["pts_index"]
        if fmt.startswith("g"):
            self.streams = [Track(BytesIO(b)) for b in blobs[fmt]]

    def read(self, ids):
        raw = 0
        x = np.empty((len(ids), 2, 256, 256, 3), dtype="uint8")
        for k, i in enumerate(ids):
            for c in (0, 1):
                if not self.streams:
                    x[k, c] = rgb(images[c][i])
                    raw += 1
                else:
                    x[k, c], m = self.streams[c].read(i + self.offset)
                    raw += m
        return x, raw

    def close(self):
        for st in self.streams:
            st.close()


def warm_scan():
    out = []
    for rep in range(4):
        for org in (
            ["lerobot", "HuggingFaceVLA"] if rep % 2 else ["HuggingFaceVLA", "lerobot"]
        ):
            t0 = clock()
            tb = table(org)
            elapsed = clock() - t0
            out.append(
                dict(
                    rep=rep,
                    org=org,
                    rows=len(tb),
                    arrow_bytes=tb.nbytes,
                    read_ms=elapsed * 1e3,
                )
            )
            del tb
    dump("parquet.csv", out)


def hot():
    out = []
    for rep in range(3):
        todo = [
            (f, k)
            for f in ["png", "mp4", "g2", "g16"]
            for k in ["seq", "random", "window"]
        ]
        random.Random(42 + rep).shuffle(todo)
        for fmt, kind in todo:
            ids = plan(kind, 512, 384, 42 + rep)
            r = Reader(fmt)
            r.read([22, 26])
            ct = time.process_time()
            t = clock()
            count = 0
            for j in range(0, len(ids), B):
                x, m = r.read(ids[j : j + B])
                count += m
            dt = clock() - t
            out.append(
                dict(
                    rep=rep,
                    fmt=fmt,
                    pattern=kind,
                    samples=len(ids),
                    elapsed=dt,
                    rate=len(ids) / dt,
                    cpu_sec=time.process_time() - ct,
                    frames=count,
                    amplification=count / (2 * len(ids)),
                )
            )
            r.close()
            print(out[-1], flush=True)
            dump("reader.csv", out)


def train(device, smoke=False):
    import torch
    import torch_npu
    from torch import nn

    torch.npu.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(707)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = nn.Sequential(
                nn.Conv2d(3, 16, 4, stride=4),
                nn.ReLU(),
                nn.Conv2d(16, 32, 4, stride=4),
                nn.ReLU(),
                nn.AvgPool2d(4),
            )
            self.head = nn.Sequential(
                nn.Linear(2 * 32 * 4 * 4 + 8, 256), nn.ReLU(), nn.Linear(256, 7)
            )

        def forward(self, z, s):
            x = z.reshape(B * 2, 256, 256, 3).permute(0, 3, 1, 2).float() / 255.0
            x = self.vision(x).reshape(B, -1)
            return self.head(torch.cat([x, s], dim=1))

    model = Policy()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.003)
    states = np.array(
        [r["observation.state"] + r["action"] for r in rows], dtype=np.float32
    )

    def step(z, sa):
        opt.zero_grad(set_to_none=True)
        loss = (model(z, sa[:, :8]) - sa[:, 8:]).square().mean()
        loss.backward()
        opt.step()
        return loss

    def batch(reader, idx):
        t = clock()
        x, m = reader.read(idx)
        return torch.from_numpy(x), torch.from_numpy(states[idx]), m, clock() - t

    fixed = batch(Reader("png"), list(range(B)))
    constant = [x.to(device) for x in fixed[:2]]
    for _ in range(6):
        loss = step(*constant)
    torch.npu.synchronize()
    print("model warm", loss.item(), flush=True)
    events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    trace = []

    def run(fmt, w, q, pinned, rep, steps, profile=None):
        model.load_state_dict(initial)
        torch.npu.synchronize()
        work = threading.local()
        readers = []

        def load(idx):
            if not hasattr(work, "reader"):
                work.reader = Reader(fmt)
                readers.append(work.reader)
            x, sa, m, dt = batch(work.reader, idx)
            if pinned:
                x, sa = x.pin_memory(), sa.pin_memory()
            return x, sa, m, dt

        ids = plan("random", len(rows), (steps + 8) * B, 2026 + rep)
        chunks = [ids[i : i + B] for i in range(0, len(ids), B)]
        batches = iter(chunks)
        queue = deque()
        if w:
            pool = ThreadPoolExecutor(w)
            for _ in range(q):
                queue.append(pool.submit(load, next(batches)))
        # Warming the queue and training with the same eight batches in every schedule.
        for i in range(steps + 8):
            if i == 8:
                wall0 = clock()
                cpu0 = time.process_time()
            t = clock()
            if fmt == "resident":
                z, sa = constant
                m, dt = 0, 0
            elif not w:
                z, sa, m, dt = load(next(batches))
            else:
                z, sa, m, dt = queue.popleft().result()
                item = next(batches, None)
                if item is not None:
                    queue.append(pool.submit(load, item))
            a = clock()
            e0, e1, e2 = events
            e0.record()
            if fmt != "resident":
                # No copy/compute overlap on device. Host decoding may overlap.
                z = z.to(device, non_blocking=pinned)
                sa = sa.to(device, non_blocking=pinned)
            e1.record()
            loss = step(z, sa)
            e2.record()
            torch.npu.synchronize()
            end = clock()
            if i >= 8:
                trace.append(
                    dict(
                        rep=rep,
                        fmt=fmt,
                        workers=w,
                        queue=q,
                        pin=int(pinned),
                        i=i - 8,
                        start_ms=(t - wall0) * 1000,
                        wait_ms=(a - t) * 1000,
                        copy_range_ms=e0.elapsed_time(e1),
                        train_range_ms=e1.elapsed_time(e2),
                        step_ms=(end - t) * 1000,
                        batch_decode_ms=dt * 1000,
                        frames=m,
                        loss=loss.item(),
                        rss_peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        proc_cpu_s=time.process_time() - cpu0,
                        end_ms=(end - wall0) * 1000,
                    )
                )
            if profile is not None and i < steps + 7:
                profile.step()
        if w:
            pool.shutdown()
        for r in readers:
            r.close()
        if profile is not None:
            profile.step()
        print(
            "train",
            rep,
            fmt,
            w,
            q,
            pinned,
            "samples/s",
            B * steps / (end - wall0),
            "loss",
            loss.item(),
            flush=True,
        )

    if args.mode == "investigate":
        prof = torch_npu.profiler
        for fmt in ("mp4", "png"):
            # End capture once the producer threads have joined.
            with prof.profile(
                activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                schedule=prof.schedule(wait=24, warmup=3, active=37, repeat=1),
                on_trace_ready=lambda p: p.export_chrome_trace(
                    "results/trace8_" + fmt + ".json"
                ),
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as p:
                run(fmt, 8, 16, True, 1, 56, profile=p)
        dump("profile_steps.csv", trace)
        return
    if smoke:
        run("png", 1, 2, True, 0, 4)
        run("mp4", 4, 8, False, 0, 4)
        dump("smoke.csv", trace)
        return
    for rep in range(3) if args.mode == "train" else []:
        todo = [("resident", 0, 0, False)] + [
            (f, w, q, p)
            for f in ["mp4", "png"]
            for w, q, p in [
                (0, 0, False),
                (1, 1, False),
                (4, 1, False),
                (4, 4, False),
                (4, 8, False),
                (4, 8, True),
                (8, 16, True),
            ]
        ]
        random.Random(12 + rep).shuffle(todo)
        for fmt, w, q, pin in todo:
            run(fmt, w, q, pin, rep, 128)
            dump("steps.csv", trace)
    # Independent profiler run. Never include these steps in throughput.
    try:
        prof = torch_npu.profiler
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            schedule=prof.schedule(wait=0, warmup=1, active=3, repeat=1),
            on_trace_ready=lambda p: p.export_chrome_trace("results/device_trace.json"),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as p:
            for _ in range(5):
                z, sa, m, dt = batch(Reader("png"), list(range(B)))
                step(z.to(device), sa.to(device))
                torch.npu.synchronize()
                p.step()
    except Exception as err:
        print("trace export", repr(err), flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument(
        "mode", choices=["reader", "train", "smoke", "trace", "investigate"]
    )
    pa.add_argument("--device", default="npu:0")
    args = pa.parse_args()
    if args.mode == "reader":
        warm_scan()
    rows, images = records()
    if args.mode == "reader":
        blobs = {
            f"g{g}": [
                (Path("fixtures/control") / f"g{g}-{c}.mp4").read_bytes() for c in (0, 1)
            ]
            for g in (2, 16)
        }
        hot()
    else:
        train(args.device, args.mode == "smoke")
