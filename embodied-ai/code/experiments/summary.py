import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with open("results/" + path + ".csv") as fp:
        return list(csv.DictReader(fp))


def save(path, items):
    with open("results/" + path + ".csv", "w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def col(items, k):
    return np.array([float(i[k]) for i in items])


def median(items, k):
    return round(float(np.median(col(items, k))), 4)


items = read("steps")
by = defaultdict(list)
for x in items:
    by[tuple(x[k] for k in ["fmt", "workers", "queue", "pin", "rep"])].append(x)
assert len(by) == 45 and all(len(v) == 128 for v in by.values())
runs = []
for (fmt, w, q, p, rep), steps in sorted(by.items()):
    span = float(steps[-1]["end_ms"])
    runs.append(
        dict(
            fmt=fmt,
            workers=w,
            queue=q,
            pin=p,
            rep=rep,
            rate=8 * len(steps) * 1000 / span,
            wait_frac=100 * col(steps, "wait_ms").sum() / span,
            wait_avg=col(steps, "wait_ms").mean(),
            wait_p95=np.percentile(col(steps, "wait_ms"), 95),
            step_p95=np.percentile(col(steps, "step_ms"), 95),
            copy_ms=median(steps, "copy_range_ms"),
            train_ms=median(steps, "train_range_ms"),
            cpu=float(steps[-1]["proc_cpu_s"]) * 1000 / span,
            avg_step=span / len(steps),
            peak_rss_mib=float(steps[-1]["rss_peak_kb"]) / 1024,
            loss=float(steps[-1]["loss"]),
        )
    )
save("runs", runs)
for f in ["png", "mp4"]:
    for rep in range(3):
        assert (
            np.ptp([x["loss"] for x in runs if x["fmt"] == f and int(x["rep"]) == rep])
            < 1e-6
        )
for filename, group, source in [
    ("training_summary", 4, runs),
    ("reader_summary", 2, read("reader")),
    ("path_summary", 1, read("fullpath")),
]:
    groups = defaultdict(list)
    labels = list(source[0])
    if "rep" in labels:
        labels.remove("rep")
    for x in source:
        if filename == "path_summary" and x["rep"] == "0":
            continue
        groups[tuple(x[k] for k in labels[:group])].append(x)
    rows = []
    for k, v in sorted(groups.items()):
        r = dict(zip(labels[:group], k))
        r.update({l: median(v, l) for l in labels[group:]})
        if "rate" in r:
            r.update(lo=round(min(col(v, "rate")), 2), hi=round(max(col(v, "rate")), 2))
        rows.append(r)
    save(filename, rows)
    print(Path("results/" + filename + ".csv").read_text())
