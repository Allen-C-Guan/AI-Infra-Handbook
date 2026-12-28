"""Compare device kernel spans inside a steady window. All trace times are in us."""

import csv
import json
import statistics
from decimal import Decimal as D

report = []
for fmt in ("mp4", "png"):
    tr = json.load(open("results/trace8_" + fmt + ".json"))
    hw = next(
        x["pid"]
        for x in tr
        if x["name"] == "process_name" and x["args"]["name"] == "Ascend Hardware"
    )
    dev = [
        r
        for r in tr
        if r.get("pid") == hw and r["ph"] == "X" and r["name"].startswith("aclnn")
    ]
    for s in tr:
        if not s["name"].startswith("ProfilerStep#"):
            continue
        idx = int(s["name"].split("#")[-1])
        if not 28 <= idx <= 47:
            continue
        a = D(s["ts"])
        b = a + D(str(s["dur"]))
        work = sorted(
            (D(x["ts"]), D(x["ts"]) + D(str(x["dur"])))
            for x in dev
            if a <= D(x["ts"]) < b
        )
        assert len(work) == 40
        span = work[-1][1] - work[0][0]
        covered = D(0)
        prev = a
        for start, end in work:
            covered += max(D(0), end - max(prev, start))
            prev = max(end, prev)
        report.append(
            dict(
                fmt=fmt,
                step=idx,
                wall_us=float(b - a),
                kernel_span_us=float(span),
                kernel_covered_us=float(covered),
                gap_us=float(span - covered),
            )
        )
    samples = [r for r in report if r["fmt"] == fmt]
    print(
        fmt,
        len(samples),
        {
            k: round(statistics.median(r[k] for r in samples), 2)
            for k in list(samples[0])[2:]
        },
    )
with open("results/trace_spans.csv", "w") as fp:
    w = csv.DictWriter(fp, fieldnames=list(report[0]))
    w.writeheader()
    w.writerows(report)
