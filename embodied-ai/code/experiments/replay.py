"""E01. Inspect recorded signals. Queue experiment uses a separate synthetic clock."""

import csv
import json
import sys
from pathlib import Path

rows = list(csv.DictReader(open("results/episode.csv")))


def simulate(latencies, latest):
    # Arrival every 100 ms, non-preemptive server, no speculative actions.
    now = 0
    log = []
    i = 0
    while i < len(latencies):
        if latest:
            i = min(len(latencies) - 1, max(i, now // 100))
        now = max(i * 100, now) + latencies[i]
        log.append([i, now, now - i * 100])
        i += 1
    return log


def main():
    assert len(rows) == 135 and all(int(r["frame"]) == j for j, r in enumerate(rows))
    indices = [0, 54, 55, 56, 58, 60, 61, 63, 65, 73, 90, 100, 122, 124, 126, 131, 134]
    if len(sys.argv) > 1:
        indices = [int(a) for a in sys.argv[1:]]
    for i in indices:
        r = rows[i]
        print(
            i,
            "g",
            round(float(r["g"])),
            "gap",
            round(float(r["gap"]), 5),
            "z",
            round(float(r["z"]), 5),
        )
    report = {}
    for latest in (False, True):
        log = simulate([180] * 6, latest)
        report["latest" if latest else "fifo"] = log
        print("latest" if latest else "fifo", log)
    Path("results/clock.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
