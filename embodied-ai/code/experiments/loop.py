"""E11 and E12. A one-dimensional, deterministic teaching environment, not a physical robot or a VLA evaluation."""

from pathlib import Path
import math, statistics, random, json, csv


def save(name, rows):
    with Path("results", name + ".csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def error(delays, gain=0.8, k=32):
    # A command for every step, older measurements when the reporting channel lags.
    e = [10.0]
    for t in range(k):
        d = delays[t % len(delays)]
        e.append(e[-1] - gain * e[max(0, t - d)])
    return e


def delay():
    paths = {
        "fresh": [0],
        "one": [1],
        "two": [2],
        "spread": [0, 2, 0, 2],
        "cluster": [0, 0, 2, 2],
    }
    out = []
    for name, seq in paths.items():
        s = error(seq)
        for i, val in enumerate(s):
            out.append(dict(kind=name, step=i, error_mm=val))
        print(
            name,
            round(max(map(abs, s)), 4),
            round(s[-1], 4),
            sum(abs(x) > 0.5 for x in s),
        )
    save("e11_error", out)


# positions in mm, time in ms. One request at a time, next request after adoption.
# Event: has target been reached for 3 consecutive adopted commands? Timeout 2.0 s.
def replay(init, velocity, phase, costs, latency=5):
    pos = init
    index = 0
    t = 0
    stable = 0
    ages = []
    while t < 2000:
        t += int(math.ceil((latency + costs[(phase + index) % len(costs)]) / 20)) * 20
        if t > 2000:
            break
        ages.append(t - (sum(ages) if ages else 0))
        # Desired target at PREVIOUS sample time minus measured position
        old = t - ages[-1]
        u = max(-16, min(16, 0.65 * (velocity * old - pos)))
        pos += u
        index += 1
        stable = stable + 1 if abs(velocity * t - pos) <= 3 else 0
        if stable == 3:
            break
    return (
        int(stable == 3),
        min(t, 2000) if stable == 3 else 2000,
        index,
        statistics.mean(ages),
    )


def paired():
    data = json.load(open("results/e09_validate.json"))
    out = []
    for i in range(96):
        velocity = (i // 24) * 0.005
        start = (1 if i % 2 else -1) * (40 + 10 * (i % 6))
        phase = (i // 2) % 12
        r = dict(pair=i, mm_s=round(velocity * 1000, 3), initial=start, phase=phase)
        for key in ("eager", "updated"):
            vals = replay(start, velocity, phase, [row[key] for row in data])
            for label, val in zip(("ok", "time", "actions", "age"), vals):
                r[key + "_" + label] = val
        out.append(r)
    save("e12_pairs", out)
    for speed in [0, 5, 10, 15, None]:
        sub = [x for x in out if speed is None or x["mm_s"] == speed]
        print("speed", speed, len(sub))
        for key in ("eager", "updated"):
            ok = [r[key + "_time"] for r in sub if r[key + "_ok"]]
            print(
                key,
                len(ok),
                statistics.mean(ok or [0]),
                statistics.mean(r[key + "_time"] for r in sub),
            )
    n = len(out)
    gains = [x["updated_ok"] - x["eager_ok"] for x in out]
    rng = random.Random(2901)
    reps = sorted(statistics.mean(rng.choices(gains, k=n)) for _ in range(5000))
    print("empirical pair bootstrap", reps[124], reps[4874])


if __name__ == "__main__":
    delay()
    paired()
