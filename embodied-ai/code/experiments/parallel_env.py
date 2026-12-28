"""E03b. One independent MuJoCo slide per row. CPU or Ascend computes identical feedback."""

from pathlib import Path
import time, csv, statistics
import numpy as np
import mujoco
import torch
import torch_npu

torch.npu.set_device(0)
m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody>
<body><joint name="q" type="slide" axis="1 0 0"/><geom type="sphere" size=".03" mass=".1"/></body>
</worldbody><actuator><motor joint="q"/></actuator></mujoco>""")


def evaluate(n, group, device):
    states = [mujoco.MjData(m) for i in range(n)]
    for j, d in enumerate(states):
        d.qpos[0] = 0.1 * np.cos(j + 0.2)
    obs = np.empty((n, 2), dtype="float32")
    act = np.zeros(n, dtype="float32")
    stage = [0.0, 0.0, 0.0]
    for k in range(110):
        t0 = time.perf_counter()
        for j, d in enumerate(states):
            obs[j] = d.qpos[0], d.qvel[0]
        t1 = time.perf_counter()
        for j in range(0, n, group):
            x = obs[j : j + group]
            if device == "npu":
                x = torch.from_numpy(x).to("npu:0")
                u = -4 * x[:, 0] - 0.8 * x[:, 1]
                act[j : j + group] = u.cpu().numpy()
            else:
                act[j : j + group] = -4 * x[:, 0] - 0.8 * x[:, 1]
        t2 = time.perf_counter()
        for j, d in enumerate(states):
            d.ctrl[0] = act[j]
            mujoco.mj_step(m, d, nstep=5)
        t3 = time.perf_counter()
        if k >= 10:
            stage[0] += t1 - t0
            stage[1] += t2 - t1
            stage[2] += t3 - t2
    return np.array([d.qpos[0] for d in states]), np.array(stage) * 10


rows = []
for n in [1, 8, 32, 128]:
    for device, g in [("cpu", n), ("npu", n)] + ([("npu", 8)] if n > 8 else []):
        for rep in range(3):
            y, ms = evaluate(n, g, device)
            if device == "cpu":
                base = y
            err = np.abs(y - base).max()
            assert err < 1.0e-5
            rows.append(
                dict(
                    n=n,
                    device=device,
                    group=g,
                    rep=rep,
                    gather_ms=ms[0],
                    policy_roundtrip_ms=ms[1],
                    sim_ms=ms[2],
                    total_ms=sum(ms),
                    interactions_s=n * 1000 / sum(ms),
                    final_delta=err,
                )
            )
        print(
            "summary",
            n,
            device,
            g,
            np.round(
                np.median(
                    [
                        [
                            x[a]
                            for a in [
                                "gather_ms",
                                "policy_roundtrip_ms",
                                "sim_ms",
                                "total_ms",
                                "interactions_s",
                            ]
                        ]
                        for x in rows[-3:]
                    ],
                    axis=0,
                ),
                4,
            ),
            flush=True,
        )
with Path("results/e03_parallel.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
