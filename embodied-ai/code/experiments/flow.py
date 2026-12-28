"""E05. A deliberately ambiguous route conditioned on one scalar. No images or robot evaluation."""

import torch, time, json
from torch import nn
from pathlib import Path

torch.manual_seed(1305)
torch.set_num_threads(1)


def mlp(d):
    return nn.Sequential(
        nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
    )


# A row of action offsets, in cm. Paths are symmetric for each condition.
route = torch.tensor([2.0, 4.0, 4.0, 2.0])
condition = torch.linspace(0.8, 1.2, 64).repeat_interleave(2)[:, None]
goal = condition * route * torch.tensor([-1.0, 1.0]).repeat(64)[:, None]


def train(flow):
    f = mlp(6 if flow else 1)
    opt = torch.optim.AdamW(f.parameters(), lr=0.003)
    times = []
    for k in range(1600):
        t0 = time.perf_counter()
        if flow:
            x = torch.randn_like(goal)
            t = torch.rand(len(x), 1)
            u = torch.cat([condition, (1 - t) * x + t * goal, t], dim=-1)
            label = goal - x
        else:
            u, label = condition, goal
        loss = (f(u) - label).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k >= 100:
            times.append((time.perf_counter() - t0) * 1e3)
    return f, sorted(times)[len(times) // 2]


reg, treg = train(False)
net, tf = train(True)
with torch.inference_mode():
    center = reg(torch.ones(1, 1))
    noise = torch.randn(1024, 4)
    stats = {
        "device": "cpu",
        "seed": 1305,
        "reg": center[0].tolist(),
        "reg_ms": treg,
        "flow_ms": tf,
        "by_k": {},
    }
    for k in (1, 2, 4, 8, 16, 32):
        out = noise.clone()
        for i in range(k):
            out = (
                out
                + net(
                    torch.cat(
                        [torch.ones(1024, 1), out, torch.full((1024, 1), i / k)], dim=1
                    )
                )
                / k
            )
        dist = torch.minimum(
            (out - route).square().mean(-1), (out + route).square().mean(-1)
        ).sqrt()
        stats["by_k"][k] = dict(
            left=int((out[:, 1] < 0).sum()),
            mid=int((out[:, 1].abs() < 2).sum()),
            coherent=int(((out[:, 0:1] * out > 0).all(-1)).sum()),
            mean_nearest_rmse=dist.mean().item(),
            first=out[0].tolist(),
        )
    print(stats)
    Path("results/e05.json").write_text(json.dumps(stats, indent=2))
