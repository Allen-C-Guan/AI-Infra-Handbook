"""E08, E09 and E10 on full SmolVLA. Data ready on device. Inference only."""

import csv, time, json, sys, statistics
from pathlib import Path
import inspect, textwrap, types
from smol import build, inputs
import torch, torch_npu
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from safetensors.torch import load_file

sync = torch.npu.synchronize


def timed(fn):
    sync()
    t = time.perf_counter()
    val = fn()
    sync()
    return val, (time.perf_counter() - t) * 1000


def dump(f, s):
    if "--validate" in sys.argv and f not in ("e09_validate", "e10_amp"):
        return
    if "--graph-only" in sys.argv and not f.startswith("e09"):
        return
    Path("results/" + f + ".json").write_text(json.dumps(s, indent=2))


def summarize(times):
    return [round(statistics.median(t), 3) for t in times]


def out_stats(y, b):
    diff = (y - b).abs().cpu()
    return dict(
        average=diff.mean().item(),
        max=diff.max().item(),
        first10=diff[:, :10].mean().item(),
    )


@torch.inference_mode()
def main():
    torch.manual_seed(2100)
    dev = sys.argv[1] if len(sys.argv) > 1 else "npu:7"
    net = build(dev)
    x = inputs(net, dev)
    m = net.model
    z = torch.randn((1, 50, 32)).to(dev)

    def call():
        return net.predict_action_chunk(x, noise=z)

    yref, cold = timed(call)
    assert torch.isfinite(yref).all()
    for _ in range(3):
        call()
    print(
        "cold", cold, "parameters", sum(p.numel() for p in net.parameters()), flush=True
    )
    data = {
        "device": dev,
        "dtype": str(next(net.parameters()).dtype),
        "first": cold,
        "samples": {},
        "steps": {},
        "queue": [],
    }
    for k in [1, 2, 5, 10]:
        net.config.num_steps = k
        y = call()
        times = [timed(call)[1] for _ in range(10)]
        data["steps"][str(k)] = times
        data["samples"][str(k)] = out_stats(y, yref)
        print("steps", k, summarize([times]), flush=True)
    net.reset()
    for j in range(30):
        pred, dt = timed(lambda: net.select_action(x, noise=z))
        data["queue"].append(dt)
        assert torch.allclose(pred, yref[:, j % 10], rtol=1e-4, atol=1e-4)
    dump("e08_policy", data)

    def prefix():
        imgs, masks = net.prepare_images(x)
        from lerobot.utils.constants import (
            OBS_LANGUAGE_TOKENS as ids,
            OBS_LANGUAGE_ATTENTION_MASK as am,
        )

        embed, pad, att = m.embed_prefix(
            imgs, masks, x[ids], x[am], state=net.prepare_state(x)
        )
        mask = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        return (embed, pad, mask, pos)

    def trunk():
        embed, pad, mask, pos = tokens
        return m.vlm_with_expert.forward(
            attention_mask=mask,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[embed, None],
            use_cache=True,
            fill_kv_cache=True,
        )[1]

    ts = [torch.tensor(1 - i * 0.1, device=dev).expand(1) for i in range(10)]

    def sample():
        v = z
        for t in ts:
            v = v - 0.1 * m.denoise_step(pad, kv, v, t)
        return v[:, :, :7]

    profile = []
    for i in range(9):
        tokens, t1 = timed(prefix)
        pad = tokens[1]
        kv, t2 = timed(trunk)
        y, t3 = timed(sample)
        profile.append([t1, t2, t3])
    data["isolated"] = profile[1:]
    data["prefix_shape"] = list(tokens[0].shape)
    data["ref_error"] = out_stats(y, yref)

    def tensors(d):
        if torch.is_tensor(d):
            yield d
        elif isinstance(d, dict):
            for v in d.values():
                yield from tensors(v)
        elif isinstance(d, (tuple, list)):
            for v in d:
                yield from tensors(v)

    data["kv_shapes"] = [list(a.shape) for a in tensors(kv)]
    data["kv_bytes"] = sum(a.numel() * a.element_size() for a in tensors(kv))
    print(
        "profile",
        data["prefix_shape"],
        summarize(zip(*profile[1:])),
        data["ref_error"],
        data["kv_bytes"],
        flush=True,
    )
    assert data["ref_error"]["max"] < 1e-4
    dump("e08_policy", data)
    demos = []
    astate = load_file(
        "data/smol/policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    )

    def restore(x):
        return x.cpu().float() * (astate["action.std"] + 1e-8) + astate["action.mean"]

    for j in [0, 40, 54, 55, 62, 73, 90, 100, 121, 122, 126, 134]:
        x = inputs(net, dev, j)
        ref = restore(call())
        for k in (1, 2, 5, 10):
            net.config.num_steps = k
            out = restore(call())
            diff = (out - ref).abs()
            demos.append(
                dict(
                    frame=j,
                    steps=k,
                    xyz=diff[:, :10, :3].mean().item(),
                    rotation=diff[:, :10, 3:6].mean().item(),
                    flips=int(((out[:, :10, 6] > 0) != (ref[:, :10, 6] > 0)).sum()),
                    maximum=diff[:, :10, :6].max().item(),
                    example=out[0, 0].tolist(),
                )
            )
    dump("e10_actions", demos)
    x = inputs(net, dev, 55)
    tokens = prefix()
    pad = tokens[1]
    kv = trunk()
    # 0.5.1 constructs a host list of ones in embed_suffix. Materialize it once on the target device.
    import lerobot.policies.smolvla.modeling_smolvla as impl

    original = m.embed_suffix
    code = textwrap.dedent(inspect.getsource(original))
    line = "att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)"
    assert code.count(line) == 1 and "att_masks += [1] * self.config.chunk_size" in code
    mask = original(z, ts[0])[2][0].contiguous()
    patched = code.replace(line, "att_masks = prebuilt_mask")
    ns = dict(vars(impl), prebuilt_mask=mask)
    exec(patched, ns)
    m.embed_suffix = types.MethodType(ns["embed_suffix"], m)
    for a, b in zip(original(z, ts[0]), m.embed_suffix(z, ts[0])):
        assert torch.equal(a, b)
    assert torch.allclose(sample(), yref, rtol=1e-4, atol=1e-4)
    static_z = z.clone()
    static_t = ts[0].clone()

    def once():
        return m.denoise_step(pad, kv, static_z, static_t)

    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        for _ in range(4):
            once()
    sync()
    graph = torch.npu.NPUGraph()
    t0 = time.perf_counter()
    with torch.npu.graph(graph, stream=side):
        v_static = once()
    sync()
    capture = (time.perf_counter() - t0) * 1000

    def replay():
        v = z
        for t in ts:
            static_z.copy_(v)
            static_t.copy_(t)
            graph.replay()
            v = v - 0.1 * v_static
        return v[:, :, :7]

    y = replay()
    assert (y - yref).abs().max().item() < 1e-4
    eager = []
    fast = []
    for i in range(12):
        seq = [(sample, eager), (replay, fast)]
        if i % 2:
            seq.reverse()
        for f, items in seq:
            y, dt = timed(f)
            items.append(dt)
            assert torch.allclose(y, yref, rtol=1e-4, atol=1e-4)
    print("graph", capture, summarize([eager, fast]), flush=True)
    dump(
        "e09_graph",
        dict(eager=eager, replay=fast, capture=capture, error=out_stats(y, yref)),
    )
    if "--validate" not in sys.argv:
        return

    # Replay a captured denoising step with a refreshed prefix. Keep every captured address stable.
    def refresh():
        nonlocal tokens
        tokens = prefix()
        pad.copy_(tokens[1])
        new = trunk()
        for dst, src in zip(tensors(kv), tensors(new), strict=True):
            dst.copy_(src)
        return replay()

    checks = []
    for j in (0, 40, 54, 55, 62, 73, 90, 100, 121, 122, 126, 134):
        x = inputs(net, dev, j)
        z.copy_(torch.randn(1, 50, 32).to(dev))
        ref, ta = timed(call)
        stale, _ = timed(replay)
        new, tb = timed(refresh)
        checks.append(
            dict(
                frame=j,
                eager=ta,
                updated=tb,
                stale_mae=out_stats(stale, ref)["average"],
                ref_max=out_stats(new, ref)["max"],
            )
        )
        assert torch.allclose(new, ref, rtol=1e-4, atol=1e-4)
    print(
        "refresh",
        summarize(
            [
                [row[t] for row in checks]
                for t in ("eager", "updated", "stale_mae", "ref_max")
            ]
        ),
        flush=True,
    )
    dump("e09_validate", checks)
    ap = []
    for j in [0, 40, 54, 55, 62, 73, 90, 100, 121, 122, 126, 134]:
        x = inputs(net, dev, j)
        ref = restore(call())
        with torch.autocast("npu", dtype=torch.bfloat16):
            yy, tm = timed(call)
        out = restore(yy)
        d = (out - ref).abs()
        ap.append(
            dict(
                frame=j,
                xyz=d[:, :10, :3].mean().item(),
                rotation=d[:, :10, 3:6].mean().item(),
                max=d[:, :10, :6].max().item(),
                flips=int(((out[:, :10, 6] > 0) != (ref[:, :10, 6] > 0)).sum()),
                time=tm,
            )
        )
    dump("e10_amp", ap)


if __name__ == "__main__":
    main()
