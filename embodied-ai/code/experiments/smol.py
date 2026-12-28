"""E08: measured SmolVLA on the fixed pair. Use common/model.sh after get_smol.py."""

import json, csv, sys, time, inspect
from pathlib import Path
import torch, torch_npu
from PIL import Image
import numpy as np
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    SmolVLAConfig,
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
)
from lerobot.configs.types import PolicyFeature, FeatureType
from safetensors.torch import load_file, load_model


def build(device):
    torch.npu.set_device(device)
    c = json.load(open("data/smol/config.json"))
    c = {k: v for k, v in c.items() if k in inspect.signature(SmolVLAConfig).parameters}
    for key in ("input_features", "output_features"):
        c[key] = {
            k: PolicyFeature(FeatureType(v["type"]), tuple(v["shape"]))
            for k, v in c[key].items()
        }
    c.update(
        vlm_model_name=str(Path("data/smolbase").resolve()),
        load_vlm_weights=False,
        device="cpu",
    )
    net = SmolVLAPolicy(SmolVLAConfig(**c)).eval()
    missing, unexpected = load_model(net, "data/smol/model.safetensors", strict=False)
    print("keys", missing, unexpected, flush=True)
    assert not unexpected and not missing
    return net.to(device)


def inputs(net, device, i=55):
    x = {}
    for c in (0, 1):
        im = np.asarray(Image.open(f"fixtures/control/{c}-{i}.png")).copy()
        x[f"observation.images.camera{c + 1}"] = (
            torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        )
    s = list(csv.DictReader(open("results/episode.csv")))[i]
    state = torch.tensor([[float(s[k]) for k in "x y z rx ry rz q1 q2".split()]])
    stats = load_file(
        "data/smol/policy_preprocessor_step_5_normalizer_processor.safetensors"
    )
    x["observation.state"] = (state - stats["observation.state.mean"]) / (
        stats["observation.state.std"] + 1e-8
    )
    tok = net.model.vlm_with_expert.processor.tokenizer(
        "pick up the black bowl from table center and place it on the plate\n",
        padding="max_length",
        max_length=48,
        return_tensors="pt",
    )
    x[OBS_LANGUAGE_TOKENS] = tok.input_ids
    x[OBS_LANGUAGE_ATTENTION_MASK] = tok.attention_mask.bool()
    return {k: v.to(device) for k, v in x.items()}


@torch.inference_mode()
def main():
    torch.manual_seed(2100)
    dev = sys.argv[1] if len(sys.argv) > 1 else "npu:0"
    net = build(dev)
    x = inputs(net, dev)
    noise = torch.randn(
        (1, net.config.chunk_size, net.config.max_action_dim), device="cpu"
    ).to(dev)
    out = net.predict_action_chunk(x, noise=noise.clone())
    print(
        "smol",
        out.shape,
        out[0, 0].cpu(),
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )


if __name__ == "__main__":
    main()
