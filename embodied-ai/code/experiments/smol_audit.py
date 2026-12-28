"""Inspect loaded tensors, not just metadata."""

import json, sys
from collections import Counter
from pathlib import Path
from smol import torch, build, inputs
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks


@torch.inference_mode()
def audit(dev):
    torch.manual_seed(2100)
    net = build(dev)
    m = net.model
    params = Counter()
    for name, p in net.named_parameters():
        params[str(p.dtype)] += p.numel()
    x = inputs(net, dev)
    imgs, masks = net.prepare_images(x)
    e, pad, att = m.embed_prefix(
        imgs,
        masks,
        x[OBS_LANGUAGE_TOKENS],
        x[OBS_LANGUAGE_ATTENTION_MASK],
        state=net.prepare_state(x),
    )
    _, kv = m.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(pad, att),
        position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[e, None],
        use_cache=True,
        fill_kv_cache=True,
    )

    def tensors(d):
        if torch.is_tensor(d):
            yield d
        elif isinstance(d, dict):
            for v in d.values():
                yield from tensors(v)
        elif isinstance(d, (list, tuple)):
            for v in d:
                yield from tensors(v)

    kvs = Counter(str(v.dtype) for v in tensors(kv))
    report = dict(
        params=dict(params),
        kv_types=dict(kvs),
        embedding=str(e.dtype),
        image_shapes=[list(im.shape) for im in imgs],
        prefix=list(e.shape),
        prefix_nonpad=int(pad.sum()),
        features=list(m.vlm_with_expert.embed_image(imgs[0]).shape),
    )
    print("types", report)
    Path("results/e08_types.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "npu:7")
