"""Fetch the pinned LeRobot checkpoint, not a second copy of the backbone weights."""

import json, hashlib, urllib.request
from pathlib import Path


def fetch(repo, sha, files, target):
    paths = {}
    Path("data", target).mkdir(exist_ok=True, parents=True)
    for name in files:
        f = Path("data", target, name)
        if not f.exists():
            import shutil

            tmp = f.with_suffix(".tmp")
            with (
                urllib.request.urlopen(
                    f"https://huggingface.co/{repo}/resolve/{sha}/{name}", timeout=120
                ) as r,
                tmp.open("wb") as t,
            ):
                shutil.copyfileobj(r, t)
            tmp.rename(f)
        with f.open("rb") as inp:
            paths[name] = hashlib.file_digest(inp, "sha256").hexdigest()
    return dict(repo=repo, sha=sha, files=paths)


if __name__ == "__main__":
    repo = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    sha = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
    meta = json.load(
        urllib.request.urlopen(
            f"https://huggingface.co/api/models/{repo}/revision/{sha}"
        )
    )
    names = [
        i["rfilename"]
        for i in meta["siblings"]
        if "/" not in i["rfilename"]
        and i["rfilename"].endswith((".txt", ".json", ".jinja"))
    ]
    a = fetch(repo, sha, names, "smolbase")
    b = fetch(
        "lerobot/smolvla_libero",
        "1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
        [
            "model.safetensors",
            "config.json",
            "policy_preprocessor.json",
            "policy_preprocessor_step_5_normalizer_processor.safetensors",
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        ],
        "smol",
    )
    assert (
        b["files"]["model.safetensors"]
        == "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
    )
    Path("results/smol_sources.json").write_text(json.dumps([a, b], indent=2))
