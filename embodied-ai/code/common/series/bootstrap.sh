#!/usr/bin/env bash
# Run from the package root with the supplied Ascend software stack already active.
set -eo pipefail
source common/env.sh
export PYTHONPYCACHEPREFIX="$PWD/.cache/pyc"
mkdir -p .cache/series .envs results/series
case "$1" in
  rl|rig)
    # Both overlays inherit the host's torch, torch-npu, torchvision and Ray.
    envdir="$PWD/.envs/$1"
    if [[ ! -x "$envdir/bin/python" ]]; then
       python3 -m venv --system-site-packages "$envdir"
    fi
    p="$envdir/bin/python"
    "$p" - <<'PY'
from importlib.metadata import version
for x in ['torch','torchvision','ray','numpy','scipy','safetensors','einops','pydantic','psutil','Pillow']:
    print(x,version(x))
PY
    if [[ "$1" == rl ]]; then
       "$p" common/series/fetch_sources.py
       "$p" -m pip install -r requirements/rl-requirements.txt
    else
       "$p" common/series/fetch_sources.py --oft
       "$p" -m pip install -r requirements/rig-requirements.txt
       "$p" -m pip install --no-deps 'huggingface-hub==0.34.4' 'timm==0.9.10' 'tokenizers==0.19.1' \
          'peft==0.11.1' 'sentencepiece==0.2.1' 'accelerate==0.34.2'
       "$p" experiments/series/取回仿真场景.py
       "$p" experiments/series/取回OFT权重.py --small
       source common/series/rig.sh
       python common/series/rig_paths.py
    fi
    ;;
  *) echo 'Choose rl or rig. See experiments/series/README.md.' >&2; exit 2 ;;
esac
