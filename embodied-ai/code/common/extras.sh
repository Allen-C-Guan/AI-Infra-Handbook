#!/bin/bash
set -eu
source common/env.sh
case "${1:-}" in
  sim)
    python -m pip install 'mujoco==3.5.0'
    if [[ "$(uname -m)" == aarch64 && -f /etc/apt/sources.list ]]; then
        python common/sim_deps.py
    fi ;;
  model)
    # Use the machine's torch, torch_npu and matching torchvision; never rewrite the host environment.
    if [ ! -x .envs/model/bin/python ]; then python3 -m venv --system-site-packages .envs/model; fi
    source .envs/model/bin/activate
    python -m pip install --no-deps 'lerobot==0.5.1'
    python -m pip install -r requirements/model-requirements.txt
    python -c 'from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy'
    ;;
  *) echo 'bash common/extras.sh sim | bash common/extras.sh model'; exit 2;;
esac
