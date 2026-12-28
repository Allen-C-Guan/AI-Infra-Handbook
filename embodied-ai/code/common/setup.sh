#!/bin/bash
# Does not install or replace the machine's drivers, CANN, torch or torch_npu.
set -euo pipefail
source common/env.sh
if [[ ! -e .envs/book/bin/activate ]]; then
    python3 -m venv --system-site-packages .envs/book
    source common/env.sh
fi
python -m pip install -r requirements/requirements.txt
mkdir -p data results
