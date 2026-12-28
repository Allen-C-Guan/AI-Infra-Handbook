#!/bin/bash
set -euo pipefail
source common/env.sh
npu-smi info | head -n 29 > results/npu_before.txt || true
python -u experiments/benchmark.py train --device "${1:-npu:0}" > .cache/logs/train 2>&1
npu-smi info | head -n 29 > results/npu_after.txt || true
