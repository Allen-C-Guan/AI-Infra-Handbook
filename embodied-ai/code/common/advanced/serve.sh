# Existing local vLLM and vLLM-Ascend installations. No remote weights or telemetry.
source common/series/rl.sh
export VLLM_CACHE_ROOT="$PWD/.cache/follow/vllm-cache" VLLM_CONFIG_ROOT="$HOME/.config/vllm"
export VLLM_RPC_BASE_PATH="$TMPDIR" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL=WARNING
export VLLM_NCCL_SO_PATH="" VLLM_ALLOW_INSECURE_SERIALIZATION=0
export ASCEND_RT_VISIBLE_DEVICES="${SERIES_DEVICE:-0}"
mkdir -p "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT"
