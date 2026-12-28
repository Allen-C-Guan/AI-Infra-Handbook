# Source from project root. Dedicated CPU Warp, MJWarp and Newton tools.
source common/env.sh
source .envs/world/bin/activate
unset PYTHONPATH
export WARP_CACHE_PATH="$BOOK_ROOT/.cache/follow/warp-run" WP_CACHE_DIR="$BOOK_ROOT/.cache/follow/warp-run"
export CUDA_CACHE_PATH="$BOOK_ROOT/.cache/follow/cuda" CUDA_VISIBLE_DEVICES=""
export NUMBA_CACHE_DIR="$BOOK_ROOT/.cache/numba" PYTHONPYCACHEPREFIX="$BOOK_ROOT/.cache/pyc"
mkdir -p "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH"
