# Run with 'source common/env.sh' at the beginning of a session.
export BOOK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BOOK_ROOT" || return 1
export HOME="$BOOK_ROOT/.cache/home"
export TMPDIR="$BOOK_ROOT/.cache/tmp" TMP="$BOOK_ROOT/.cache/tmp" TEMP="$BOOK_ROOT/.cache/tmp"
export XDG_CACHE_HOME="$BOOK_ROOT/.cache/xdg" XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_STATE_HOME="$HOME/.local/state"
export PIP_CACHE_DIR="$BOOK_ROOT/.cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$BOOK_ROOT/.cache/mpl" HF_HOME="$BOOK_ROOT/.cache/hf" TORCH_HOME="$BOOK_ROOT/.cache/torch" TORCHINDUCTOR_CACHE_DIR="$BOOK_ROOT/.cache/inductor" TRITON_CACHE_DIR="$BOOK_ROOT/.cache/triton"
export ASCEND_PROCESS_LOG_PATH="$BOOK_ROOT/.cache/logs" ASCEND_WORK_PATH="$BOOK_ROOT/.cache/npu" ASCEND_CACHE_PATH="$BOOK_ROOT/.cache/npu" ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_WORK_PATH"
if [ -f .envs/book/bin/activate ]; then source .envs/book/bin/activate; fi
