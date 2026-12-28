# Optional local build of the reference policy tests.
source common/env.sh
export CARGO_HOME="$PWD/.cache/follow/cargo" RUSTUP_HOME="$PWD/.cache/follow/rustup" CARGO_TARGET_DIR="$PWD/.cache/follow/target"
export CARGO_NET_RETRY=3 CARGO_HTTP_TIMEOUT=120 CARGO_BUILD_JOBS=6 CARGO_HTTP_MULTIPLEXING=false
if [[ -n "$SERIES_RUST_BIN" ]]; then export PATH="$SERIES_RUST_BIN:$PATH"; fi
export APX_REV=5f8f684f55b62afb460944ca4ff07548071a7415
export APX_ROOT="$PWD/.cache/follow/ApxInf-$APX_REV"
mkdir -p "$CARGO_HOME" "$CARGO_TARGET_DIR" "$RUSTUP_HOME"
