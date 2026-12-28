#!/bin/bash
# Run in a compatible CANN / torch_npu environment. All outputs live under the new path.
set -euo pipefail
test "$#" = 1 || { echo 'usage: bash lab/rebuild.sh NEW_DIRECTORY'; exit 2; }
test -n "${ASCEND_HOME_PATH:-}"
mkdir -- "$1"
cd -- "$1"
mkdir home tmp cache wheels deps
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" HOME="$PWD/home"
export PIP_CACHE_DIR="$PWD/cache/pip" XDG_CACHE_HOME="$PWD/cache" PIP_DISABLE_PIP_VERSION_CHECK=1
export MAX_JOBS=6 CFLAGS="-g0 -O2" CXXFLAGS="-g0 -O2" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export CANN_TARGET=950 NPU_ARCH=dav-3510
ref=38967cbf85a8699e35ad98d11ab9613bd95297f7
git init -q gnn
git -C gnn remote add origin https://gitcode.com/cann/ops-gnn.git
git -C gnn fetch --depth 1 origin "$ref"
git -C gnn checkout --detach FETCH_HEAD
test "$(git -C gnn rev-parse HEAD)" = "$ref"
cmake -S gnn -B build -DOPSGNN_BUILD_WHEEL=OFF -DOPSGNN_BUILD_EXPERIMENTAL=OFF \
    -DCANN_TARGET=950 -DNPU_ARCH=dav-3510 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/dist"
cmake --build build --parallel 6
python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$PWD/wheels" torch-scatter==2.1.2 torch-sparse==0.6.18
python -m pip install --target "$PWD/deps" --no-index --no-compile --no-deps wheels/*.whl
sha256sum gnn/python/ops_gnn/950/*.so wheels/*.whl >build.sha256
