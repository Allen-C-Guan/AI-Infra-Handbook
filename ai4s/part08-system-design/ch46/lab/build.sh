#!/bin/bash
# Build only the already verified 950 target, in a fresh directory.
set -euo pipefail
t="${ASCEND_HOME_PATH:?CANN toolkit}"
src=$(cd "$(dirname "$0")/recv26" && pwd)
mkdir "$1"
cd "$1"
bisheng -fPIC -O2 -std=c++17 -x asc --npu-arch=dav-3510 -I"$t/aarch64-linux/asc/include" \
    -I"$t/include" -c "$src/receive.cpp" -o dav-3510.o
g++ -shared -Wl,-z,defs -o dav-3510.so dav-3510.o -L"$t/lib64" \
    -lascendc_runtime -lascendcl -lruntime -lprofapi -lunified_dlog -lmmpa -lc_sec -ldl
"${DEVICE_PYTHON:-python}" "$src/link.py" "$PWD"
sha256sum *.so *.o
