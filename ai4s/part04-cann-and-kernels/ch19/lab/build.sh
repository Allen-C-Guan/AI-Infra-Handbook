#!/bin/bash
set -euo pipefail
d=$1
mkdir "$d"
here=$(cd "$(dirname "$0")" && pwd)
t="${ASCEND_HOME_PATH:?CANN environment required}"
cd "$d"
bisheng --version >version.txt
bisheng -fPIC -O2 -std=c++17 -x asc --npu-arch=dav-3510 -I"$t/aarch64-linux/asc/include" -c "$here/packet.asc" -o packet.o
g++ -shared -Wl,-z,defs -o packet.so packet.o -L"$t/lib64" -lascendc_runtime -lascendcl -lruntime -lprofapi -lunified_dlog -lmmpa -lc_sec -ldl
sha256sum packet.o packet.so
