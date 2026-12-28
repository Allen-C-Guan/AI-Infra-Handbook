#!/bin/bash
set -euo pipefail
t="${ASCEND_HOME_PATH:?load CANN before use}"
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
bisheng --version >bisheng.txt
g++ --version >gxx.txt
cmake -S "$src" -B cpu -DCMAKE_EXPORT_COMPILE_COMMANDS=1
cmake --build cpu --parallel 2
for arch in dav-2201 dav-3510;do
    bisheng -fPIC -O2 -std=c++17 -x asc --npu-arch="$arch" -I"$t/aarch64-linux/asc/include" -I"$t/include" -c "$src/receive.cpp" -o "$arch.o"
    g++ -shared -Wl,-z,defs -o "$arch.so" "$arch.o" -L"$t/lib64" -lascendc_runtime -lascendcl -lruntime -lprofapi -lunified_dlog -lmmpa -lc_sec -ldl
done
sha256sum cpu/cpu_ascend* *.so *.o > sha256.txt
cat sha256.txt
