#!/bin/bash
set -euo pipefail
d=$(cd "$1" && pwd)
src=$(cd "$(dirname "$0")" && pwd)
t=$ASCEND_HOME_PATH
mkdir "$d/fan"
cd "$d/fan"
cp "$src/CMakeLists.txt" .
cp "$src/relay.cpp" receive.cpp
cmake -S . -B build
cmake --build build --parallel 2
for chip in Ascend910B1 Ascend950PR_9599;do
    target=ascend910B1
    if [[ $chip = Ascend950PR_9599 ]];then target=ascend950pr_9599;fi
    LD_LIBRARY_PATH="$t/tools/tikicpulib/lib/$chip:$t/tools/simulator/$chip/lib:$t/tools/tikicpulib/lib:$LD_LIBRARY_PATH" \
        "build/cpu_$target" >"$chip.log" 2>&1
    grep ^FAN "$chip.log"
done
cd "$d"
for arch in 2201 3510;do
    bisheng -fPIC -O2 -std=c++17 -x asc --npu-arch="dav-$arch" -I"$t/aarch64-linux/asc/include" -I"$t/include" -c "$src/relay.cpp" -o "fan-$arch.o"
    g++ -shared -Wl,-z,defs -o "fan-$arch.so" "fan-$arch.o" -L"$t/lib64" -lascendc_runtime -lascendcl -lruntime -lprofapi -lunified_dlog -lmmpa -lc_sec -ldl
done
"${PYTHON:-python}" "$src/link.py" "$d" --fan
