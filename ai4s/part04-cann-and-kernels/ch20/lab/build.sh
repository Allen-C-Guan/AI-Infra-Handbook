#!/bin/bash
set -euo pipefail
d=$1
mkdir "$d"
here=$(cd "$(dirname "$0")" && pwd)
t="${ASCEND_HOME_PATH:?CANN environment required}"
cd "$d"
bisheng --version >version.txt
bisheng -fPIC -O2 -std=c++17 -x asc --npu-arch=dav-3510 -I"$t/aarch64-linux/asc/include" -c "$here/parcel.asc" -o parcel.o
g++ -shared -Wl,-z,defs -o parcel.so parcel.o -L"$t/lib64" -lascendc_runtime -lascendcl -lruntime -lprofapi -lunified_dlog -lmmpa -lc_sec -ldl
sha256sum parcel.o parcel.so
g++ -O2 -std=c++17 -I"$t/aarch64-linux/asc/include" -I"$t/include" "$here/query.cpp" -L"$t/lib64" -ltiling_api -lplatform -lgraph -lgraph_base -lunified_dlog -lc_sec -o query
./query >space.txt
cat space.txt
