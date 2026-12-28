#!/usr/bin/env bash
set -eu
source common/env.sh
mkdir -p .cache/follow/action
cd .cache/follow/action
export TMPDIR="$PWD"
cp ../../../experiments/advanced/action.asc .
bisheng -O2 -fPIC -shared action.asc -o libaction.so --npu-arch=dav-3510
nm -D libaction.so | grep ' T action_forward'
