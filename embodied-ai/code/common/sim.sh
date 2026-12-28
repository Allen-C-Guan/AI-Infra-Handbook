source common/env.sh
export LD_LIBRARY_PATH="$PWD/.envs/simlibs/usr/lib/aarch64-linux-gnu:$PWD/.envs/simlibs/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=osmesa LP_NUM_THREADS=1
