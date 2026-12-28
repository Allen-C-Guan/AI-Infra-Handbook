# Local environment for LIBERO and OpenVLA-OFT inference only.
source common/series/rl.sh
source .envs/rig/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.cache/series/libero-config"
export LIBERO_ASSET_PATH="$PWD/data/rlinf/libero-assets"
export LD_LIBRARY_PATH="$PWD/.envs/simlibs/usr/lib/aarch64-linux-gnu:$PWD/.envs/simlibs/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
export OFT_SRC="$PWD/.cache/series/openvla-oft-e4287e94541f459edc4feabc4e181f537cd569a8"
export OFT_TRANSFORMERS="$PWD/.cache/series/transformers-openvla-oft-bc339d9ad707454c0c115970db43c260067c61ab/src"
export PYTHONPATH="$PWD/.cache/series/oft-modules:$OFT_TRANSFORMERS:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
