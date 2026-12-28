# 第 46 章　独立实验课

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch46/` 目录执行。使用新目录保存输出，保留 Python 断言。

从本章根目录执行。下列命令假设 Linux、CPython 3.12、可用的 CPU 版 PyTorch 2.10.0 和 NumPy 1.26.4。目录 work 必须新建。用新名称重复实验，保留所有往次结果。关闭 Python 优化，保留断言。主机实测为 Linux AArch64、单线程计算，不同处理器的编译文本、运行时间与排序可以变化。

```bash
set -eu
mkdir work
export TMPDIR="$PWD/work" XDG_CACHE_HOME="$PWD/work/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
"$p" -m pip install -r lab/requirements.txt
"$p" lab/run.py work/new --seed 464
```

可直接将 p 指向已安装这些版本的解释器。文中引用的主机、单卡记录文件名前缀分别为 h-、d-。新生成目录中直接用不带前缀的名字。按第 46.17 节顺序查配置、训练、路由与真值。若只看常规实验，至此即可停下。

## 做完两进程与编译实验

还需本地回环和支持 Gloo 的构建、可用的系统 C++ 编译器与 OpenMP。使用同一组权重重做下列各项。若已做第 46.17 节中的 powers.py，跳过相同一行。编译和两进程均另起进程。功能试验中的首次开销与后续热态保存在不同文件。

```bash
export GLOO_SOCKET_IFNAME=lo TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/work/ic"
"$p" lab/probes/powers.py work/new/learned.json work/new/power.json
"$p" lab/halo.py work/new/learned.json work/pair
cp work/pair/halo.json work/new/
"$p" lab/probes/halo_cost.py work/new/learned.json work/warm
cp work/warm/both.json work/new/warm.json
"$p" lab/compile_test.py work/new/learned.json work/new/compile.json
```

检查 config 中的输入身份、halo 两端的编号与反馈、warm 两端按同轮取慢者、compile 的 16 格和真正的生成文本。另做的 power 是已知固定线性算子的强对照。跨版本时，若生成代码或保存钩子的可见字节改变，保留原文件并查明原因。不能以机械删除断言作为复现。

## 选做单卡

另用与 CANN 9.2.1、torch_npu 2.10.0.post7、PyTorch 2.10.0 相容的已激活开发环境。需要 950DT、dav-3510 构建工具、g++、PyTorch 开发头文件及 CANN 库。DEVICE_PYTHON 指向该环境的绝对解释器路径，ASCEND_RT_VISIBLE_DEVICES 指向获分配的单个空闲物理编号。GNN_ROOT 是编译好的 ops-gnn 源树根目录，版本 38967cbf85a8699e35ad98d11ab9613bd95297f7，可按第 26 章 lab/vendor.sh 在新目录构建。先确认 `$GNN_ROOT/python/ops_gnn/950/_pybind.so` 存在。先前的 p 仍指向 CPU 解释器。

```bash
: "${ASCEND_RT_VISIBLE_DEVICES:?}" "${DEVICE_PYTHON:?}" "${GNN_ROOT:?}"
export ASCEND_RT_VISIBLE_DEVICES DEVICE_PYTHON CANN_TARGET=950
bash lab/build.sh work/binary
"$DEVICE_PYTHON" lab/run.py work/card --seed 464 --trained work/new/learned.json \
  --binary work/binary --gnn "$GNN_ROOT"

"$DEVICE_PYTHON" lab/probes/activity.py work/window work/binary "$GNN_ROOT"
```

最后一行在可采集环境单独执行，手工对照 work/window/profile.json 与 [任务名窗口](#data-d-profile-json)。每条路径查三次，注意采集本身改变时钟。proof 对新卡目录做数值和功能核查，另检查随书的原始任务名。若缺板、库或采集权限，标明本地未执行相应步骤。

三批按 seed 461、462、463 从训练重新开始。新运行的 464 只用于独立检查，不能倒过来修改 [预设协议](protocol.json)。编译生成物供阅读，切勿直接运行来自他人的生成代码。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-compile-json"></a>`compile.json` | [run.py](run.py) |
| <a id="data-d-config-json"></a>`d-config.json` | [run.py](run.py) |
| <a id="data-d-plate-json"></a>`d-plate.json` | [plate.py](plate.py) |
| <a id="data-d-precision-json"></a>`d-precision.json` | [run.py](run.py) |
| <a id="data-d-profile-json"></a>`d-profile.json` | [run.py](run.py) |
| <a id="data-d-receiver-json"></a>`d-receiver.json` | [run.py](run.py) |
| <a id="data-d-router-json"></a>`d-router.json` | [router.py](router.py) |
| <a id="data-h-checks-json"></a>`h-checks.json` | [checks.py](checks.py) |
| <a id="data-h-config-json"></a>`h-config.json` | [run.py](run.py) |
| <a id="data-h-learned-json"></a>`h-learned.json` | [run.py](run.py) |
| <a id="data-h-paths-json"></a>`h-paths.json` | [run.py](run.py) |
| <a id="data-h-precision-json"></a>`h-precision.json` | [run.py](run.py) |
| <a id="data-h-router-json"></a>`h-router.json` | [router.py](router.py) |
| <a id="data-halo-json"></a>`halo.json` | [halo.py](halo.py) |
| <a id="data-linked-json"></a>`linked.json` | [run.py](run.py) |
| <a id="data-power-json"></a>`power.json` | [run.py](run.py) |
