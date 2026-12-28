# 第 33 章实验手册　从四个点到两端训练

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch33/` 目录执行。使用新目录保存输出，保留 Python 断言。

先在一张纸上写出每个点的权重，再打开各端日志。实验使用合成数据。普通脚本针对 Linux、GNU timeout、Python 3.12 和 PyTorch 2.10 编写。至少保留两个可用核。首次安装需要包源。

## 一　普通主机

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/quick --only objective plans samplers single
```

四个项目不需要设备或通信组。先看 objective 中五种定义的导数，再看 samplers 的 selection 与 collate。它们一个记录选谁进批时的访问，一个记录实际交给图批处理的编号。PyG 2.7.0 的选择顺序与反例原件已随书保留。使用其他版本应独立检查。plans 为同一个更新构建三种分组，single 独立在单机上核第一步。

```bash
env -u PYTHONPATH "$p" lab/run.py work/hostrun --seed 333
```

--only 可选 objective、plans、samplers、single、shapes、cpu、uneven。省略则全跑，保留断言。每次用新目录。cpu 在同一组中依次运行四个项目，汇总为四份独立记录。uneven 另起两个 Gloo 进程，测试 Join 和提前终止保护。主机组在本地回环和独立文件上建立。启动器为每个任务留 700 秒，终止宽限 8 秒。首次编译较慢，超时后请核日志并保留原件。单独执行正文 Python 片段时使用 `PYTHONPATH="$PWD/lab" "$p"`。

|记录|要查的第一份数据|
|---|---|
|gradient|tests 的 wrong、lucky、site，再到 mean_last 看钩子前后的两份数|
|messages|两种宽度的各端消息字节与已备端点表，单表限制是否通过|
|pairwise|meta 的真实位置、有效监督与整数权重，summary 中每批实际形状和十步训练轨迹|
|watch|默认归并路径上的三类窗口和整个后端记录，不将额外广播混入梯度求和|
|uneven|两端的 after 和 next。主动终止试验的额外求和放在受保护的前向后面|

## 二　真实编译与重编译原因

普通 shapes 任务使用自定义后端记录 FX 图，核每次输出和梯度。可选 CPU Inductor 测试需要与本地 PyTorch 相匹配的编译器和开发环境。首次运行可能还需要工具链依赖。打开 --inductor 后，可单独选择 inductor 或与普通主机项目一起运行。

```bash
env -u PYTHONPATH "$p" lab/run.py work/compiler --seed 333 --inductor --only inductor

TORCH_LOGS=recompiles PYTHONPATH="$PWD/lab" "$p" -c '
from shapes import *
p = task(332)
data, _, _ = samples(p,332)
r = once(p,data,"cost",True,"fx")
print([q["index"] for q in r["graphs"]])
' 2>work/logs/guards.txt
```

看 [guard.json](#data-guard-json) 中单样本触发的条件。实验将两个进程的形状序列交给同一个本地程序，动态与静态的计数只统计前端进入后端的次数。未对完整 DDP 作业整体编译。

## 三　双卡复验

作者使用单机两张 Ascend 950DT，PyTorch 2.10.0、torch_npu 2.10.0.post7，物理 4 与 5，主机核分别为 112–127 与 128–143，矩阵乘 HF32 关闭。只在已授权的两张空闲卡上运行。先核 npu-smi info 与拓扑，确保设备环境和通信、性能采集权限可用。ASSIGNED_NPUS 设为两个物理号，按序用逗号隔开。NPU_PYTHON 指带有设备扩展的 Python。可用 LESSON_CPU_RANGES 按本机实际亲和性提供两段允许的 CPU 范围。程序会取当前可见 CPU 的交集。普通主机环境无须安装设备扩展。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPUS:?two assigned cards}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_WORK_PATH="$PWD/work" ASCEND_PROCESS_LOG_PATH="$PWD/work/logs"
ulimit -c 0
"${NPU_PYTHON:?device Python}" lab/run.py work/board --seed 333 --npu
```

设备作业也在两个进程中依次完成四项。保留 device-work 各自的工作目录和原始 trace。生成后的四份汇总以 device_ 开头。若初始化或某一端失败，保留第一处错误，结束旧组并使用新的空目录完整重做。不要把不完整的采样拼进成功的结果。

训练时间从已经生成计划的输入开始。quality 使用已打包数据，repack 每步重新准备并归并分母。前者没有反复计入静态分母准备的费用。首次计时与预热、随机次序、主机返回和完成时刻分别保留。每一项结果都先查梯度与更新一致性，再比较时长。本课没有测跨节点与真实科学任务的完整收敛。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-device-gradient-json"></a>`device_gradient.json` | [gradient.py](gradient.py) |
| <a id="data-device-messages-json"></a>`device_messages.json` | [messages.py](messages.py) |
| <a id="data-device-pairwise-json"></a>`device_pairwise.json` | [pairwise.py](pairwise.py) |
| <a id="data-device-watch-json"></a>`device_watch.json` | [watch.py](watch.py) |
| <a id="data-gradient-json"></a>`gradient.json` | [gradient.py](gradient.py) |
| <a id="data-guard-json"></a>`guard.json` | [run.py](run.py) |
| <a id="data-pairwise-json"></a>`pairwise.json` | [pairwise.py](pairwise.py) |
| <a id="data-plans-json"></a>`plans.json` | [plans.py](plans.py) |
| <a id="data-samplers-json"></a>`samplers.json` | [samplers.py](samplers.py) |
| <a id="data-shapes-json"></a>`shapes.json` | [shapes.py](shapes.py) |
| <a id="data-single-json"></a>`single.json` | [run.py](run.py) |
| <a id="data-uneven-json"></a>`uneven.json` | [uneven.py](uneven.py) |
| <a id="data-watch-json"></a>`watch.json` | [watch.py](watch.py) |
