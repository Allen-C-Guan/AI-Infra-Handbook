# 第 35 章实验手册　从重放输入查到完整更新

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch35/` 目录执行。使用新目录保存输出，保留 Python 断言。

先在普通主机复现四个位置的错例，再改变时间段，最后检查实际设备执行和恢复后的梯度。全部数据为本地合成张量。适用环境为 Linux、Python 3.12、GNU timeout。双端实验至少需要两个可用核。

## 一　普通主机

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/events.py work/short.json 351
env -u PYTHONPATH "$p" lab/run.py work/host --seed 354
```

安装需要包源。每次重跑给一个新目录，保留断言。可先在 work/short.json 比较 geometry 下四个输出以及两类随机流。主机全程按 local 和 halo 分两批，新目录可用 --only local 或 --only halo 单独运行。每批限时 840 秒，终止宽限 12 秒。主机用 Gloo、文件与本机回环建立双进程组。local.log 与 halo.log 保留运行记录。单独执行正文里读取记录的代码，使用 `PYTHONPATH="$PWD/lab" "$p"`。

## 二　独立运行 JAX

```bash
python3.12 -m venv work/jenv
j="$PWD/work/jenv/bin/python"
env -u PYTHONPATH "$j" -m pip install -r lab/jax.txt
env -u PYTHONPATH "$j" lab/run.py work/jax --mode jax --seed 354
```

JAX 与 PyTorch 使用两个隔离环境，分别固定 NumPy 和依赖。JAX 路径使用 CPU，输入恒定，种子只用于标记运行批次。核验者使用主机环境，从 JSON 重算相同的三次投影、导数、保留项和 Jaxpr 点积。查看嵌套节点请读 jaxpr 项的第一列路径。

## 三　昇腾双卡

另需匹配的驱动、CANN、HCCL、PyTorch 2.10.0、torch_npu 2.10.0.post7 和性能采集支持。下列 python 指设备环境。先在设备环境启用相应软件，再设置工作目录和缓存。本次两个物理设备为 4、5，型号 Ascend950DT_9582。只在已分配且空闲的两张同型号设备上执行，按本机拓扑替换卡号和主机亲和范围。不同硬件的任务名、算子入口和计数需重核。

```bash
npu-smi info
npu-smi info -t topo
export HCCL_NPU_SOCKET_PORT_RANGE=auto TORCH_DEVICE_BACKEND_AUTOLOAD=0
ASCEND_RT_VISIBLE_DEVICES=4,5 LESSON_CPU_RANGES=112-127,128-143 \
  taskset -c 112-143 python lab/run.py work/card --mode device --seed 354
```

第一张卡单独做局部计算，之后创建新的双卡进程组。运行模式为即时执行，关闭 matmul 的 HF32。请保留 profile 和 pair 目录。核验者从原始 kernel_details.csv 重建两两分隔的十段任务，从 pair/result.json 与两个进程的日志复查。采集和计时分开。没有设备可以用主机验证随书候选及已提取的事件，无法重采现场数据。

## 四　按问题查记录

|文件|怎么读|如何改变判断|
|---|---|---|
|events|比较 stable、stale、shape 和 complete 的 log|重放入口相同不保证执行到函数末端|
|trajectory|第 6 步的五个对照、local 的段末读数、direction|固定末端梯度，再查状态与参数两条返回路径|
|cut、device_trace|前者看重载和 AOT，后者看设备分隔符之间的任务|策略命中与任务消失分别验|
|cost|按形状比较额外峰值、分段峰值和 times.samples|用字节筛候选，再按同步完成时间比较|
|halo|两端各自的 events、reads、cache 与 error|查时间层、位置责任、反向返回顺序和参数更新|
|solver|每种步数四条路径，分别对离散导数和连续目标求差|若改了导数目标，需单独做收敛性验证|

first 和 second 每套主机 6 份、设备 6 份、JAX 1 份，种子为 351 与 352。设备路径用 device_ 前缀。每份 *-programs.txt 记录程序和依赖表的摘要。各时间对的第一项是主机返回时间，第二项是同步完成时间，单位微秒，分开保存首遍、预热次数和交错顺序。小处理器重新生成输入并按梯度算出一次更新。长轨迹与两端环使用准备好的输入。首遍之前已经有数值校验。三者均不含生产系统的磁盘输入和长期收敛。两个进程按每轮各自耗时的较大值汇总。

判定时先给出要复现的程序。只要重建的时间层、应当返回的梯度或最后更新未通过，就不能用更短时间抵消错误。再问段内状态和少做的任务是否改变了真实峰值、完整时间和可用输入范围。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-trajectory-json"></a>`trajectory.json` | [trajectory.py](trajectory.py) |
