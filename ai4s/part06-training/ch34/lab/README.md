# 第 34 章实验手册　把最后一次读和下一笔申请放在同一张图上

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch34/` 目录执行。使用新目录保存输出，保留 Python 断言。

先判断哪个阶段可能最紧，再选择实验。所有输入都在本地生成。程序使用 Linux、GNU timeout、Python 3.12 和 PyTorch 2.10。完整主机实验需要至少四个可用逻辑核，数据很小。初次安装需要包源。

## 一　只用主机读完整章

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/small --only local
```

先查 work/small/ledger.json 的 data.adam.tiny.history，再查 activations.json 的 data.cases.2048.result。CPU 不填设备分配器计数。要分开运行正文最后两段，请设置 `PYTHONPATH="$PWD/lab"`。

```bash
env -u PYTHONPATH "$p" lab/run.py work/host --seed 344
```

每次指向不存在的新输出目录。保留断言。--only 可选 local、pair、grid、write、read、one。read 和 one 会在同一新目录先写源检查点。单个任务限时 750 秒，终止宽限 12 秒。检查各任务同名日志与结果，失败重试请换目录。主机 Gloo 在本机文件和回环上建立组，子进程按可用核绑定。不要加载外来的检查点文件。

|记录|看哪一个量|能发现什么|
|---|---|---|
|ledger、loadstate|存储编号、当前、分段峰值|视图别名、分批加载、首次创建|
|shard|两个 rank 的 cases.split.events|方法调用与真正通信的差异|
|groups|times.orders 与 evidence|同轮慢端、完整存储和待用结果|
|grid|四端 cases 的 before、gradient、update|漏掉空间求和或重复统计|
|activations|trace、unique、error|反向读者、外层钩子、FP64 对照|
|write、read、one|history、one、two、missing_gap|连续训练、两种重新分片布局和负例|

## 二　昇腾设备采集

下列路径另需匹配的昇腾驱动、CANN、HCCL 和支持 torch_npu 2.10.0.post7 的工作环境。本次是单机 Ascend950DT_9582，torch 为 2.10.0+cpu 构建，设备扩展另载。脚本检查设备类型。换其他架构时要重新校准事件名、算子、拓扑及可用能力。下面的 python 使用设备环境，请先确认与主机虚拟环境分开。先启用匹配的 CANN 环境，再按上面办法设工作目录与缓存。将卡号和主机绑定范围换成自己独占的空闲资源。本例物理 4、5 用于双卡，单卡实验只用第一张，四卡另加入 6、7。设备作业逐项执行，不与其他设备试验叠跑。

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
npu-smi info
npu-smi info -t topo
ASCEND_RT_VISIBLE_DEVICES=4,5 LESSON_CPU_RANGES=112-127,128-143 \
  taskset -c 112-143 python lab/run.py work/card --mode device --seed 344
ASCEND_RT_VISIBLE_DEVICES=4 python lab/probes/phase.py work/check.json 344
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 LESSON_CPU_RANGES=112-127,128-143,304-319,320-335 \
  taskset -c 112-143,304-335 python lab/run.py work/four --mode grid --seed 344
```

只跑双卡可以省略四卡命令和 work/four。要从原件重新提取采集时段，请保留 pair-work 下两份 profile 目录。程序核对每个 rank 的 trace_view.json、kernel_details.csv 摘要和完整窗口。phase.py 另起进程，在前向与反向之间做同步，仅作定位，输入需与同一批 device_activations 的种子相同。

## 三　复算口径

first、second 分别为 341、342。每套主机九份，设备模式八份，四卡一份，独立分段一份。设备模式中的 source_write 由主机写入，随后的 device_read 才在两张卡上装载。*-programs.txt 锁各个入口的脚本与依赖表，*-stored.txt 为本次 DCP 物理文件摘要，*-topology.txt 为当时拓扑。不同次序列化无需得到相同文件散列。原始设备采集量大，章包提供窗口、调用、形状与原件摘要，重跑会产生自己的原件。

分组的每一对时间为 Python 返回和同步完成，单位微秒。取后者，同轮取两端较大值，最后跨轮取中位数。首遍和三次预热都不混入稳态。成对实验先校验与测峰值，再预热三轮、测十一轮，没有独立的进程冷启动数据。它没有覆盖优化器、数据读取与完整训练。阶段实验显示同步边界下的读数，地址复用、事件时序、峰值与胜出次数都不应跨设备照搬。

最后请回到最早碰线处，只改动一件事。先验工作量、梯度和继续更新，再看同一段的峰值和交付时间。任意一项失败，都留下输入与状态，供下一次复现。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-device-shard-json"></a>`device_shard.json` | [shard.py](shard.py) |
| <a id="data-phase-json"></a>`phase.json` | [phase.py](probes/phase.py) |
