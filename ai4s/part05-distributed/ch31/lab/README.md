# 第 31 章实验手册　从交付清单到设备事件

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch31/` 目录执行。使用新目录保存输出，保留 Python 断言。

第一关要解释 2 号端收到的 1000、200、108。第二关要让两次通信都顺利结束却收到错误的字段。到第三关，才看谁在等通信。这三关只用主机就可以开始。以下以仓库中的 ch31 为工作目录。选择有足够可用内存与至少四个允许使用的 CPU 核的 Linux 环境，安装 GNU timeout。正文测试使用 Python 3.12.13、aarch64。

## 一　不需要设备的实验

```bash
mkdir -p work/{home,cache,tmp,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/quick --only contract packet letters
```

首次安装需要可用的包源，之后的程序使用本机数据。PyTorch 2.10.0、NumPy 1.26.4、MPICH 5.0.2、mpi4py 4.1.2 是普通 CPU 环境的组合。启动器使用解释器旁的 mpiexec，给每个子任务自己的工作区。输出参数指向尚不存在的目录。保留断言，避免用 Python 的优化选项。

打开 quick 中三份 JSON。contract 的 expected 由行切片构造，packet 由四个 MPI 进程复算，letters 用 PyTorch 的 Gloo 后端。对照 ranks 的第 2 项，先验 merged、halo 和 tables 中的 block，再按每端 order 解释 observed，最后再翻到第 31.1 节的第二个示例。

```bash
env -u PYTHONPATH "$p" lab/run.py work/hostrun --seed 313

PYTHONPATH="$PWD/lab" "$p" lab/review.py
```

完整主机实验共 13 项。可将下表项目名放在 --only 后，空格分隔。每次用一个新输出目录。主机每个非 MPI 计算进程在继承的可用核中选一核，Gloo 走本地回环，使用独立文件建立组。MPICH 单独启动，没有沿用该绑定逻辑。

|项目名|要动手完成的复核|
|---|---|
|contract、packet、letters|三份交付与字段互换。检查 single 的全零端，比较原始、占位和定长路径|
|check、separate|同一字段错误和一次形状错位。调试包装必须存在。核日程、错误中对自己的描述和序号 22、2|
|timeout|3 号睡 2.5 秒并跳过诊断。看 0 号是否正确指出 3 号。程序将预期的主机异常写回结果|
|layout|从局部贡献到一行、一列、一份副本。events、counts、path 分别采，不能相加|
|moves、domains|四端不均匀换轴、光环与两两成组。核 checks 后再读 times|
|window|单独算、单独归并、立即等、延后等及分块。第 31.10 节以完成时刻比较|
|grid、backward|成对位置的分片与副本。错误提前截断只核误差。一阶训练只测分片终点|
|drift|八项有符号贡献、六次重复归并、九条十二步拟合轨迹|

诊断仅限这四个本地可信进程。check 和 separate 在确认 Gloo 调试包装已生效后才引入一个可控形状差异。来不及完成的任务由外层 timeout 截止，诊断上限 40 秒，其他单项 600 秒，预留 6 秒终止宽限。不要把这些故障注入移到设备进程组。慢机器若超时，先查日志确认各端是否已就绪，保留超时原件再调整试验。

## 二　四端昇腾路径

使用已正确配置驱动、CANN、PyTorch 和 torch_npu 的独立设备环境。作者使用 Ascend950DT_9582、CANN 9.2.1 环境，PyTorch 2.10.0+cpu 底座配 torch_npu 2.10.0.post7。版本提交、物理设备、绑定与 HF32 设置在每端 environment。只在已分配的四张空闲卡上运行，且需要本地性能采集与 npu-smi 权限。程序针对 950DT 检查设备类型。

先单独检查 `npu-smi info`、`npu-smi info -t topo` 和 `taskset -pc $$`。在已配置设备环境的同一 shell 里把 `NPU_PYTHON` 指向该环境的解释器，`ASSIGNED_NPUS` 设为已分配的四个物理卡号，按本次 rank 次序用逗号分隔。设置 `LESSON_CPU_RANGES` 为四个可用的起止范围，用逗号分隔。若不指定，程序在当前可用 CPU 中按编号轮流分配。作者设置仅是本机示例，4、5、6、7 对应 112–135、136–159、304–327、328–351。实际值以记录为准。不要将普通主机虚拟环境当作设备解释器。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPUS:?specify four allocated physical IDs}"
export ASCEND_WORK_PATH="$PWD/work" ASCEND_PROCESS_LOG_PATH="$PWD/work/logs"
ulimit -c 0
"${NPU_PYTHON:?specify the configured NPU Python}" lab/run.py work/boardrun --seed 313 --npu
```

八项计算在设备上加前缀 device_，分别为 letters、layout、moves、domains、grid、backward、window、drift。另有 capture。用 --only device_letters 可以先做第一关。每项新起四进程。每端选择自己对应的可见设备并关闭矩阵乘 HF32。采集单独运行，第一轮预热，后面三轮活动。查 capture-work/work0 下的 trace_view.json 和 kernel_details.csv，按 pilot31/ 窗口分别重排。汇总原件保留本地相对时间、时长、可用的流与操作元数据，以及两份原始文件的摘要。若事件名、CSV 列、计量单位变动，先查新版本，再修改提取器与对应测试。不要把遗漏的任务记成零时间。

## 三　怎样重算与退回

核验会另外启动本机四个 Gloo 进程，运行含上下文的六段通信代码。其余十段在主机读原始记录或做小计算。正文中带 return、未声明输入或依赖通信组的片段需要这些上下文，完整实现见相邻实验程序。
- 每个有计时的 cases 项中，times.first 单列首次计时，samples 每次为主机函数返回与最终完成两个微秒数，orders 保存同轮次序。对每种方法逐轮取四端完成最大值，按轮配对。peak 记录分配器新增峰值、保留量和释放后增量，单位 B。整机容量、跨机时钟以及高分位长尾需另测。
- review.py 的 assess 为 moves 的两批候选提供入口。先打开源文件确认比较对象。没有同题数据或容量不足时，不会按时间强行选胜者。改变种子并没有改变 drift 的固定压力输入。
- 随书种子 311 与 312 分别对应 first 和 second。第二批第六个设备子作业出现一次运行时错误，原种子新进程从第六项起重跑四项，详见[异常记录](incident.md)。涉及设备报错时先保存各端第一处异常、时间、通信组、运行时和同步日志并停止该组。用新目录、同一程序和 --only 重做受影响的完整项目。不要拼接失败前后同一项的采样。
- NVIDIA 对照部分仅为源码和文档分析。本脚本不含 CUDA 运行分支，跨节点与生产模型的效果均未测。

最后保留一份在变化条件下仍然成立的判断。例如第 4 项只验第一步会批准错误的候选。把十二步的八项误差加回来，决定就会改变。

## 用两轮新测量评审

本章的候选选择程序按相同逻辑名读取两轮数据。将两次独立实验的输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-capture-json"></a>`capture.json` | [capture.py](capture.py) |
| <a id="data-check-json"></a>`check.json` | [run.py](run.py) |
| <a id="data-device-backward-json"></a>`device_backward.json` | [backward.py](backward.py) |
| <a id="data-device-domains-json"></a>`device_domains.json` | [domains.py](domains.py) |
| <a id="data-device-drift-json"></a>`device_drift.json` | [drift.py](drift.py) |
| <a id="data-device-grid-json"></a>`device_grid.json` | [grid.py](grid.py) |
| <a id="data-device-layout-json"></a>`device_layout.json` | [layout.py](layout.py) |
| <a id="data-device-letters-json"></a>`device_letters.json` | [letters.py](letters.py) |
| <a id="data-device-moves-json"></a>`device_moves.json` | [moves.py](moves.py) |
| <a id="data-device-window-json"></a>`device_window.json` | [window.py](window.py) |
| <a id="data-drift-json"></a>`drift.json` | [drift.py](drift.py) |
| <a id="data-grid-json"></a>`grid.json` | [grid.py](grid.py) |
| <a id="data-layout-json"></a>`layout.json` | [layout.py](layout.py) |
| <a id="data-letters-json"></a>`letters.json` | [letters.py](letters.py) |
| <a id="data-moves-json"></a>`moves.json` | [moves.py](moves.py) |
| <a id="data-packet-json"></a>`packet.json` | [packet.py](packet.py) |
| <a id="data-separate-json"></a>`separate.json` | [run.py](run.py) |
| <a id="data-timeout-json"></a>`timeout.json` | [run.py](run.py) |
| <a id="data-topology-txt"></a>`topology.txt` | [run.py](run.py) |
