# 第 14 章实验　跨过前后向的那份量

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch14/` 目录执行。使用新目录保存输出，保留 Python 断言。

先在纸上写出三条消息的梯度，再查[记录入口](#data-split-json)。`dual` 是故意让反向从另一份表恢复编号的应用提议，`direct` 是从原编号自动求导的对照。

## 主机重放

作者在 Linux aarch64、Python 3.12、PyTorch 2.10.0+cpu 上执行。依赖见[版本表](requirements.txt)。最小实验运行分区、单项分解、高阶路径、运行时捕获和换版。`--lower` 加入实际 CPU Inductor 与生成程序，需要可用的本地 C++ 编译器。`--timing` 另行记录时间与分配器，需要 Linux 亲和性接口。测量时每条候选另起进程，耗时高于预热后的单次训练。必须给每次试验一个尚不存在的目录，不覆盖文中记录。

在项目根使用已有的读者解释器，所有实验和缓存都留在工作区。

从 ch14 所在目录运行以下命令。已有环境可跳过安装。不要禁用 Python 断言。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/python/bin/python -m pip install -r lab/requirements.txt
.work/python/bin/python lab/run.py trial

.work/python/bin/python lab/run.py complete --lower --timing
```

重放核对版本相关的源码和程序细节，包括顺序、求解结果与错误。换构建时应保留差异并核对来源，不能把不同实现的程序文本强行对齐。新计时只复核原始轮次、配对、峰值与计算，不要求时长相同。

|想复查的结论|试验入口|第一轮资料|
|---|---|---|
|手算损失、同形错表和用户写入|[模型](subject.py)、[编译与执行回调](split.py)|[真实区域](#data-split-json)|
|强制选择的总代价，另一位使用者|[约束网络](cost.py)|[31 项对照](#data-cost-json)|
|错误消失发生在什么位置|[切换单条规则](decompose.py)、[完整后端](lower.py)|[分解](#data-decompose-json)、[生成体](#data-lower-json)|
|峰值与保留量、换版|[测量](budget.py)、[生成程序](remat.py)、[输入快照](version.py)|[时间](#data-budget-json)、[内存](#data-remat-json)、[重放](#data-version-json)|
|混合导数和引擎捕获|[求力与残差](higher.py)、[叶子钩子](hooks.py)|[求导矩阵](#data-higher-json)、[八种组合](#data-hooks-json)|

## 昇腾重放

单独使用匹配 CANN 与 torch_npu 2.10.0.post7 的环境。作者用的是 CANN 9.2.1 目录、配套 TorchAir、Ascend950DT_9582。保持工作区内的日志、临时目录与运行缓存。以下命令在项目根运行，先把环境变量 `DEVICE_ID` 设为自己获分配的空闲单卡物理编号。脚本只在显式选择一张可见设备时运行，进程内编号为 0。CPU 读者包不含设备运行库。

[驱动](run.py)为每类试验单独启动进程。只发出经入口校验的合法表。例中的 `short`、`wrong` 仅在 CPU 故障对照中绕过检查，不能直接交给未验证的后端。局部注册只允许在当前独立测试进程使用，退出即恢复。不应把它当作全局分派或任意输入的生产规则。

- [训练入口](air14.py)检查分区和真实前后向转换。[局部规则](extension.py)只表达带严格前提的 int64 重载。[实际执行](#data-air-json)与[补转换](#data-fixed-json)保留了停止位置和输入形状。
- [设备混合导数](science_device.py)独立比较显式求力、函数变换、只编损失与物理残差，见[记录](#data-science-json)。
- [设备跟踪](trace14.py)、[时间对齐](extract.py)将任务明细和同次时间线联结，见[结果](#data-tasks-json)。[梯度种子](seed.py)另探查别名与隐式填充，见[两条清单](#data-seed-json)。原始任务 CSV 和跟踪 JSON 的摘要在记录中，重放会在输出目录下重新产生这些文件。主机范围含同步，不据此给出无探针时延。
- [独立计时](device_clock.py)和[分配器小试验](isolate.py)分别对应[训练读数](#data-device-json)和[临时峰值](#data-isolate-json)。峰值从单独的分配器采样取得。采集器关于部分内存记录不完整的警告保留在过程日志中，内存分析不使用缺失记录。

最后回到整步决策。把输入是否已持有编号、布局和版本是否稳定、训练是否需要高阶导数写在报告首行。缺一项都可能让你比较了两件不同的事。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-air-json"></a>`air.json` | [run.py](run.py) |
| <a id="data-budget-json"></a>`budget.json` | [budget.py](budget.py) |
| <a id="data-cost-json"></a>`cost.json` | [cost.py](cost.py) |
| <a id="data-decompose-json"></a>`decompose.json` | [decompose.py](decompose.py) |
| <a id="data-device-json"></a>`device.json` | [run.py](run.py) |
| <a id="data-fixed-json"></a>`fixed.json` | [run.py](run.py) |
| <a id="data-higher-json"></a>`higher.json` | [higher.py](higher.py) |
| <a id="data-hooks-json"></a>`hooks.json` | [hooks.py](hooks.py) |
| <a id="data-isolate-json"></a>`isolate.json` | [isolate.py](isolate.py) |
| <a id="data-lower-json"></a>`lower.json` | [lower.py](lower.py) |
| <a id="data-remat-json"></a>`remat.json` | [remat.py](remat.py) |
| <a id="data-science-json"></a>`science.json` | [run.py](run.py) |
| <a id="data-seed-json"></a>`seed.json` | [seed.py](seed.py) |
| <a id="data-split-json"></a>`split.json` | [split.py](split.py) |
| <a id="data-tasks-json"></a>`tasks.json` | [run.py](run.py) |
| <a id="data-version-json"></a>`version.json` | [version.py](version.py) |
