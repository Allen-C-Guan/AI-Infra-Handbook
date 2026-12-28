# 第 19 章实验　同一张边表的两次来回

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch19/` 目录执行。使用新目录保存输出，保留 Python 断言。

目标是让 Y、边状态、点梯度与边权梯度都有可检查的归属，先核对执行路径，再测端点表示、排序和还原。实验数据都是脚本在本地构造。

## 读者环境

在 ch19 目录执行。每次使用尚不存在的输出目录名。保留断言，不用 python -O。作者的 CPU 环境是 Linux aarch64、Python 3.12、PyTorch 2.10.0 CPU 版和 NumPy 1.26.4，依赖在 [requirements.txt](requirements.txt)。使用工作区内的独立 Python 环境，OMP、MKL 等线程数由入口设为 1。完整 CPU 试验选取当前进程允许的第一个 CPU，可由 taskset 进一步限制。大表和双精度参考会同时申请多个张量，请保留充足内存。默认模式适于初次运行。

```bash
python lab/run.py local

python lab/run.py sweep --full --seed 192
```

默认模式重做六边、地址、缓存、错误对照与 CPU 上的接口探针。完整模式还要做五组规模和拓扑的时钟试验。本章目录为例子工作目录，单独执行例子时把 lab 加入模块搜索路径。

## 在单张 950DT 上复查

制作环境用 torch 2.10.0、torch_npu 2.10.0.post7、CANN 9.2.1 和 Ascend950DT_9582。使用与设备配套的运行环境和扩展，配置 ASCEND_HOME_PATH，工具需有 profiler、bisheng 和 g++。通过 ASCEND_RT_VISIBLE_DEVICES 只暴露分配给当前实验的一张空闲设备。脚本不自动选物理卡，使用进程内逻辑 0。先用对应的设备解释器运行下列命令。

```bash
python lab/run.py where --npu --only device gate
python lab/run.py order --npu --only npu trace factor life columns
python lab/run.py packets --npu --only packet
python lab/run.py card --npu --seed 191
```

最后一行已经涵盖前三行，可以直接做一次完整实验。换新目录加 --seed 192 做第二次。seed 改测量顺序，输入构造种子固定。设备子任务独立启动，日志和详细 trace 留在新目录。不要让其他采集占用同一张设备。运行在本机约数分钟，受 CPU、驱动、负载与采集解析速度影响。

- device 会有意尝试当前版本的 scatter_add.out。若后端策略禁止 CPU 回退或已新增实现，保留完整日志，检查 dispatch 表和当前任务。脚本不绕过设备侧限制。
- gate 比较默认与确定性开关，并在结束时恢复本次独立进程的默认设置。检查输出值并记录任务，不保证其他型号和版本也有相同路径。
- packet 目标固定为 dav-3510。输入只能由配套的宿主程序构造和校验。字节偏移放在非负 int32 位模式中，传给 uint32_t 本地表，三处缓冲均有固定长度，禁止把任意指针、未检查的外部偏移或跨包行号直接传给启动函数。编译命令在 [build.sh](build.sh)。replicas 复用同一二进制。

## 按证据找文件

|文件名|可检查的事实|
|---|---|
|lesson|六条边、逐字节地址、底表、逆置换和五种 CPU 错例|
|host、device、stderr.txt|同一组接口在两套环境中的分派、类型、单发时间和 NPU 窗口，另附 C++ 回退行|
|gate|编号逻辑值不变，底层布局或确定性变化。每组先停表验值，再独立采集|
|factor、columns|读写分开改动，以及从两列表准备一维端点的五个可执行版本|
|cpu、npu、trace|五种图形和规模的按行基准，另有一份交叉配对设备证据|
|life|一次生成端点，变换建表次数、实现和同步位置。每个读数包含整段请求|
|packet、replicas|按包与跨包、预制偏移、相同内容不同地址的真实取数|

时钟里的 samples 各项为从测量起点到函数返回、到最后同步的微秒数。orders 按轮次记录执行次序。首项 first 是相应测量环节的第一次，进入前另有独立验值，整个进程的启动开销不在里面。median 已除以 repeat。分析配对差时，用各自样本的相同下标相减再除以 repeat。life 中一个函数内部有多个结果，repeat 为 1，不能再把记录误作单步。

profile 中的 windows 只把相对时间落在同一同步区间的事件归入一个调用。tasks 来自 kernel_details.csv，host 存储筛出的框架、运行时和相关 trace 事件，可能彼此嵌套。两份完整导出的摘要随原件保存，详细跟踪可从新目录复查。切勿跨采集批次按任务号拼接。不同版本和环境下，先辨认调用身份，再根据自己的成对重跑判断快慢。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-cpu-json"></a>`cpu.json` | [run.py](run.py) |
| <a id="data-device-json"></a>`device.json` | [run.py](run.py) |
| <a id="data-host-json"></a>`host.json` | [run.py](run.py) |
| <a id="data-life-json"></a>`life.json` | [run.py](run.py) |
| <a id="data-npu-json"></a>`npu.json` | [run.py](run.py) |
| <a id="data-stderr-txt"></a>`stderr.txt` | [run.py](run.py) |
| <a id="data-trace-json"></a>`trace.json` | [engine.py](engine.py) |
