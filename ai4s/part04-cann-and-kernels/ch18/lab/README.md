# 第 18 章实验　从地址复查到保留独立结果

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch18/` 目录执行。使用新目录保存输出，保留 Python 断言。

在 ch18 目录运行。每次给出一个尚不存在的输出目录。运行脚本只接收新目录，不改文中记录。不要用 python -O 跳过断言。同一版本、同一类机器也可能得到不同的性能排序。

## 先在 CPU 上工作

制作环境为 Linux aarch64、Python 3.12、CPU PyTorch 2.10.0、NumPy 1.26.4。可在工作区已有的读者环境内按 requirements.txt 配置。运行脚本使用当前解释器，设置单线程。完整测量会选择当前进程可用的第一个 CPU，若要绑定到指定的可用核，请在启动器外用 taskset。输入均为脚本生成，校验不下载模型或数据。

```bash
python lab/run.py local

python lab/run.py sweep --full --seed 181
```

第一项只重建地址、两个分工和五种输入的独立答案。完整模式增加 11 组单发计时与三组八份工况。程序段以本章目录为起点，单独运行可将 lab 加入模块搜索路径。

## CUDA 离线编译选项

[工具版本](cuda-tools.txt) 是本次 13.4.92 工具链组件。使用匹配的主机 C++ 编译器、CUDA 头文件和运行库，确保 PATH 内 nvcc、cuobjdump 及其配套工具来自同一安装。构建时无须 GPU。

```bash
python lab/run.py compile --full --cuda-build
```

在 compile/gpu-detail 复查五个 cubin 的编译日志、资源、ELF 与 SASS。脚本中的提取器针对本次格式，换版先查工具输出。若另有分配的单张 SM90 设备，可在仅该卡可见时运行 compile/gpu-detail/check-sm90。它验证两种映射的全部输出并打印占用率 API 的结果。使用统一内存，规模极小。采集速度前需另建大规模、常驻输入的对照。本机只编译和链接，无 GPU 运行数据。

## 昇腾真机选项

对应实验为 Linux aarch64、Ascend950DT_9582、CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。请使用与硬件配套的驱动、运行时、编译器、profiler 和扩展环境，设置好 ASCEND_HOME_PATH。ASCEND_RT_VISIBLE_DEVICES 必须为分配给本测试的一张空闲卡的编号。程序核对可见卡数和型号，使用逻辑 0。脚本不申请设备，不自动选择卡。每组独立子进程，交错测量与 profiler 分离。大表单张约 679 MB，另有临时张量、图池和跟踪数据库，请预留内存和磁盘。

```bash
python lab/run.py moves --npu --only tiles
python lab/run.py together --npu --only padding decision
python lab/run.py card --npu --seed 181
```

第二份独立数据用另一个新目录和 --seed 182。seed 改变测量顺序，固定的输入分布由 workload.py 等构造。实卡新版本若改变任务拆分，核验器会要求重新对照窗口。未通过时看相应日志和 *-detail 下的原始导出，不能直接沿用书中的任务次序。

|记录|独立复查要点|
|---|---|
|address / gpu|查看行号与边号的对应、行内起点、两条读取、分工变化和编译证据|
|cpu / npu|核对每个输入及四个返回值的形状、散列和样本。批处理对照另见 batch|
|tiles|先看 cases 的三行带间隔与两侧标记，再看 runs 的槽数、批数、启动顺序与任务|
|pmu / join|四次独立采集。按相同组、相同行号查相对时序与数据库全局号。详细原始数据库在本地复跑目录，归档保存导出值、抽样和散列|
|mix / spacing|前者在同一时钟中交错图条件，后者独立改地址跨度。连发测量须除以 batch|
|submit|区分预分配、捕获加首次执行、借用输出、单独留存。times 键为 1 或 8|
|padding / decision|恢复外部 37 列。后者对六个实现再测一次，many 保留八个相互独立的结果，时间除以 8|

samples 每项的两个数依次为函数返回和同步完成相对起点的微秒数。first 指进入相应测量环节的第一次，可能已有上下文初始化或正确性调用。实际主机进程冷启动不在这个数里。orders 记录每轮次序，配对按各自样本数组相同下标。不能拼接不同采集或不同进程中的单项来伪造整步。

请先复原一条地址和一个反例，再根据自己的调用边界比较候选。最终要交出一项有条件的建议，说明运行环境、独立结果的数量，以及哪种输入会让你撤回。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-address-json"></a>`address.json` | [address.py](address.py) |
| <a id="data-cpu-json"></a>`cpu.json` | [run.py](run.py) |
| <a id="data-gpu-json"></a>`gpu.json` | [gpu.py](gpu.py) |
| <a id="data-join-json"></a>`join.json` | [join.py](join.py) |
| <a id="data-mix-json"></a>`mix.json` | [mix.py](mix.py) |
| <a id="data-npu-json"></a>`npu.json` | [run.py](run.py) |
| <a id="data-padding-json"></a>`padding.json` | [padding.py](padding.py) |
| <a id="data-pmu-json"></a>`pmu.json` | [run.py](run.py) |
| <a id="data-spacing-json"></a>`spacing.json` | [spacing.py](spacing.py) |
| <a id="data-submit-json"></a>`submit.json` | [submit.py](submit.py) |
| <a id="data-tiles-json"></a>`tiles.json` | [tiles.py](tiles.py) |
