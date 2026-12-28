# 双相机数据与基础测量

[← 实验索引](../README.md) · [导论与 RLinf](series/README.md) · [推理、算子、仿真与评测](advanced/README.md)

在 `embodied-ai/code` 目录执行。本页说明如何重新获得导论中的观测、数据、设备和仿真记录。E 编号标识原始测量，L 编号标识教材实验。复核已有记录只需 `python -S replay.py A`。以下重采步骤会更新当前副本，请另备工作目录。

## 观察一次动作

```bash
python -S experiments/replay.py 54 55 56 62 73 90 122 134
```

对照[逐帧记录](../results/episode.csv)找出命令变化和物理反馈。排队部分使用另一套人工时钟。

## 重建环境与数据

本机版本为 AArch64、Python 3.12.13，隔离环境在代码目录的 `.envs/book` 中，继承主机的 PyTorch、torch_npu 与 CANN。初始化脚本不更改系统组件。其余依赖版本见 [requirements.txt](../requirements/requirements.txt)。在其他机器上，读取、重排与汇总可单独运行。重编码要求 PyAV 包提供 libsvtav1，原视频解码要求 libdav1d。

```bash
bash common/setup.sh
source common/env.sh
python experiments/fetch.py
python experiments/audit.py
```

数据脚本固定两份 Hugging Face 提交，只取复现所需的元数据和分片，包括两份用来验证错位的 PNG 文件。下载约 580 MiB，已有文件会校验 SHA-256 并复用。默认路径已锁定，另加 `--inspect-footer` 可联网重做分片定位。未获取整个数据集。具体提交与分片见[下载清单](data.lock.json)。

审计程序对照全部 2,053 个样本，输出 [audit.json](../results/audit.json)、轨迹表、原始 PNG 及由相同 512 对 PNG 编成的四个对照视频。不同 SVT-AV1 版本可能产生不同编码结果，应以本次关键帧间距、时基和实测误差为准。

## 分层测量

```bash
python experiments/benchmark.py reader
python experiments/fullpath.py
python experiments/reorder.py
```

| 实验 | 查询范围 | 输出与用途 |
|---|---|---|
| 文件入口 | 四个表、选中 16 条轨迹、512 个随机位置 | parquet.csv 是独立读表，fullpath.csv 计入准备与读取，path_summary.csv 去掉首轮 |
| 热读 | 前 512 个位置中选 384 个，三轮 | reader.csv 与 reader_summary.csv，双相机时间步/秒 |
| 重排 | 受控 G = 16，四种前瞻大小 | reorder.csv 记录顺序恢复后的 SHA-256、帧数与速率 |
| 训练 | 每轮 1,088 个随机位置，其中 64 个预热 | steps.csv 为逐步记录，runs.csv 为逐轮记录，training_summary.csv 为逐列中位数 |
| 追踪 | 串行三步、两条八线程路径单独采样 | device_trace.json、trace8_png.json、trace8_mp4.json，均可用本地兼容 Chrome Trace 的工具打开 |

这里的「样本」是一对双视角画面关联的一个时间步。三轮的每步均值与分位数分别在轮内求出，再逐列取中位数。P95 为 NumPy 默认线性插值。率用总样本数除以计量区间墙钟计算。不同列的中位数不必落在同一轮，不能强求它们可以加减还原。

### 单卡训练及设备分析

E02 的可复现配置为一张 Ascend 950DT、CANN 9.2.1、驱动 25.1.rc3.2、torch 2.10.0+cpu、torch_npu 2.10.0.post7。可指定其他可见单卡。本项实验未进行多卡或 GPU 跑分，机器已有训练栈的情况下依次执行以下步骤。

```bash
source common/env.sh
python experiments/benchmark.py smoke --device npu:0
bash common/train.sh npu:0
python experiments/benchmark.py investigate --device npu:0
python experiments/summary.py
python experiments/traces.py
```

先完成前后向、锁页和视频并发的冒烟测试，再执行训练矩阵。训练脚本在独立阶段导出串行设备时间线。若只想重新采集该轨迹，可执行 `python experiments/benchmark.py trace`。八线程实验用独立 profiler，采样收尾安排在生产线程退出之后。操作系统调度和其他主机任务不受本程序控制。测试没有清理系统页缓存或更改整机配置。

[traces.py](traces.py) 根据本次工具链输出的事件名定位 Ascend Hardware 上的 aclnn 区间，在每个受检步确认 40 个事件。更换运行时可能改变数量和命名，届时应重新核对过滤口径。两种八线程路径选取 ProfilerStep 28～47，避开队列排空。吞吐表使用无分析器的 45 组记录。没有采集 AI Core 硬件计数器。

## 仿真、动作生成与配对评测

使用与宿主相匹配的 PyTorch。下面的动作生成实验在 CPU 上运行，仿真和并行环境的设备部分还需昇腾软件栈。离屏渲染使用 OSMesa。末行从 [E09 的服务时间](../results/e09_validate.json)生成合成配对试验。

```bash
source common/env.sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python experiments/flow.py
bash common/extras.sh sim
source common/sim.sh
python experiments/physics.py
python experiments/parallel_env.py
python experiments/loop.py
```

### 完整策略的额外环境

`common/extras.sh model` 只在 `.envs/model` 内安装推理路径所需的 LeRobot 与依赖，继承机器上的匹配训练栈。使用 `lerobot==0.5.1 --no-deps` 加 [单独列明的推理依赖](../requirements/model-requirements.txt)，未安装机器人、遥操作、可视化或完整 LeRobot 训练依赖。这样隔离了与基础环境不同的 Transformers 版本，软件包的可选依赖检查可能仍报告未满足项。基础环境和实验环境不要混用。

```bash
source common/env.sh
python experiments/get_smol.py
bash common/extras.sh model
source common/model.sh
python experiments/smol.py npu:7
python experiments/smol_audit.py npu:7
python experiments/smol_bench.py npu:7
python experiments/smol_bench.py npu:7 --validate
```

输入使用 fixtures/control 下由上文数据审计重建的 270 张原始 PNG、results/episode.csv 及公开权重。检查点约 907 MB，完整权重、分词器和状态统计的来源信息见 [smol_sources.json](../results/smol_sources.json)。获取后由 common/model.sh 打开离线模式。E09 的捕获兼容改动仅针对指定版本的常量掩码，借助 inspect 取得本地公开实现的一段函数，在进程中替换一处表达式，保留模板匹配与输出等价检查，不写回第三方包。首次失败记录为 [e09_capture_error.txt](../results/e09_capture_error.txt)。
