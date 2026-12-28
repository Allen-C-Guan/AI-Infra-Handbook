# 第 20 章实验手册　最后一个数由谁交

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch20/` 目录执行。使用新目录保存输出，保留 Python 断言。

在 ch20 目录运行。输入在本地合成。入口 [run.py](run.py) 为每次试验新建输出目录，不覆盖旧数据。请在工作区内配置独立环境，保留 Python 断言，不能用 -O。独立输出目录另含完整采集、编译产物与每项子进程的日志。两份书中证据在 first 与 second，可以从离线网页打开。

## CPU 与离线 CUDA

本章在 Linux aarch64、Python 3.12、PyTorch 2.10.0 CPU、NumPy 1.26.4 上复核。完整 CPU 程序固定单线程并从进程允许的 CPU 中选第一个。依赖见 [requirements.txt](requirements.txt)。默认试验不要求专用硬件或编译器。

```bash
python lab/run.py local

python lab/run.py host --full --seed 202
```

第一组重建三种分布、四种任务表、错误对照和成员表。第二组还含 CPU 时钟。验收器逐项复核两份归档、独立双精度参考以及正文 35 个示例，须留出多份 2048 组输入和参考所需的内存。逐段摘录执行时，将本章的 lab 加到模块搜索路径。

配套的 [CUDA 工具](cuda-tools.txt) 为 13.4.92。若 nvcc 和 cuobjdump 可见，可以加 --cuda-build。会在新目录下的 sm90 生成二进制、汇编、按顺序存放的六份输入和一个链接好的验证程序。作者无 NVIDIA 设备记录。仅在另有分配给自己的单张 SM90 设备时，才单独在 sm90 目录执行 `./check-sm90 cases.bin`。该程序使用统一内存，只检查值。不要拿这六份小数据报吞吐。

## 昇腾读者

作者环境为 Ascend950DT_9582、CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。请在驱动、编译器、profiler 和扩展匹配的环境中先设置 ASCEND_HOME_PATH。ASCEND_RT_VISIBLE_DEVICES 应当只指定分配给当前试验的一张空闲卡。程序使用逻辑 0，设备任务由相同解释器分进程执行。为重建提交边界，设备子进程设置 TASK_QUEUE_ENABLE=1。测试使用单一当前流与固定输入，不适用于跨流或未验证的任意指针。

```bash
python lab/run.py guards --npu --only device
python lab/run.py prices --npu --only npu isolate incoming refresh decide
python lab/run.py card --npu --seed 201
```

完整命令包括前面各项和 order、rounds 两个故障与数值试验。重复用新目录与 --seed 202。时延、舍入和错误复现频率可能改变。若运行环境禁止后端回退，请保留 npu.log 和错误信息，使用其他不依赖回退的 --only 分项。正式任务不要求设备去执行越界或非法的索引。

- [contract.py](contract.py) 给第 26 章工程接入保留 recv37.v1。单份是连续 FP32 [140,37]，同一批的所有样本有相同的行长，独立编号。X 的取值和上游梯度刻意可以精确表示。数值压力试验另用消去低位的输入。
- [tasks.py](tasks.py) 仅适合本章小模板。枚举按相同单位费用，分配工作不含清零、归并和提交。设备表只由名单内的模式生成，不接收任意字节表。Bound 持有缓冲直到同步完毕，调用期间不得修改其存储和工作表。
- [build.sh](build.sh) 编译 parcel.asc 和空间查询。输入必须由宿主先行验证。order 只在自有缓冲中演示一次提交时机错误，缓存地址的路径不用于正式计时。每次验值前完成同步。实际错误数以重跑为准。
- cpu、npu 是 bench.py 的完整交付。isolate 允许复用输出，其中 first 和 last 是诊断分段，不能当成最终结果。incoming 与 refresh 仅在已知相同直方图的前提下换乱序输入。decide 另量新结果、两次交付、准备开销及 NaN。rounds 不拿极端数值计时。
- 样本为从发起到返回、从发起到完成的两个微秒数。repeat 是一次计时连续提交的次数，表列 median 已按 repeat 折算。orders 保存每轮的先后，求配对差按同一轮相减。first 是进入测量环节的第一次，之前可能已建上下文、验值和热身。首次提交负例的 cold 只指该进程第一次在这张表上执行缓存地址的清零与归并。
- 时间线按相对原点和同步窗口归入同一调用。tasks 来自 kernel_details.csv，host 记录筛出的框架、运行时和关联事件，不能相加估算独立传输量。每个运行目录中还保留原始采集供追溯。

验收报告应先交代结果语义、运行环境与合法输入，再列明重排费用、竞争路径、采用范围和退出条件。第 26 章会把手工直接启动和真正的框架接入分开核查。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-decide-json"></a>`decide.json` | [decide.py](decide.py) |
| <a id="data-device-json"></a>`device.json` | [device.py](device.py) |
| <a id="data-gpu-json"></a>`gpu.json` | [gpu.py](gpu.py) |
| <a id="data-isolate-json"></a>`isolate.json` | [isolate.py](isolate.py) |
| <a id="data-lesson-json"></a>`lesson.json` | [lesson.py](lesson.py) |
| <a id="data-order-json"></a>`order.json` | [order.py](order.py) |
| <a id="data-stderr-txt"></a>`stderr.txt` | [run.py](run.py) |
