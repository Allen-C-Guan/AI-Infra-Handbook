# 实验手册　检查一次频域改写

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch22/` 目录执行。使用新目录保存输出，保留 Python 断言。

读者要交付同一份输出和梯度，用原始数据证明准备、频带、布局或变换本身哪一项值得改。先用 CPU 完成复核。FFTW、cuFFT、昇腾分别在具备条件的环境中独立运行。全部输入是程序合成的张量，不下载模型。

## 1　运行地点和最短实验

进入 ch22 目录。每次指定一个不存在的输出目录，失败后留住 .log 与 -detail，以另一个新名字重试。Linux、CPython 3.12，作者 CPU 为 aarch64。保留 Python 断言。以下命令把创建的环境与临时目录放在本章目录。

```bash
mkdir -p work/tmp work/cache work/home
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv work/reader
cpu="$PWD/work/reader/bin/python"
"$cpu" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$cpu" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$cpu" lab/run.py local
```

如果已经有普通 CPU 读者环境，只需让 cpu 指向它的解释器。正文代码默认以 ch22 为当前目录。手动摘录运行时把 lab 加到模块搜索路径。其余 C++ 摘录说明调用，完整程序另附。先打开 local/lesson.json。

- points 的 4 号例子应在 dR 处得到 [3,−2,1,0]。8 与 9 的单边位置数相同，最后一个复数的虚部分别消失与保留。
- plane 检查二维轴错位。cache 中将同形状计划和错误重用频谱放在一起。views 将实分量和复数的步幅换算到同一字节。
- checks 跨偶数、奇数、截断和不同输入输出通道。gradcheck 检验直接投影配合实块乘法对输入与两组参数的导数。手算与数值梯度都不能取代对真实任务的检查。

## 2　CPU 完整层

```bash
env -u PYTHONPATH "$cpu" lab/run.py host --full

env -u PYTHONPATH "$cpu" lab/run.py repeat --full --seed 222
```

CPU 实验进程用单线程，固定到允许的第一个逻辑 CPU。可在启动前用 taskset 选择允许集合。输入生成种子独立于调度，--seed 改变各轮竞争顺序。完整层的估计不包含数据装载、优化器或其他模型层。

|原件与新运行的文件名|应查什么|
|---|---|
|host|实变换与逆变换，两份明确给定的上游，四次调用的实际返回类型和分配父子关系|
|cpu|分尺寸核对完整层、准备、单项时钟与复用旧频谱的反例|
|places|先输出视图，再把观察延至矩阵乘和两路相加|
|race|四种 M 在同一轮交错，同一长度与换长度的多步请求各自从头算|
|plane_cpu|分离实分量后的共享与复制，保留原版对照|

从 spectral.py 中的 batch、reference、layer 与 partial 开始。若改动精度，保留独立的高精度复数参照，逐项查最终输出、中间分量以及 dx、dw、dlocal。diff 记录最大绝对差与相对二范数。比较不同 M 的结果是截断试验，不能拿较小 M 的时间当作等价实现提速。

## 3　独立 FFTW 计划和并发

要有 C++20 编译器、pthread、binutils 与单精度 FFTW 开发文件。作者从 [FFTW 官网](https://www.fftw.org/download.html) 取得 3.3.11，按官网公布的归档核查，下面固定本次实际源包摘要。Linux aarch64 采用 NEON，其他架构选择适用的配置选项。FFTW_ROOT 下应有 include/fftw3.h 和 lib/libfftw3f.so。可以使用现有库。需要独立构建时，在上一步工作目录执行。

```bash
export FFTW_ROOT="$PWD/work/fftw"
(
  cd work
  curl -fSL https://www.fftw.org/fftw-3.3.11.tar.gz -o fftw-3.3.11.tar.gz

  tar -xzf fftw-3.3.11.tar.gz
  mkdir build
  cd build
  ../fftw-3.3.11/configure --prefix="$FFTW_ROOT" --enable-float --enable-neon --enable-shared --disable-static --disable-fortran --disable-doc
  make -j4
  make install
)
env -u PYTHONPATH "$cpu" lab/run.py many --fftw
```

默认测试继承可用的 CPU 集合。对照并发时，先核 `os.sched_getaffinity(0)` 与 /sys/devices/system/cpu/cpu编号/topology/thread_siblings_list，找两个同核线程和另一个不同核的线程。作者环境使用以下编号，若本机不符就替换为实际分配的编号。如无同核线程可用，不把两个不同核的试验标成同核。

```bash
env -u PYTHONPATH "$cpu" lab/run.py cpus --fftw --cpu-pair 20 21 --other-pair 20 22
```

fftw 与 split 分别保存两种亲和性试验，siblings.txt 说明硬件拓扑。每个计划同时执行 64 条。cases 每行有布局、正逆计划创建的合计时间、首批与之后 19 批的两段时间。concurrent.windows 各列按顺序为轮号、策略号、总耗时、两位执行者从进入等待到允许执行的间隔、两段执行时间和最大误差。策略 0 为一个线程做完，1 为共享锁串行，2 为两线程并发。单位微秒。只让执行函数并发，数组各自独立，线程停止后才销毁计划。

## 4　cuFFT 的宿主检查与设备入口

Linux、g++、binutils。作者使用 CUDA 13 运行时 13.4.92、CCCL 13.3.5.0.6 和 cuFFT 12.5.0.65，头文件报告 12.5.0。设置 CUDA_ROOT 指向具有 include 和 lib/libcudart.so.13 的运行时根目录，CUFFT_ROOT 指向含 include/cufft.h 与 lib/libcufft.so.12 的根目录，CCCL_INCLUDE 指向包含 cuda 和 thrust 的头文件目录。若工具包使用 lib64，可在工作目录用链接提供 lib。保持动态链接器能找到所需依赖。

```bash
env -u PYTHONPATH "$cpu" lab/run.py built --cuda-build
```

检查 cuda.json。程序验证 480、512、513 六组地址覆盖，核对真实库链接与动态符号，executed_cuda 为 false。没有卡时停在这里。若已分配兼容 NVIDIA GPU 并设定可见范围，可另行运行设备核验。

```bash
LD_LIBRARY_PATH="$CUFFT_ROOT/lib:$CUDA_ROOT/lib:${LD_LIBRARY_PATH:-}" built/cuda-detail/geometry --verify
```

设备模式为每个长度和布局创建正逆计划，查询工作区，按串行方式绑定，分别用两帧检查所有频率以及回到原位置的误差。作者没有执行这一步。不要将一次核验换算成性能结论。

## 5　950DT 真实任务

使用另一个终端与已配置驱动工具链的独立 Python。作者为 CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7、Ascend950DT_9582。激活单个已分配且空闲的设备，DEVICE 为分配到的物理编号。运行时使用逻辑 0，脚本设置矩阵乘 allow_hf32 为假。配置 ASCEND_WORK_PATH、ASCEND_CACHE_PATH、ASCEND_PROCESS_LOG_PATH 与临时目录到工作区。建议空闲主存与设备内存各留数 GiB，scale 有宽表和双精度参照。每组独立进程，防止状态互相污染。不要从生产服务进程清空计划。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${DEVICE:?set one assigned device}"
python lab/run.py small --npu --only board cache
python lab/run.py layouts --npu --only npu tasks plane_npu promote
python lab/run.py sequences --npu --only match scale
python lab/run.py whole --npu
```

最后一行已包括前三行所有设备项目。只选一组也可给该目录运行校对。

|实验|读结果时先问|
|---|---|
|board|每个阶段有没有自己的任务窗口？两次 MatMul 形状能否解释不同的步幅？|
|cache|容量充足时哪一步新增条目？单步同步与模拟的缺失次数分别来自哪里？|
|npu、tasks、plane_npu|原生复数批乘是否实际完成？复制进入了哪一份消费者的时间？|
|match|跨模式按轮比较与首次准备的窗口分别有没有额外的同步？|
|scale|4096 的反例能否复现？申请请求量和实际块大小是否相同？|
|promote|升精度和主机回退后的外部类型与四项答案是否正确？|

分析器版本会影响字段、时间戳和事件。底层分配历史、分派查询和计划缓存对象都是与当前扩展版本有关的诊断入口。完整采集在对应 -detail/trace，书中 JSON 留下按标记归入窗口的任务、主机摘要和采集文件哈希。分配器地址已映成小编号。内存统计为相对起点的增量。容量试验在清空、改变或恢复设置前先同步，进程结束前还原初始容量。

## 6　怎样从原始时钟作判断

first 和 second 分别用调度种子 221、222 生成。clocks.py 每个候选先存一份 first，随后记录 warm 次预热后的交错顺序 orders 和 samples。每一对数为从起点到主机提交结束、从同一起点到同步完成的累计微秒。两者不能相加。探测正确性有时已经预热过程序。需要测首次计划的项目由程序重置，不能将普通的首个计时样本当作进程冷启动。cache 的 rows 依次是长度、帧编号、条目数、提交与完成时间。多步 match 则只在完整序列结束时显式等待。

复核时从同一轮成对相减。跨运行不要强求相同时间或相同排名。换版本后若入口能直接执行、步幅变化或分配消失，重新核对来源。最后写清楚你愿意保留的对象、改变它会让答案过期的条件，以及在哪一种完整请求上应该退回已有实现。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-board-json"></a>`board.json` | [run.py](run.py) |
| <a id="data-cache-json"></a>`cache.json` | [run.py](run.py) |
| <a id="data-fftw-json"></a>`fftw.json` | [run.py](run.py) |
| <a id="data-host-json"></a>`host.json` | [run.py](run.py) |
| <a id="data-match-json"></a>`match.json` | [run.py](run.py) |
| <a id="data-npu-json"></a>`npu.json` | [run.py](run.py) |
| <a id="data-places-json"></a>`places.json` | [run.py](run.py) |
| <a id="data-plane-cpu-json"></a>`plane_cpu.json` | [run.py](run.py) |
| <a id="data-plane-npu-json"></a>`plane_npu.json` | [run.py](run.py) |
| <a id="data-promote-json"></a>`promote.json` | [promote.py](promote.py) |
| <a id="data-race-json"></a>`race.json` | [run.py](run.py) |
| <a id="data-scale-json"></a>`scale.json` | [scale.py](scale.py) |
| <a id="data-siblings-txt"></a>`siblings.txt` | [run.py](run.py) |
| <a id="data-split-json"></a>`split.json` | [run.py](run.py) |
| <a id="data-tasks-json"></a>`tasks.json` | [run.py](run.py) |
