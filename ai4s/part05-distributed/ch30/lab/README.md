# 第 30 章实验手册　用全局坐标审查一次换轴

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch30/` 目录执行。使用新目录保存输出，保留 Python 断言。

先查地址，再查频率与用户的结果，最后才看用时。以下在仓库中的 ch30 下执行。代码仅使用自造输入。正式数据来自 Linux aarch64、Python 3.12。普通实验留四个以上 CPU 核。带采集的设备程序需要通信与性能采集权限。

## 一　先把 120 个标记搬一遍

```bash
mkdir -p work/{home,cache,tmp,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/quick --only layout exchange
```

`layout` 只生成表。`exchange` 由同一环境的 MPICH 启动四个进程，按全局号排成两行两列。直接调用时也可用 `work/host/bin/mpiexec -n 4 "$p" lab/exchange.py work/other.json`。文件会保留四个进程的原始地址和中间误差。

|本次先查哪里|为什么|
|---|---|
|exchange.json → cases → 4x6x8/exact → ranks → 1 → tags → 0|输入与打包里的标记 23 在不同地址|
|同一案例 → ranks → 0 → tags → 0|接收与拼接后，偏移从 23 变成 14|
|同一案例 → ranks → 0 → checks → impulse/both|倒回去能恢复，谱却错了 2|
|同一案例 → ranks → 3 → checks → impulse/flip → delta|局部偏移 35 多了一笔 0.3125|
|5x7x12/pad → ranks → 任一端 → plan|同组等槽与有效长度分开，反向再按原地址取回|

单独运行正文 Python 片段时，从本章目录用 `PYTHONPATH="$PWD/lab" "$p"` 启动。保持断言开启。

## 二　实装库与普通主机

直接做 Gloo 和 MPI 的主机路线，无须 FFTW 或 JAX。

```bash
env -u PYTHONPATH "$p" lab/run.py work/local --seed 301
```

普通主机共八组。末六个项目和设备程序使用同一套实现，项目名在设备上加 device_。若只需其中一些，传 --only 和对应名字。

|项目|进入程序|要核的内容|
|---|---|---|
|semantics|semantics.py、redistribute.py|每端 22 项输入和分片变体，输出谱、空间重建和均值读者|
|operator30|operator30.py|真实三场混合层，六种安排，原用户 xy|
|boundary|boundary.py|换用户的切分约定，不换全局问题|
|train|train.py|四端局部输入导数与完整三乘三权重导数|
|project|project.py|横向部分和、归并输入、矩阵字节和建表成本|
|packed|packed.py|显式长度与定长入口，逐块与一次整理|

FFTW 另用支持 MPI 的单精度共享库。若已有兼容安装，可直接将 FFTW_ROOT 指到能找到 include/fftw3-mpi.h 和 lib/libfftw3f_mpi.so 的目录。编译与运行时使用同一份 MPI。下列命令用 GNU 工具和工作区中独立的 MPICH，aarch64 启用 NEON。换其他平台时选择相应向量扩展。

```bash
export FFTW_ROOT="$PWD/work/fftw"
(
set -eu
export PATH="$PWD/work/host/bin:$PATH" MPICC="$PWD/work/host/bin/mpicc"
cd work
curl -fSL https://www.fftw.org/fftw-3.3.11.tar.gz -o fftw-3.3.11.tar.gz

tar -xzf fftw-3.3.11.tar.gz
mkdir build-fftw
cd build-fftw
../fftw-3.3.11/configure --prefix="$FFTW_ROOT" --enable-float --enable-neon --enable-mpi --enable-shared --disable-static --disable-fortran --disable-doc
make -j4
make install
)
env -u PYTHONPATH "$p" lab/run.py work/lib --fftw --only fftw
```

程序会编译 slabs.c。查看 fftw-work/events.txt 与 plan-4-6-8-1.txt，先从计划树确定所用算法。本实验在 MPI 正向与逆向调用窗口内拦截三种入口，记录每个进程提交给各对端的字节。其他库或静态链接可能绕过这些入口。未观察到调用必须回查实际计划，不能直接声称没有跨端工作。不同机器上的计划可能改变。

JAX 单独建环境。这里使用 jaxDecomp 0.3.5 的 JAX 后端，不需要 NVIDIA HPC SDK。实测主机由源码包构建 Python 扩展，需要 C++17、CMake、Python 开发文件以及构建依赖。

```bash
python3.12 -m venv work/jenv
j="$PWD/work/jenv/bin/python"
env -u PYTHONPATH "$j" -m pip install -r lab/jax.txt
env -u PYTHONPATH "$p" lab/run.py work/mesh --jax "$j" --only jax0 jax1
```

入口为两次独立的单进程执行，分别创建四个逻辑 CPU 设备。打开 jax1-work/fft.txt、bring.txt、resume.txt。先看各自的输出分片，再数集合操作。备好两个可选库后，可把 --fftw 和 --jax "$j" 同时交给普通主机入口，省去 --only 即运行完整十一组。

## 三　四张昇腾卡

本次使用同机 Ascend950DT_9582，物理编号 4 至 7，CANN 9.2.1，torch 2.10.0+cpu，torch_npu 2.10.0.post7，关闭矩阵乘 HF32。换硬件和软件后先核支持面、分派与误差。下面的 python 需要指向已加载设备运行库并可导入 torch_npu 的解释器，p 仍为前述独立主机解释器。有四个可使用的设备时，将 ASCEND_RT_VISIBLE_DEVICES 设为相应的四个物理编号，用逗号分隔。

```bash
export ASCEND_WORK_PATH="$PWD/work/ascend" ASCEND_CACHE_PATH="$PWD/work/cache/ascend"
export ASCEND_PROCESS_LOG_PATH="$PWD/work/logs/ascend" ASCEND_SLOG_PRINT_TO_STDOUT=1
python lab/run.py work/cards --npu --seed 301
python lab/lifetime.py work/sequence 301 4 --npu
```

七组四卡测试每组启动全新进程，单独的 lifetime 再起四端。第一次可用 --only device_semantics。按自己的 CPU 配额为进程保留足够的主机资源。本次主机使用 16–23 号核，设备程序允许 32–111 号核，按进程号交错分配。第二套将 301 换成 302 并使用新目录。种子同时控制合成输入和交错次序。重建新的观察时，先查本机 peer 顺序和计划输入，再比较耗时。

trace30 另起进程做诊断。每端的物理行距与 resize 提醒单独保留，事件窗口另有 HCCL、变换与算子信息。本机在多种 RFFT 长度上发出非空输出改形的弃用提醒，升级时先回归这一点。不要把被提醒的内部尺寸直接写入通信表。采集文件读取后保留原始 trace_view.json 和 kernel_details.csv，复核时要查摘要。

`world.clocks` 的 samples 以微秒记主机返回与同步完成。first 是本轮实验中这个候选首次调用，不保证通信域和库从零开始创建。用时比较先同轮取四端最慢，再按相同轮号做差。peak 给出 PyTorch 分配器上相对起点的峰值、持有结果、释放结果后的增量。已备增益、投影矩阵等常驻对象另记，未覆盖运行库所有内部空间。lifetime 单独测试在序列开头建一次投影表并返回每一次的结果。普通主机也可用同一脚本去掉 --npu 跑功能对照，章节正式序列数据只取四卡。

## 四　给自己的选择设一条拒绝条件

用 `env -u PYTHONPATH "$p" lab/verdict.py` 重算书中对照。传自己的两份同题记录时，先查候选的运行条件、提供的结果和峰值是怎样计入的。screen 仅用于实测形状的额外容量和同轮胜负筛选，不会替用户推算没测的请求。

最后再回到标记 23。若两边认不准它该落在哪个地址，再快的提交也不能签收。

## 用两轮新测量评审

本章的候选选择程序按相同逻辑名读取两轮数据。将两次独立实验的输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-device-boundary-json"></a>`device_boundary.json` | [boundary.py](boundary.py) |
| <a id="data-device-operator30-json"></a>`device_operator30.json` | [operator30.py](operator30.py) |
| <a id="data-device-packed-json"></a>`device_packed.json` | [packed.py](packed.py) |
| <a id="data-device-project-json"></a>`device_project.json` | [project.py](project.py) |
| <a id="data-device-semantics-json"></a>`device_semantics.json` | [semantics.py](semantics.py) |
| <a id="data-device-train-json"></a>`device_train.json` | [train.py](train.py) |
| <a id="data-exchange-json"></a>`exchange.json` | [exchange.py](exchange.py) |
| <a id="data-fftw-json"></a>`fftw.json` | [library.py](library.py)、[run.py](run.py) |
| <a id="data-jax0-json"></a>`jax0.json` | [run.py](run.py) |
| <a id="data-jax1-json"></a>`jax1.json` | [run.py](run.py) |
| <a id="data-layout-json"></a>`layout.json` | [layout.py](layout.py) |
| <a id="data-lifetime-json"></a>`lifetime.json` | [lifetime.py](lifetime.py) |
| <a id="data-project-json"></a>`project.json` | [project.py](project.py) |
| <a id="data-semantics-json"></a>`semantics.json` | [semantics.py](semantics.py) |
| <a id="data-trace30-json"></a>`trace30.json` | [trace30.py](trace30.py) |
