# 第 26 章实验手册　复核一次接收点归并

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch26/` 目录执行。使用新目录保存输出，保留 Python 断言。

先选一个你愿意为之签字的请求。已经排好 140 条消息的 37 列小图，要交一张八行结果表，还是还要交一张原序的消息梯度？把这句话写在笔记上。接下来每跑一组程序，都要能指出它能为其中哪一个词提供证据。

## 从哪里开始

 ch26 是所有命令的工作目录。保留完整的 lab 目录。Linux，Python 3.12。使用没有空格的路径，输出名必须尚不存在，父目录需存在。全过程保留 Python 断言。可以先在本章目录下给缓存和日志各留位置。机器上已有工具链时，另保留其库搜索路径。

```bash
mkdir -p local_work/{home,tmp,cache,logs}
export HOME="$PWD/local_work/home" TMPDIR="$PWD/local_work/tmp"
export TEMP="$TMPDIR" TMP="$TMPDIR" XDG_CACHE_HOME="$PWD/local_work/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/py"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### 只有主机，先做独立验算

在可取得对应 CPU 轮包的环境中执行。requirements.txt 仅列普通主机依赖。运行进程会按可用 CPU 集合选择一核。

```bash
python3.12 -m venv local_work/reader
p="$PWD/local_work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py basic
env -u PYTHONPATH "$p" lab/verify.py basic > local_work/logs/basic.txt
```

先看 basic/schedule.json 里的 plans.skew，再对照 plan.py。第 5 行的 97 条消息在哪四个半开区间？哪一个块会把最后一份写进临时表？分别对开轮换与不开轮换画第二轮。host_exam 用第 10 章保存的 fixtures10.json 查 CPU 注册、非法输入、一阶、二阶与数值导数。host 做普通库对照。有两轮设备测量后，再用 choice 比较候选。

### 有工具链，先查地址和构建

以下用带有 torch_npu 的 Python，另开与上面 CPU 虚拟环境分离的会话，沿用工作目录与缓存设置。实测 aarch64、Python 3.12.13、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、CANN Toolkit 及算子包 9.2.1、驱动 25.1.rc3.2。按安装环境加载 CANN，让 ASCEND_HOME_PATH 指向 Toolkit，确保 bisheng、CMake、g++、Python 开发头文件、tikicpulib、两种调试目标、PyTorch 与扩展的头文件和动态库可用。具体工具版本与文件摘要在 first/inventory.json。目录结构和 ABI 都是实验条件。

```bash
python lab/run.py built --build
"$p" lab/verify.py built > local_work/logs/built.txt
```

这里及以下用 p 指向前面的 CPU 解释器，另开会话时先重新设置 p。若开发会话有自己设置的 PYTHONPATH，使用 `env -u PYTHONPATH "$p"` 执行 lab/verify.py。build.sh 构建两份 CPU 调试程序和两种 dav 目标设备库，twins.py 按输入和模式分进程调试。fan.sh 另行编译倍增反向，最后还会链接 fan_bridge.so，因此 --build 也需要框架扩展的开发文件。若只有 SDK，可先单独做主程序的构建。

```bash
bash lab/build.sh only_main
```

看 built/twins.json 中每种目标的 33 条记录和 built/fan_compile.log。把 MATCH 的末项拆成五组双端保护，结合逐地址计算。保护区主要检查写坏，不能单凭哨兵未动证明所有读合法。CPU 调试目标 Ascend910B1、Ascend950PR_9599 与设备对象 dav-2201、dav-3510 分列。两项构建都不能代替真机。

### 有已分配的 950DT，先追调用，再比较时间

限本次开发环境兼容的单卡，先用作业系统确认归属与空闲状态，令 ASCEND_RT_VISIBLE_DEVICES 为分配给自己的一个物理编号。程序在这张卡上使用进程内的 0 号设备，校验设备名并关闭矩阵 HF32。设备试验需要可用的运行库、随包 TorchAir、性能分析组件与采集权限。不要把其他架构的共享库改名装入。使用单独新目录，每组一个进程。下面选择分步执行。

```bash
python lab/run.py check --npu --only inventory direct board_exam board
export BIN="$PWD/check/binary"
python lab/run.py ordinary --npu --binary "$BIN" --only trials reverse accuracy
python lab/run.py counters --npu --binary "$BIN" --only metrics
python lab/run.py handoff --npu --binary "$BIN" --only streams retire replay
python lab/run.py delivery --npu --binary "$BIN" --only arrival step
python lab/run.py ge --npu --binary "$BIN" --only graphs inside ge_call
for d in check ordinary counters handoff delivery ge
do
  env -u PYTHONPATH "$p" lab/verify.py "$d" > "local_work/logs/$d.txt" || exit 1
done
```

第一步自动重新构建并增加完整的 C++ 桥和图桥。--binary 只复用自己同环境刚刚构建的完整目录，不要传 only_main 或 built/binary。出现错误先看相应组名的 .log 和 -detail 目录，留下原始信息。实际故障后先确认设备状态，不能直接把出错的一批再走一遍后备实现。

|要裁定的问题|在哪儿取证|容易认错的东西|
|---|---|---|
|设备真正算了什么|direct 的九十九个直接用例，board_exam 的登记与梯度，board 的窗口和回退日志|PrivateUse1 有登记与某次任务真正执行|
|两槽为何有用|先看 trials 无采集的完成时间，再用 metrics 查发射任务|把采集下的单核时间填回请求表|
|反向值得重写吗|reverse 里同包装的 line 与 fan，step 里两轮更新|把 registered 和 line 的全部差异归给设备|
|谁还在读|streams 有序地读到旧值，retire 检查未完成的读者，replay 比较地址和摘要|地址没有被释放与旧答案仍然有效|
|输入到底有哪些|arrival 里的 resident、host、permuted，accuracy 的异常和舍入|不同位置表只因段长相同就复用|
|图引擎有没有交付|graphs、inside、ge_call 的转换结果、流、容量诊断和逐次答案|看到自定义节点就签收通用训练|

metrics.py 会调用 msprof 分开采 PipeUtilization 和 Memory，各有 168 个调用组、189 个设备任务，包含第零轮。切分方案每次对应两个任务。保留程序、解释器和输出目录不含空格。硬件计数器、运行窗口与未采集的时钟请分列。graphs 的 raw 和 inside 保留了本版本的预期失败，诊断摘要另见 first/external.txt 与 first/capacity.txt。若新版本没有复现，保留新日志和源码版本，独立验证真实输出、梯度与任务，再解释差异。

### 把另一个实现也请上来

vendor.sh 需要能拉取 GitCode、可构建指定版 ops-gnn 的环境。先读脚本，确认依赖可在本机解析。它下载固定提交，仅用于此项复验。已有相同构建可直接指向其仓库根。检查 python/ops_gnn/950/_pybind.so 与依赖。使用以下分步命令，或直接选后面的整套命令。

```bash
bash lab/vendor.sh scratch
python lab/run.py rival --npu --binary "$BIN" --gnn "$PWD/scratch/gnn" --only industry
env -u PYTHONPATH "$p" lab/verify.py rival > local_work/logs/rival.txt
```

一次性从头运行设备组可用下列命令。包含 twins 和 17 个板上组，另四项纯主机组仍按手册开头运行。不传 --gnn 会跳过 industry。--seed 262 用于第二套，默认 261。计时不要求重复到同一微秒，也不要求新环境给出相同胜负。

```bash
python lab/run.py complete --npu --gnn "$PWD/scratch/gnn" --seed 262
env -u PYTHONPATH "$p" lab/verify.py complete > local_work/logs/complete.txt
```

## 合上实验记录

从 trials 和 industry 各取 skew_2048。先核输入摘要相同，再取每轮第二列完成时间做同轮差。将两套的胜负与 step 比较。若要把程序交给下一位同事，至少附上输入条件、真实执行路径、正确性反例、计时终点与一条可以推翻建议的新试验。新试验若改变了意见，在结论旁写清哪个假设失效了。

## 用两轮新测量评审

`choice` 需要两份 `trials.json`。将两次使用不同种子、相同设备与软件版本的独立实验输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。具备这些输入后，把主机命令中的输出目录换成一个新名字再运行，程序会自动加入设备结果比较。只有 CPU 时先完成主机部分。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-accuracy-json"></a>`accuracy.json` | [accuracy.py](accuracy.py) |
| <a id="data-arrival-json"></a>`arrival.json` | [arrival.py](arrival.py) |
| <a id="data-board-json"></a>`board.json` | [baseline.py](baseline.py) |
| <a id="data-board-exam-json"></a>`board_exam.json` | [exam.py](exam.py) |
| <a id="data-capacity-txt"></a>`capacity.txt` | [run.py](run.py) |
| <a id="data-direct-json"></a>`direct.json` | [direct.py](direct.py) |
| <a id="data-external-txt"></a>`external.txt` | [run.py](run.py) |
| <a id="data-fallback-txt"></a>`fallback.txt` | [baseline.py](baseline.py) |
| <a id="data-graphs-json"></a>`graphs.json` | [graphs.py](graphs.py) |
| <a id="data-host-exam-json"></a>`host_exam.json` | [exam.py](exam.py) |
| <a id="data-industry-json"></a>`industry.json` | [industry.py](industry.py) |
| <a id="data-inside-json"></a>`inside.json` | [inside.py](inside.py) |
| <a id="data-inventory-json"></a>`inventory.json` | [inventory.py](inventory.py) |
| <a id="data-metrics-json"></a>`metrics.json` | [metrics.py](metrics.py) |
| <a id="data-reverse-json"></a>`reverse.json` | [fan.py](fan.py) |
| <a id="data-step-json"></a>`step.json` | [step.py](step.py) |
| <a id="data-streams-json"></a>`streams.json` | [streams.py](streams.py) |
| <a id="data-trials-json"></a>`trials.json` | [trials.py](trials.py) |
