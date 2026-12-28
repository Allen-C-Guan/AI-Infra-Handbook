# 第 40 章实验手册　从同一份到达表重放三个调度器

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch40/` 目录执行。使用新目录保存输出，保留 Python 断言。

从仓库中的 ch40 启动。正文的 first、second、recheck 对应种子 401、402、403。h- 是主机，d- 是单卡。相对时间都从各自作业的起点计算。新实验把文件直接写到新目录，不带 h- 或 d-。

## 一　只查哪一轮选了谁

用 Linux 和 Python 3.12。保留断言。第一遍不需要张量库。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 lab/cases.py work/queue.json
```

[cases.py](cases.py) 逐份运行 [dispatch.py](dispatch.py) 的三条路径。查看 traces.nine 与 other_due，先找最后一员，再取整项截止。two 是混合到达，single、three、four 改行数上限。volume 把每次批长假设为 1 加包含填充的求值数，专门反驳一格恒定时间，没有按设备拟合。less 降低位置额度。short、reverse 改哪一行先结束。steady 给所有成员相同规格。shape 和 padded 看四轮形状。ten 与 unfair 查看连续的短工作。curves 每行是短任务数、等待阈值、长任务结束、最长连续等待、被抢占次数、整份清单按期数。

原件里 source 是完整输入，users 包括拒绝。rows 为成员，history 逐步记录服务开始、结束、批内行号、此前等待。batches 按实际发出顺序列出成员与帧号。空行用 null。displaced 只计上批仍未结束而本批未入选的成员。moves 比较同一成员相邻两次获选时的行号。

## 二　在普通主机上独立验证

首次安装需要软件包源。每次用新的输出目录。CPU 安装运行 Dynamo 计数试验。

```bash
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 404
```

[run.py](run.py) 固定源程序与环境。通过条件包括不使用未来工作、每次选到合法的候选、预算不越界、帧完整、结果与独立参照一致、可从每位成员的各段时间恢复用户报告。当前作业不采用控制台输出顺序判定先后。

[真实张量实验](field.py) 分成三层，逐层看结果。

1. fields.json 用每位置 8 列执行所有离散计划。按成员、帧记录输出摘要和每个位置的第一列。完整比较包含无效位置的零值。short.bad 与 reverse.bad 中的 mask、scale、draw 是故意注入的错误。错误表只列出出现差异的地址。查看 K1/2 时应当连同单行位置差的方向一起计算。
2. fixed.json 用 512 列重走给定批计划，忽略到达间隔。首次调用另记，两轮预热，十五轮交错。samples 的每行依次是主机发完、同步完成（微秒）、相对起点的新增活跃分配峰值字节（CPU 为空）。probes 另做同步观察，依次是准备、执行、写回三段的微秒数，目标地址，以及每行的宽度、尺度和驱动。不能把三段相加代替正式记录。
3. wall250 和 wall1000 的一个输入单位分别是 250 与 1000 微秒，文件中的时刻和分段一律为纳秒。每种策略首次运行另存，预热二轮，再交错九轮。每次选取都依据实际单调时钟，外部输入与记录空间预先准备，逐批同步后输出在设备内存可读。不计网络、磁盘和下游汇总。batches 中 probe 的两项分别是选批时刻、主机发完时刻。elapsed 是最后结果可见，closed 还含末次更新统计。重新运行不要要求真实时间完全相等。

另见 [compile40.py](compile40.py)。用 CPU 固定一个只含减半与相加的简单执行体，交图后直接返回 gm.forward。每位置 128 列。真实重排、正确性与交图计数是分开的试验。

## 三　可选的昇腾单卡复验

作者使用 Ascend950DT_9582，PyTorch 2.10.0、torch_npu 2.10.0.post7、NumPy 1.26.4 和配套设备环境。DEVICE_PYTHON 为匹配的设备解释器绝对路径。ASSIGNED_NPU 填一张已分配且空闲的物理卡号，按现场要求另核驱动、CANN、主机线程亲和性和缓存位置。设备路径不需要另一次 CPU 编译计数。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one idle card}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 404 --npu

cmp work/new/fields.json work/card/fields.json
```

设备的第一份输出和全部输出都定义在独立结果区可用时。每轮序列结束才拿回数值复查。固定可重放计划和真实选择都由程序逐地址核对。线上如果承诺主机回复、文件落盘或多个模型实例，还要接上那些路径，重新核定交付时刻。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-fields-json"></a>`d-fields.json` | [run.py](run.py) |
| <a id="data-d-fixed-json"></a>`d-fixed.json` | [run.py](run.py) |
| <a id="data-d-wall250-json"></a>`d-wall250.json` | [run.py](run.py) |
| <a id="data-h-compile-json"></a>`h-compile.json` | [run.py](run.py) |
| <a id="data-h-queue-json"></a>`h-queue.json` | [run.py](run.py) |
