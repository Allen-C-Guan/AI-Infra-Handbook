# 第 41 章实验手册　从错误命中到可回收的对象

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch41/` 目录执行。使用新目录保存输出，保留 Python 断言。

全部用本地合成数组。主机只依赖 Python 标准库的部分可以先做，其余按需安装。保留断言，每次用新的输出目录。

## 一　先读原件，运行受控交错

Linux 和 Python 3.12。输出路径与临时缓存集中在工作目录。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 lab/races.py work/concurrent.json
```

在 [races.py](races.py) 中，先让首位构造者写首字节，再让另一个真实线程等待同键。等待者实际登记后，才注入取消、失败或换代。成功者最后写末字节 9，新版本另用字节 78。重复八次，逐项要求相同的约定结果。不要拿人为制造的等待估计吞吐。

[对象池](pool.py) 的 view 中，entries 各行依次为代次、键、状态、持有数、等待数、未结束读事件数、内容额度与在建临时额度。查看 pressure 的第 2、3、4 个时刻，再查 concurrent.rotate 的 middle 和 final。只有调用者保证不在归还后再读、正确登记所有最后读者并提供可信版本，额度才有意义。对象池未追踪调用者私自保留的别名。

## 二　主机与设备运行同一数据契约

```bash
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/fresh --seed 414
```

[identity.py](identity.py) 负责三点、换一项、未知版本、邻居覆盖和两次反向。只在这里把小编码表回到主机，按三行逐项观察。neighbors 的编号从零开始，依次对应正文的 A、B、C。反向对照用同一乘法，再用新的可导输入重算。

[cost.py](cost.py) 里每次计时从空池开始。direct 每次重算，one 与 two 分别一项与两项，scan 再核内容，stage 多做一个副本，hold 在当前请求内对同键持续持有。所有方案交付十二个独立张量，留到末尾核验。每组单列首次调用，每轮交错，预热两轮、正式十三轮。输入与权重在执行前就绪。

samples 每行的前两项是主机发完与全部完成的微秒数，后面是新增峰值字节、实际构造数、因额度阻塞或换一批持有者导致的显式等待次数、额外处理的字节。主机不记录设备活跃峰值。额外处理包括每次扫描的输入或额外克隆的表。weight 与 input 的原始分配不在这里。detail 是另一次分段观察，含总记录、十二个步骤和最后的对象池账。各步依次为对象代号、新构造数、键准备时间、取表时间、消费与归还时间和此时池内的收费字节。分段计时带同步，不可追加到正式时间。

first、second、recheck 分别为 411、412、413，h- 与 d- 区分主机和设备。新作业不加前缀。并发事件的早期状态与绝对时间无需在另一环境重现。

## 三　可选的设备路径

作者使用 Ascend950DT_9582、PyTorch 2.10.0 和 torch_npu 2.10.0.post7，另需匹配的 CANN 与驱动。使用一个私有进程，DEVICE_PYTHON 为设备解释器绝对路径，ASSIGNED_NPU 为获分配且空闲的一张物理卡号。设备程序先等待已有工作，清理这个新进程内的 FFT 计划缓存，实验结束后再次同步、清理并恢复容量。不要在现有服务进程里直接调用。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one idle device}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 414 --npu
```

fft.json 的 rows 是操作、执行前后条目数、行数、长度、归一化、第一行零频实部与相对主机双精度参照的最大绝对差。条目数没有提供命中的逐次内部记录。设备成本测量有真实读事件。串行 hold 的收益不能代表跨请求争用。

## 四　可选的原始 C++ 查找函数

另需 g++ 支持 C++17。取[指定版本](../references.md) op-plugin，将 OP_ROOT 设为仓库根。只需要三份固定源文件，按 [observed.json](#data-observed-json) 核摘要。[probe.py](probe.py) 将原键、类声明和普通分支查找方法与编号工厂组装在独立工作目录中，保留生成的源文件与可执行程序。先查原件与脚本，再运行以下命令。

```bash
python3.12 lab/probe.py "$OP_ROOT" work/plan
```

A、B、C 的长度分别为 512、513、480。D、E、F 相对 A 分别只改变方向、模式和类型。字母只控制本例的参数，未请求真实变换。读每个返回的序号，再与已执行的创建次数相互核对。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-cost-json"></a>`d-cost.json` | [cost.py](cost.py) |
| <a id="data-d-fft-json"></a>`d-fft.json` | [run.py](run.py) |
| <a id="data-d-identity-json"></a>`d-identity.json` | [identity.py](identity.py) |
| <a id="data-h-cost-json"></a>`h-cost.json` | [cost.py](cost.py) |
| <a id="data-h-identity-json"></a>`h-identity.json` | [identity.py](identity.py) |
| <a id="data-h-races-json"></a>`h-races.json` | [races.py](races.py) |
| <a id="data-observed-json"></a>`observed.json` | [probe.py](probe.py) |
