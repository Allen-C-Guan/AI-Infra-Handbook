# 第 44 章　独立复验三份申请

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch44/` 目录执行。使用新目录保存输出，保留 Python 断言。

Linux、Python 3.12，保留断言。无需输入真实科学数据。所有实验使用未创建的结果目录。

## 第一轮只用标准库

默认输出包含时间窗、阈值和成本估算，`observations` 为空。只有准备好第 17、26、41 章的跨章数据和本章的两次设备采集，才运行下方的 extract.py 和实测重放。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 lab/review.py >work/check.json

python3.12 lab/review.py --stable 20 --volume 2600000000 --slots 2
```

[重放器](review.py)默认计算给定的成本与时间窗。有跨章输入和本章两轮设备输出时才加入[实测片段](#data-packet-json)。observations 中 main 与 other 是矩阵减 page，split 是整行减拆分，projection 是推理原图减改图，gradient 是训练原图减改图。每组依次给出对数、中位差微秒和正差对数。cache 是大输入同一后缀的重建减去双版本缓存，按后缀、中位差和正差轮数保存。另两组 profiles 是规划输入，不代表生产日志。stable 表示稳定服务百分比，第二组自动取补数，slots 取 1 或 2。词义相同的观察样本要按同一轮号取数。

若已按实验指南整理第 17、26、41 章各两轮输出，可以核对[提取过程](extract.py)。

```bash
python3.12 lab/extract.py ../.. work/packet.json
```

复算 observations 还要把两次本章单卡运行的 `geometry.json` 与 `events.json` 分别整理为 `work/first/d-geometry.json`、`work/first/d-events.json` 和对应的 second 文件。第 26 章另保留设备回退警告为 `fallback.txt`。准备齐全后重新运行 `review.py`。

## 主机重新构建每步状态

```bash
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 444
```

[geometry.py](geometry.py) 的 history 保留第一组三个点在第 0 列上的状态、所有列的摘要与最大差。profiles 是另一轮无逐步取回的计时。单次内容按主机提交、等到完成、构建次数、新增活跃分配峰值排列，时间微秒、字节按 B。每个实现有单独首次，三轮预热后打乱十五次。fixed 作为序列名表示第 5 步改变一次坐标、第 10 步恢复，作为方法后缀表示直接乘以一半再加。version 只处理两种已知坐标版本，尚未实现任意版本的容量上限。新报告不用 h- 或 d- 前缀。

作者三轮的主机与单卡记录分别在 first、second、recheck。每次只改变执行顺序的种子，坐标和目标相同。

## 可选的 PhysicsNeMo 真实边块

准备单独 CPU 模型环境。除 [full.txt](full.txt) 外，torch-scatter 按 torch ABI 编译，需要本机 C++ 编译器、开发头文件与匹配的构建工具。模型与 torch-geometric 版本见 [switch.json](#data-switch-json)。可用已安装的兼容环境操作。

```bash
python3.12 -m venv work/mesh
m="$PWD/work/mesh/bin/python"
env -u PYTHONPATH "$m" -m pip install wheel setuptools -r lab/full.txt
env -u PYTHONPATH MAX_JOBS=2 CFLAGS="-O1 -g0" CXXFLAGS="-O1 -g0" FORCE_ONLY_CPU=1 "$m" -m pip install --no-build-isolation torch-scatter==2.1.2
env -u PYTHONPATH "$m" lab/switch.py work/switch.json
```

查看 [switch.py](switch.py)。比较子模块类名、残差前后值、返回梯度和参数键。PyTorch 本地轮包版本后缀可能不同，原件中保留了实际安装文件摘要。完整模型四步与训练数据来自证据包，边块入口不重新执行那套整网。

## 可选的昇腾单卡

在有匹配运行库、权限和一张分配给自己的空闲设备时进行。作者配置为 Ascend950DT_9582，torch_npu 2.10.0.post7、PyTorch 2.10.0、CANN 9.2.1。为环境配置设备缓存和日志位置，使用独立解释器。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one assigned card}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 444 --npu
```

[设备程序](fork.py)只在指定卡上运行。events 为两个宽度。每支三列依次为开始、持续、结束，单位微秒。joined 是设备端公共起点到终点，submit 与 wall 是主机读数。每组首次调用之后预热三轮，交错十九轮。两支共用起点与终点，但是各自开始由实际执行决定。检查当前版本的事件计时可用性，不能用主机串行代替。不要把这里的单机数据套用到客户时间线上。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-events-json"></a>`d-events.json` | [review.py](review.py) |
| <a id="data-d-geometry-json"></a>`d-geometry.json` | [geometry.py](geometry.py) |
| <a id="data-h-geometry-json"></a>`h-geometry.json` | [geometry.py](geometry.py) |
| <a id="data-packet-json"></a>`work/packet.json` | [review.py](review.py) |
| <a id="data-review-json"></a>`review.json` | [review.py](review.py) |
| <a id="data-switch-json"></a>`switch.json` | [switch.py](switch.py) |
