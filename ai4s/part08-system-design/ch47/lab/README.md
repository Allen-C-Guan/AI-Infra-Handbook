# 第 47 章　独立运行与复查

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch47/` 目录执行。使用新目录保存输出，保留 Python 断言。

在本章目录的 Linux 终端执行。主机测试包含四个子进程的有意退出，只在新建目录里写数据库。命令要求 Python 3.12、PyTorch 2.10、NumPy 1.26.4，可用的 C++ 编译器、OpenMP、线程与本地文件锁。实测为 AArch64，普通读者不必先安装 torch_npu。保留断言，不要使用 Python 的优化模式。

## 从独立目录开始

```bash
set -eu
mkdir work
export TMPDIR="$PWD/work" XDG_CACHE_HOME="$PWD/work/cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset PYTHONPATH
python3.12 -m venv work/env
p="$PWD/work/env/bin/python"
"$p" -m pip install -r lab/requirements.txt
"$p" lab/run.py work/host --seed 474
```

已有固定依赖可直接设置 p 为绝对路径。程序会新建目录，在其下生成独立编译缓存。重跑时给新的目录，不覆盖旧文件。若子进程被系统禁止创建，明确记录本机无法做强退重启，不把测量记录当成本地实测。

轮次号从 0 起，观察帧号从 1 起。known 用固定种子 391，mixed、ones、steady 和探索性 ragged 用命令指定的基础种子。清单与扰动在每个文件的 requests 中。文件顶层 seed 是计时洗牌用的种子。以混合流为例，请求种子为 471 时，计时种子是 571。参考数值有 oracle 和 serial。initial、traces、warm 与 rows 分别用于检查首次、详细经历、热身、正式试验。只有 rows 用于主计时。固化顺序中各流量共用一个已启动的执行者。每组的第一个调用不能一概解读成冷启动。

## 独立诊断

```bash
"$p" lab/probes/alternatives.py work/variants
"$p" lab/probes/factorial.py work/factorial
```

第一个程序试三种调度变化及所有请求同时到达，第二个将固定批也接入相同快速路径。每个程序独立启动，一次进程内重放种子 471、472、473，各自另存三份。主试验与这两份探索分开存放。

## 可选的单卡测量

另开已经激活匹配设备环境的终端，回到本章目录。DEVICE_PYTHON 指向安装 torch_npu 的解释器，ASCEND_RT_VISIBLE_DEVICES 指定一块独占的空闲 950DT 的物理编号。按本机环境加载 CANN 开发工具。实测 PyTorch 2.10.0、torch_npu 2.10.0.post7、CANN 9.2.1。单卡进程需要看到且只看到这一块设备。未验证其他版本或芯片。

```bash
set -eu
: "${DEVICE_PYTHON:?}" "${ASCEND_RT_VISIBLE_DEVICES:?}"
export ASCEND_RT_VISIBLE_DEVICES TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/work" XDG_CACHE_HOME="$PWD/work/cache"
"$DEVICE_PYTHON" lab/run.py work/card --seed 474 --npu
"$DEVICE_PYTHON" lab/probes/alternatives.py work/variants-card --npu
"$DEVICE_PYTHON" lab/probes/factorial.py work/factorial-card --npu
"$DEVICE_PYTHON" lab/probes/activity.py work/window
"$DEVICE_PYTHON" lab/probes/tasks.py work/window work/window/tasks.json
```

另查 work/window 下的 events 和 tasks，按同次的流号和任务号关联。设备任务的数量、名称、时间和早期完成与否都可能因版本和现场负载而变化。不要将不同窗口的流编号强行配对。仅固定封存窗口要求章内逐条计数可复算。

## 对照本次输出

first、second、recheck 对应三轮正式新进程。h- 为主机，d- 为单卡。主试验配置锁定顶层代码，生成文本供阅读。附加试验记录自己的脚本摘要。日志中的接收是本机独立表，文件库只用于主机强退、跨委托求值。主窗口没有跨机器网络、真实业务气象数据、全程反向或线上持久化。带故障的记录不混入无故障耗时。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-alternatives-json"></a>`d-alternatives.json` | [alternatives.py](probes/alternatives.py) |
| <a id="data-d-factorial-json"></a>`d-factorial.json` | [factorial.py](probes/factorial.py) |
| <a id="data-d-faults-json"></a>`d-faults.json` | [run.py](run.py) |
| <a id="data-d-mixed-json"></a>`d-mixed.json` | [run.py](run.py) |
| <a id="data-d-ones-json"></a>`d-ones.json` | [run.py](run.py) |
| <a id="data-d-ragged-json"></a>`d-ragged.json` | [run.py](run.py) |
| <a id="data-events-json"></a>`events.json` | [run.py](run.py) |
| <a id="data-generated-txt"></a>`generated.txt` | [run.py](run.py) |
| <a id="data-h-faults-json"></a>`h-faults.json` | [run.py](run.py) |
| <a id="data-h-known-json"></a>`h-known.json` | [run.py](run.py) |
| <a id="data-h-recovery-json"></a>`h-recovery.json` | [run.py](run.py) |
| <a id="data-tasks-json"></a>`tasks.json` | [tasks.py](probes/tasks.py) |
