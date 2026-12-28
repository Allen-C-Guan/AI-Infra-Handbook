# 第 43 章　独立重放与故障实验

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch43/` 目录执行。使用新目录保存输出，保留 Python 断言。

建议使用隔离的 Linux Python 3.12 环境，保留所有断言。脚本不请求模型权重，不接真实服务。模拟退出只发生在这里新启动的主机子进程，不能指向正在使用的状态目录。所有新产物使用新路径。

## 主机

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 434
env -u PYTHONPATH "$p" lab/verify.py work/new
env -u PYTHONPATH "$p" lab/probes/repair.py work/compare.json
env -u PYTHONPATH "$p" lab/probes/special.py work/short.json
```

运行 `lab/verify.py` 会复核新目录中的调度、输出摘要和故障恢复顺序。正文 43.18 另有手动截断操作。脚本使用单写者，重启前旧进程必须退出。

## 阅读路径

[protocol](protocol.py) 固定消息和两类摘要。[runtime](runtime.py) 先选再借，再把执行者返回值交给确认点。[control](control.py) 的 choose 和 Storage 分别负责组批与状态事务。[resources](resources.py) 分开持有计划和行，[ports](ports.py) 持有真正的设备工作区。先运行 [run](run.py) 再改故障。主机事件戳封装为顺序完成或明确的模拟完成，不能用作设备测量。

- cases 固定使用 391，与 [known](known.json) 校验历史和顺序。serial、fixed 和 step 各有九份交付，mixed 多两份，gap 是固定批先结束一行的变式。主机只有 eager，设备另有 graph。choose 里的 tick 从零开始。ack 是在本地记下目标端回复之后。seq 是主机观察序号。
- unsafe 中 probe 由 [faults](faults.py) 构造。alias 刻意换掉第二批输入，不等于标准 B0。rows 与 wide 是选择条件，versions 是实际两次执行。restart 只在 CPU 生成。inside、stored、remote 依次在首个事务中、本地已提交、接收端已写入后退出。脚本先检查退出码，再查运行描述、待发和恢复后的历史。
- [trials](trials.py) 产生 nine 与 one。原件 first、second、recheck 中的 h- 和 d- 分别对应 431、432、433 的主机与单卡。新目录不带前缀。cold 是本次各实现首次调用，order 含三次预热和十七轮采样，samples 只含后十七轮。时间均为微秒。arrivals、acks 从开始计，short 从 B 开放计。select 数组含最后一次空选择。rows 是最高行占用，initial 为本轮开始时活跃设备字节，delta 为相对它的新增峰值，retained 为结束时的增量。
- [repair](probes/repair.py) 只改重新就绪的起算规则，手工闸门控制外部线程。对照[结果](#data-repair-json)。[special](probes/special.py) 另做三组交错比较，数组依次为首份、B 等待、最后一份，前三轮热身，含预排路径。[主机](#data-h-special-json)和[单卡](#data-d-special-json)分开。

## 可选的上游源码复查

取得 [vLLM 固定提交](https://github.com/vllm-project/vllm/tree/07f8c676b25449c1bc2cb95fe4f72ad643074335)和 [SGLang 固定提交](https://github.com/sgl-project/sglang/tree/4852556f65cdb6575aa189a7310d4601d8fdb243)中的 vllm/v1/engine/core.py 和 python/sglang/srt/managers/scheduler.py，保留路径。两个变量分别设为对应源码树根目录。脚本先核对源码文件字节，再给指定方法提供最小替身。

```bash
"$p" lab/probes/scheduling.py "$VLLM_ROOT" "$SGLANG_ROOT" work/control.json
```

## 可选的昇腾单卡

作者设备 Ascend950DT_9582，CANN 9.2.1，torch_npu 2.10.0.post7，PyTorch 2.10.0，NumPy 1.26.4。使用与设备匹配的解释器和运行库，确认日志、缓存、设备与 Profiler 的使用安排。先用一张已分配、空闲的物理卡，不能和其他作业混跑。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one assigned card}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 434 --npu
env -u PYTHONPATH "$p" lab/verify.py work/new work/card
"$DEVICE_PYTHON" lab/probes/special.py work/device-order.json --npu
"$DEVICE_PYTHON" lab/probes/activity.py work/profile
"$DEVICE_PYTHON" lab/probes/equal.py work/equal
```

后两条还需要允许采集与解析的设备环境。[activity](probes/activity.py) 先在独立窗口采集普通和图两条路径，[equal](probes/equal.py) 另做三路交错计时，再采普通工作区复用的窗口。比较 [d-profile](#data-d-profile-json)、[d-equal](#data-d-equal-json) 与 [d-kept](#data-d-kept-json)。任务行从左到右为类型、相对首任务开始的微秒、持续微秒和 Profiler 流号。计数只针对本次 kernel_details.csv，其他软件版本可能会改变边界和名称。不要要求首次查询一定抓住未完成事件，也不要用采集时长替代无采集的交付计时。

## 对照正文的命名

例如 `python lab/verify.py work/new` 直接读取新目录。正文对照多次运行时用 `h-` 和 `d-` 区分主机与设备。在本章目录执行 `python ../../guide/lab/collect.py work/first h-=work/new`，即可用 `work/first/h-cases.json` 重读主机轨迹。设备目录对应 `d-=work/card`。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-cases-json"></a>`d-cases.json` | [run.py](run.py) |
| <a id="data-d-config-json"></a>`d-config.json` | [run.py](run.py) |
| <a id="data-d-equal-json"></a>`d-equal.json` | [equal.py](probes/equal.py) |
| <a id="data-d-kept-json"></a>`d-kept.json` | [run.py](run.py) |
| <a id="data-d-nine-json"></a>`d-nine.json` | [trials.py](trials.py) |
| <a id="data-d-one-json"></a>`d-one.json` | [trials.py](trials.py) |
| <a id="data-d-profile-json"></a>`d-profile.json` | [activity.py](probes/activity.py) |
| <a id="data-d-special-json"></a>`d-special.json` | [special.py](probes/special.py) |
| <a id="data-d-unsafe-json"></a>`d-unsafe.json` | [faults.py](faults.py) |
| <a id="data-h-cases-json"></a>`h-cases.json` | [run.py](run.py) |
| <a id="data-h-config-json"></a>`h-config.json` | [run.py](run.py) |
| <a id="data-h-nine-json"></a>`h-nine.json` | [trials.py](trials.py) |
| <a id="data-h-restart-json"></a>`h-restart.json` | [faults.py](faults.py) |
| <a id="data-h-special-json"></a>`h-special.json` | [special.py](probes/special.py) |
| <a id="data-h-unsafe-json"></a>`h-unsafe.json` | [faults.py](faults.py) |
| <a id="data-methods-json"></a>`methods.json` | [scheduling.py](probes/scheduling.py) |
| <a id="data-repair-json"></a>`repair.json` | [repair.py](probes/repair.py) |
