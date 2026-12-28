# 第 42 章实验手册　让服务声明能交出哪一份导数

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch42/` 目录执行。使用新目录保存输出，保留 Python 断言。

小例只用成对标量和一维衰减。没有设备可先阅读 first、second、recheck 中的原件，分别对应 421、422、423。h- 为主机，d- 为单卡。新作业的文件直接写在新目录下，不带这些前缀。

## 一　普通主机

需要 Linux、Python 3.12、venv 和可用的软件包源。保留断言，所有新输出用新路径。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 424
```

[service.py](service.py) 在两点上检查三条执行路径。routes 中 modes 每行是训练标志、权重梯度、线程梯度、推理模式、位置是否为推理张量、能量、结果是否要求梯度和反向节点名。cases 是完整、力当常量和每步断开的三种选择。lifetime 用包装对象单独采样，不能代替设备字节计数。

[controller.py](controller.py) 使用一个简化的成对估计。steps 的 rows 从左至右为尝试号、出发版本、时间、值、步长、两份候选、差、状态判定、处理后的版本、时间、值、拟用步长、累计求值数。accepted 留下通过的结果，every 在每次试探都错误地先登记，early 则在拒绝前已经覆盖状态。这三个字段的内容不应混用。

[handoff.py](handoff.py) 在完全有序的试验中借出转置视图、保留副本、再覆盖原存储。cross 中的 calls 记录 Python 输入对象收到的实际调用，在另一台机器或另一种扩展中可能不同。单独的设备入口返回、步幅、共享首地址、写权限、导数与流依赖均需逐项核对。

## 二　可选的真实外部框架

作者在 CPU 环境运行 JAX 0.6.2、Diffrax 0.7.0、torchdiffeq 0.2.5 和 PyTorch 2.10.0。第一次编译需要额外时间。JAX 与 PyTorch 的桥只用于指定位置、冻结系数和一阶回传。没有把 JAX 装到设备解释器里。

```bash
env -u PYTHONPATH "$p" -m pip install -r lab/extra.txt
env -u PYTHONPATH JAX_PLATFORMS=cpu "$p" lab/external.py work/solvers.json
```

查看 [external.py](external.py) 和 [原测量](#data-upstream-json)。比较 bridge.grad 和手算权重，再看每份 torch.steps 的 before、after 与 calls 的长度。两步长控制器的接受数相同，不代表内部步长、舍入和最终值逐位一样。脚本独立检查与解析值的距离，并核对同一 torchdiffeq 方法两套输出时刻对应的实际求值。外部数据不能用作 NPU 导数性能报告。

## 三　可选的单张昇腾卡

作者使用 Ascend950DT_9582、PyTorch 2.10.0、torch_npu 2.10.0.post7 和 NumPy 1.26.4。需配套 CANN 与驱动。DEVICE_PYTHON 指设备解释器绝对路径，ASSIGNED_NPU 设为已分配且空闲的单张物理卡。先按现场要求核可见设备、日志、缓存、内存及图捕获条件。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one idle NPU}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 424 --npu
```

[mixed.py](mixed.py) 在 graph 中单独测 32 行只读图，而 mixed 里的七份工作走即时执行。各方案首次独立，再预热两轮，正式十三轮交错。easy 为简单求解，hard 为困难求解，yield 只在第一次拒步后让后续六份工作先完成。每份非求解器申请有 32 对输入，全部按相同起点记时。

mixed 的 events 各行依次为事件来源、此刻的求解器尝试数、已确认版本和距作业开始的微秒数。solver 是求解器本人真正完成，finish 是最后一项之后的结束记录。peak 是相对求解器创建前的活跃分配新增峰值（B），remaining 是独立检查后清除本轮对象并同步时的活跃增量。CPU 不填。不要用两张不同的表各取最快一次拼成一轮。

## 四　可选的设备任务采集

另外有采集许可、空闲环境及 Profiler 解析工具时，才运行这个独立入口。脚本会建立三个目录和一份 events.json。采集与延迟测试分开。

```bash
"$DEVICE_PYTHON" lab/probes/profile_steps.py work/profile
```

[采集入口](probes/profile_steps.py) 各记录一个预热窗口和正式窗口，每个正式窗口包含三次相同的完整求解。保留 kernel_details.csv 摘要、按原始起点平移到零的开始时间、持续时间、类型和流号。时间单位微秒。对应 [作者任务原件](#data-d-profile-json)。在其他后端版本上，不应强制要求与这些即时任务有相同的融合边界。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-cross-json"></a>`d-cross.json` | [run.py](run.py) |
| <a id="data-d-graph-json"></a>`d-graph.json` | [run.py](run.py) |
| <a id="data-d-mixed-json"></a>`d-mixed.json` | [mixed.py](mixed.py) |
| <a id="data-d-profile-json"></a>`d-profile.json` | [run.py](run.py) |
| <a id="data-d-routes-json"></a>`d-routes.json` | [run.py](run.py) |
| <a id="data-d-steps-json"></a>`d-steps.json` | [run.py](run.py) |
| <a id="data-upstream-json"></a>`upstream.json` | [run.py](run.py) |
