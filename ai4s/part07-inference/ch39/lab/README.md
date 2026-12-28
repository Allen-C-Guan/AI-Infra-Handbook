# 第 39 章实验手册　重启一条被换出的轨迹

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch39/` 目录执行。使用新目录保存输出，保留 Python 断言。

在交互版可以直接读原件。从 ch39 执行。所有输出选择新目录。不要带 -O。原型只允许一个协调者，绝不能在另一个实例仍运行时重开同一数据库。

## 一　主机与真实进程退出

Linux、Python 3.12、venv 和本地可写文件系统。输入均为教学数字，不读取任何外部模型或数据库。运行将建若干临时 SQLite 数据库，有三个专为中断而启动的子进程。只对子进程自己的新库注入故障。父进程检查 71、72、73 三个退出码。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 394
```

[run.py](run.py) 记录版本和种子。正文短程序在 ch39 逐个运行。正式记录 391、392、393 依次放在 first、second、recheck。h-、d- 区分主机与设备。新目录里没有前缀。

[story.py](story.py) 的 schedules 写死每轮的两项选择。plain、move、back 为三种合法顺序。slot 故意按槽连续抽样，forget 在 A1 第二帧抹掉辅助量。control.json 每个方案下的 issued 行依次为成员、帧、槽、尝试、两项抽样、候选两项和本轮发送。frames 按接收地址查询，history 包含截至该帧的输入和状态摘要。

[crash.py](crash.py) 的 before、after、ack 在三个边界退出并重开。查 old、resent 和 issued 时不要漏看第一次重算的代次。faults 使用合成事件和一个专门注入错误内容的接收库。它刻意保留一笔未确认冲突。其他成功作业全部九帧可见。

对照 [store.py](store.py) 读库，先在读者环境执行下面的只读查询。两份文件各九行。最后一列只在本地表中代表是否已确认。

```bash
"$p" - <<'PY'
from pathlib import Path
import sqlite3
p = Path("work/new/tests/ack")
for name, table in [("local","pending"), ("remote","received")]:
    url = (p / (name + ".db")).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(url, uri=True)
    rows = con.execute("SELECT * FROM " + table).fetchall()
    print(name, len(rows), [r[:3] for r in rows])
    assert len(rows) == 9
    if name == "local":
        assert all(r[-1] == 1 for r in rows)
    con.close()
PY
```

## 二　可选的昇腾单卡路径

使用匹配的设备环境，作者为 Ascend950DT_9582、PyTorch 2.10.0、torch_npu 2.10.0.post7。另需现场的驱动与 CANN、Python 3.12 和 NumPy 1.26.4。ASSIGNED_NPU 填一张获分配且空闲的物理卡号，DEVICE_PYTHON 填设备解释器绝对路径。确认运行日志与缓存位置及可用内存。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one idle device}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 394 --npu
```

[streams39.py](streams39.py) 的 stops 定序检查覆盖，device_story 执行三套两槽序列，cost 比较八次写和复制。前两条用真实设备完成事件，进程退出试验只在主机。设备记录中主机负责 SQLite 提交。实际工作区重复同一对值到 4096 列，全部核对后才持久化代表值。按数值与身份比较，不要求第一次非阻塞查询出现在固定时刻。

cost 每种规模单列首次调用，三轮预热，二十一轮随机交错。每行依次为主机发完八次工作的时间、同步完成时间（均为微秒）与新增活跃分配峰值（B，纯 CPU 为空）。host 是逐次由主机等待，event 用设备依赖，separate 持有八个不同写区。八份输出均留到结束，池分配与校验在计时外。它没有测真实推理流量，不能按这份结果配置线上超时。

## 三　可选的原始工作项实验

从[来源说明](../references.md)取得指定版本的 Earth2Studio，将 EARTH_ROOT 设为仓库根。需要对应的三个原文件。先检查 [earth.py](earth.py) 和上游内容，脚本会验证字节摘要，再加载独立 work 模块并选取 runner 与 pipeline 的命名定义。Runner 的模型与扰动用记录种子的对象替代，清单用空流描述，进度文件实际落盘。

```bash
env -u PYTHONPATH "$p" -m pip install -r lab/external.txt
env -u PYTHONPATH "$p" lab/earth.py "$EARTH_ROOT" work/source
```

确认同一批成员单独完成后，组合查询结果与换组重开结果为何不同。独立于这项测试，另查真实模型是否共享生成器、按什么条件可以更改分组，才可决定如何接入。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-streams-json"></a>`d-streams.json` | [run.py](run.py) |
| <a id="data-h-control-json"></a>`h-control.json` | [run.py](run.py) |
| <a id="data-h-random-json"></a>`h-random.json` | [run.py](run.py) |
| <a id="data-upstream-json"></a>`upstream.json` | [earth.py](earth.py) |
