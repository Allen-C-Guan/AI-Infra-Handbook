# 第 38 章实验手册　把一次生成拆成不同的完成条件

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch38/` 目录执行。使用新目录保存输出，保留 Python 断言。

请先知道每种记录能支持哪一个判定。source.json 只测试选出的源函数。requests.json 是三类真实张量计算与构造的协议事件。loops.json 是固定批量只交末态的测量。三者分别回答上游方法怎样做、用户需要什么与哪条路径值得试。

## 一　安装与保存现场

需要 Linux、Python 3.12 和 venv。主机不依赖 GPU、NPU、模型文件或服务进程。初次安装需要软件包源。不要关闭断言。编译缓存、日志和工作目录应留在隔离路径中。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/fresh --seed 384
```

每次运行都给一个新目录。修改原型时请另留副本。若想只读文中记录，在 ch38 用标准 Python 执行第 38.13 节前两段。

## 二　查看第一处不一致

从 [requests38.py](requests38.py) 开始。看看 weather.events 第九条之前是否还能找到空格。把最后两次接收放在一起读。换用 mesh 的 rotated，只检查形状与列和，再核对第一行。最后对照 force 的 inner 与 local。外层推理模式产生的输入在普通模式重建，先有能量的反向节点，随后才有导数。attempts 的误差比是人为给定的，专门检查状态提交。

[loops.py](loops.py) 的六条路径按 direct、adapt、copy、split、whole、runner 命名。主机只运行前三项。外部请求已驻留设备，只取独立的末态。first 是各路径首次计时调用，setup 是计划准备时间（微秒）与已占活跃字节增量。runner 与 whole 借同一份整段计划。warm 为 3。rounds 是正式的 27 轮执行顺序。samples 每行依次为主机返回微秒、同步完成微秒和相对基线新增活跃分配峰值字节，主机最后一项为空。输入按原始、增量翻倍、起点变号三种次序轮转。每次计时结束才逐元素比对。meta 是队列选择次数和显式副本载荷。dispatch 是另一次调用的主机可见分派。未测并发服务和网络尾延迟。

文中引用的 first、second、recheck 分别使用 381、382、383，最后一份另用程序副本。h- 与 d- 区分主机与单卡。新作业直接输出 config.json、requests.json、loops.json。

## 三　可选的单卡复查

作者在 Ascend950DT_9582 上使用 PyTorch 2.10.0 与 torch_npu 2.10.0.post7。需要配套 CANN、驱动和可用的非默认流图捕获环境。入口对型号和可见设备数有检查。设置 DEVICE_PYTHON 为已配置设备解释器的完整路径，ASSIGNED_NPU 为一张已分配且空闲的物理卡号。按现场要求另配运行时日志与缓存目录，先确认独立进程的可见设备及内存。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one idle card}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 384 --npu
```

先看 bad，再查耗时。stale_equal 表示漏装新增量后竟然等于旧答案。borrowed_equal 表示前次借用会在下一次重放后读到当前值。两项都是刻意注入的故障，只在验证阶段操作。测量路径刷新输入并交付私有副本。固定区、预热、捕获和输出都在同一指定流上。本程序拒绝其他形状和流的借用。

## 四　可选的上游定点复查

从[来源说明](../references.md)取得 vLLM、SGLang 和 Earth2Studio 对应修订的本地源码，三个路径指向各自仓库根。也可只按 [source.json](#data-source-json) 的 files 清单放置七个原文件，保留各自相对路径和换行。检查 [upstream.py](upstream.py) 选择的定义后运行。

```bash
env -u PYTHONPATH "$p" lab/upstream.py "$VLLM_ROOT" "$SGLANG_ROOT" "$EARTH_ROOT" work/source.json
```

脚本逐个检查完整文件摘要，解析所需的类方法与函数，使用受控的请求、节点、记录后端及直接执行的协调回调。实验无需导入三个上游包。这个方法保留原函数的局部判断，替身无法检验上游调用者是否总能满足前提。若结论需要完整服务，应补全安装、模型、调度参数、请求轨迹和硬件环境，再做端到端测试。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-loops-json"></a>`d-loops.json` | [loops.py](loops.py) |
| <a id="data-d-requests-json"></a>`d-requests.json` | [run.py](run.py) |
| <a id="data-h-requests-json"></a>`h-requests.json` | [run.py](run.py) |
| <a id="data-source-json"></a>`source.json` | [run.py](run.py) |
