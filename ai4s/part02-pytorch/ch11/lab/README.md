# 第 11 章实验手册

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch11/` 目录执行。使用新目录保存输出，保留 Python 断言。

接到两份交付完全相同末帧的程序，先尝试在不知道操作名字的情况下识别哪份可用于训练。最小检查从 [oracle.py](oracle.py) 开始，运行它只需 Python 标准库。完整实验再加 PyTorch、JAX、torchdiffeq。

## 复跑作者的 CPU 实验

实测为 Linux AArch64、Python 3.12、PyTorch 2.10.0+cpu、JAX 与 jaxlib 0.5.3、torchdiffeq 0.2.5。[版本记录](requirements.txt)含数值依赖。CPU 版 Python 轮子需要与自己的平台匹配。JAX 在 CPU 上运行，开启双精度。默认试验需要 JAX 的本地编译能力。加 `--timing` 再启用 Inductor，因此还需 Linux CPU 亲和设置和匹配的 C++ 编译工具链。

在工作区根目录，用已经配置好的环境如下重放。新目录应当还不存在。重做时用另一个名字。

从 `ch11` 目录开始。下面在当前目录下准备解释器、临时目录和缓存。已经有适用环境时可以跳过安装。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv .work/cpu
.work/cpu/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/cpu/bin/python -m pip install -r lab/requirements.txt
.work/cpu/bin/python lab/run.py trial

.work/cpu/bin/python lab/run.py full_trial --timing
```

[run.py](run.py) 各开一个进程，过程信息与错误保存在新目录中各自的 .log。计时之外有七项主实验，另有独立作者环境的后端查表。两套作者原始记录存于 first 与 second。不要用优化开关关闭断言。

## 从检查失败处继续

| 提交给审查者的结论 | 先核对哪些原件 | 改动一项条件 |
|---|---|---|
| 共享参数应收到 2 | [输入与独立回传](#data-oracle-json)、[即时记录](#data-eager-json) | [eager.py](eager.py) 交换完整序列和末帧，对比逻辑保存量和弱引用 |
| 只剩最后一步的参数贡献 | [torchscan.py](torchscan.py)、[实际分区图](#data-torchscan-json) | 比较 split 的 sequence0 与 sequence1。公开请求只改变初态是否求导 |
| 循环体放对了层 | [JAX 主程序](jaxring.py)、[多种图](#data-jaxring-json) | 比较 mode 为 scan、history 与 grad 的输出，查看两张同形表的生产者 |
| 可恢复相同的轨迹 | [键与绝对步号](#data-jaxring-json) | 看 restart 中两个不完整的恢复，特别是抽样相同的那个 |
| 捕获通过仍未必能训练 | [控制流与分块](control.py)、[不同停止方式](jstop.py) | 对照 [四步块及尾段](#data-control-json) 与 [跨分支差分](#data-jstop-json) |
| 求解器走过的步数不同 | [solve.py](solve.py)、[尝试时间线](#data-solve-json) | 切换 worst、pin 和观测点。注意 nf 是正向右端调用数，nb 是反向新增调用数 |
| 候选时延可以比较 | [timing.py](timing.py)、[进程一](#data-timing-json)与[进程二](#data-timing-json) | 每条 samples_us 记录依次为返回、就绪，均从同一起点计时，另列毫秒的准备阶段 |

循环体的原型接口依赖内部实现。严格复核包含已知失败的数字、图字段、部分字符串与 JAX 的随机流。升级构建后如果不再复现故障，先验算逐步斜率，再审查新图和文档。切勿把返回正确梯度的实现改回错误值来迁就旧检查。计时只核统计口径和原始数据相符，重放不要求速度相同。

## 给图编译的复查

[backend.py](backend.py) 使用另一个装有 torch_npu 2.10.0.post7 和配套 TorchAir 的作者环境。以安装版本的 `npu_fx_compiler` 合并分解表，与不提供这张表的 `make_fx` 分开跑。两份替代按单步的元数据送入转换器。[安装文件摘要及操作清单](#data-backend-json)可对照程序复查。未在 GPU、NPU 实际执行，不计入默认 CPU 复跑。具备这一匹配安装时可在独立进程中运行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python lab/backend.py new-ge.json`。

交给后续第 16 章的循环标本是四格环、FP64、步份额 0.25、固定 16 步，标量目标为末态位置 2。用 [control.json](#data-control-json) 的 blocks.trials.aot_16_1 取全末帧、初值梯度和参数梯度，分别对应 [jaxring.json](#data-jaxring-json) 的 scan 与 grad。图中另有一份 FP32 两步的后端试验，以及一份 16 个成员、每环 64 格的计时试验。三份输入不可混装成一份加速结论。

离开本章前试着把控制接口换成“每个成员一有合格结果就能离开”。如果你能从原始记录指出必须新增的状态、哪条误差判断会改变别人的进度，以及何时可以安全交回控制，实验已经达到了目的。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-control-json"></a>`control.json` | [control.py](control.py) |
| <a id="data-eager-json"></a>`eager.json` | [eager.py](eager.py) |
| <a id="data-jaxring-json"></a>`jaxring.json` | [jaxring.py](jaxring.py) |
| <a id="data-jstop-json"></a>`jstop.json` | [jstop.py](jstop.py) |
| <a id="data-oracle-json"></a>`oracle.json` | [oracle.py](oracle.py) |
| <a id="data-solve-json"></a>`solve.json` | [solve.py](solve.py) |
| <a id="data-timing-json"></a>`timing.json` | [timing.py](timing.py) |
| <a id="data-torchscan-json"></a>`torchscan.json` | [torchscan.py](torchscan.py) |
