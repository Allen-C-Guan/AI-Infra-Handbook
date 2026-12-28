# 第 16 章实验　沿一个值走到执行现场

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch16/` 目录执行。使用新目录保存输出，保留 Python 断言。

三条路线用同一批小张量验证两个问题。重复投到某一行的消息最终怎么写，周期边界的那一列每步从哪里取。先做数值验收，再比较各自的转换与代价。只读原件无需联网或设备。

## 先重放哪一段

按下方目录查找 [逐项索引](#data-atlas-json)。相对文件名从 first 或 second 出发，井号后按斜线逐个取键。例如 `ge.json#/cases/direct32/stages` 就是 [第一份转换记录](#data-ge-json) 中 cases 下的 direct32 的 stages。点开代码与原件时可以单独下载。索引中 null 表示未采相应项目。没有用另一条路线的成功填补本条路线的空白。

|手头条件|动作|能回答什么|
|---|---|---|
|只有书|图 16-2、16-4 手算，读提交与任务|输入、轴、交付和观测位置|

|同版本 JAX CPU|运行 run.py 基础组|JAXPR、StableHLO、XLA 可见前后图、局部通信事件和导数|
|再有 C++ 编译条件|加 --lower 和 --timing|生成及实际进入的 C++ 代码、分配和热调用|
|匹配的昇腾系统|另起 --npu 组|核对安装实现、构建快照、同步窗任务和活跃分配。再加 --timing 才运行换型与局部转换试验|

## 在项目根目录重做

用一个尚不存在的输出目录。已有读者环境可用时无需安装。需要保留 Python 断言。下面两个目录用于不同范围的试验。

从 ch16 目录开始，用 [依赖表](requirements.txt) 准备环境。作者测试系统是 Linux aarch64、Python 3.12，PyTorch CPU 包为 2.10.0+cpu。已安装时略过环境创建。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/python/bin/python -m pip install -r lab/requirements.txt

.work/python/bin/python lab/run.py trial --lower --timing
```

[驱动](run.py) 用新进程分别跑 JAX 1、4 和 sparse。先设平台和设备数，再导入 JAX。稀疏对照另开 x64 支持，输入特征始终为 FP32。四个逻辑 CPU 设备共享同一主机。XProf 可能提示无法导入可选 tensorflow.python.profiler.trace。本次仍生成压缩时间线，解析具名区间和会合事件成功。若未取得轨迹或计数缺失，不得补成零。Windows 与其他架构不保证支持相同的亲和性、编译器和分析工具。

## 在单张昇腾卡复查

本章已有 torch_npu 2.10.0.post7、配套 TorchAir、CANN 9.2.1 和 Ascend950DT_9582 的记录。按本机分配的空闲卡号设置 DEVICE_ID，驱动要求仅一张可见卡，进程内逻辑号为 0。保持当前项目的输出隔离，留足图转储和分析空间。

基础组的预期包含原生 roll 三项转换失败，另有切片替代路径成功。版本更新后先查错误是否仍在。可单独运行 `python lab/rotate.py rotation_local 161 --skip` 来跳过进程内替换，只检查切片和列号两项。完整试验不修改安装包，不得在共享训练进程里临时覆盖 converter。脚本对真实输入限制和未覆盖的重载见 [局部试验](rotate.py)。若原功能已有实现，先使用已有实现，并在新目录保留结果。

## 怎样复核结论

1. [独立参考](reference.py) 逐条发送，构造精确网格、六个错误输入和导数差分。[公共 PyTorch 程序](program.py) 复查重排、旧表及梯度。固定的 8、140、37 和 16 为辨别实现而取，不能用作典型生产分布。
2. [Inductor](induct.py) 记录 Python 编译调用、调度文本、包装函数、C++ 函数体、预热入口和 CPU profiler 的 memory 事件。按进入时间取窗口。别名和峰值回查 [inductor.json](#data-inductor-json)。相同名字出现多次不计作多份存储。
3. [JAX 与 XLA](xla.py) 对照 [单设备](#data-j1-json)、[四分片](#data-j4-json) 和 [聚合](#data-jsparse-json)。先读 post_comm，再看 trace.comm。时间线用名字和 hlo_op 过滤完整事件，剔除 end 前缀的重复标记。memory 为编译报告，局部事件不代表物理链路。
4. [TorchAir](ge.py) 记录输入、访问顺序和建图。另用 [Build](build.py) 在独立进程开启 GE 转储，保存四阶段的名称、类型、输入边和原件摘要。外部 Data 的空占位按没有生产者核对。[任务](tasks.py) 依据分析导出的 CSV 与 trace_view.json 交叉核对，时间相对首个观察窗口，单位 μs，结束时容许 0.02 μs 的对齐差。单卡活跃分配按预热后增量记。
5. [性能](measure.py) 的 samples 每项按轮次给出返回与同步完成两个微秒读数，first 为共享进程下的首次调用。pairs 给出逐轮差的中位数和小于零的轮数。[换型](width.py) 用同一对象两份特化，seed 为偶数时交换首次顺序。两套原件分别用 161、162，重跑加 `--seed 162` 可复查另一顺序。比较时间必须在同一组、同一交付内。台架的不同进程没有共同时间零点。

若换了构建，先区分数值退化、合法的编译策略改变与采集工具变化。记录新版本和出现差异的最早位置，保留两套原件。实验的终点是解释这个差异会不会改变一项工程建议。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-atlas-json"></a>`atlas.json` | [atlas.py](atlas.py) |
| <a id="data-build-json"></a>`build.json` | [build.py](build.py) |
| <a id="data-cpu-json"></a>`cpu.json` | [run.py](run.py) |
| <a id="data-events-json"></a>`events.json` | [run.py](run.py) |
| <a id="data-ge-json"></a>`ge.json` | [ge.py](ge.py) |
| <a id="data-inductor-json"></a>`inductor.json` | [run.py](run.py) |
| <a id="data-j1-json"></a>`j1.json` | [run.py](run.py) |
| <a id="data-j4-json"></a>`j4.json` | [run.py](run.py) |
| <a id="data-jax-json"></a>`jax.json` | [run.py](run.py) |
| <a id="data-jsparse-json"></a>`jsparse.json` | [run.py](run.py) |
| <a id="data-rotation-json"></a>`rotation.json` | [run.py](run.py) |
| <a id="data-width-json"></a>`width.json` | [width.py](width.py) |
