# 第 21 章实验课　把七份梯度带回起点

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch21/` 目录执行。使用新目录保存输出，保留 Python 断言。

你要评审的是一项代码替换。先写下谁交出原边、谁等最后一个结果，手边没有加速卡也能做完前两项。示例中的输出目录都须尚未创建。记录以合成输入为限，无需模型文件和外部数据。

## 一　五点图与 CPU 原型

作者环境为 Linux aarch64、CPython 3.12、NumPy 1.26.4、PyTorch 2.10.0+cpu，提交 449b1768。CPU 测量绑定当前可用的首个逻辑核，单线程。使用与设备扩展隔离的虚拟环境，确保选择架构匹配的 CPU wheel。读取父子事件需要支持 CPU profiler 的版本。使用普通模式运行，不能加 -O。以下约定把临时目录和依赖留在本章目录，已配好的环境可以略过安装。

```bash
mkdir -p work/tmp work/cache work/home
export TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache" HOME="$PWD/work/home"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv work/cpu
cpu="$PWD/work/cpu/bin/python"
"$cpu" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$cpu" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$cpu" lab/run.py local
```

1. 打开 local/lesson.json。先用输入中的源、接收、权重、节点值和上游反馈手算第 3 行。到 toy.table 的最后一项按原边号查去向，确认原边 4 和 6 能同时领到 −36。把零值剪掉，核对 masked_zero。观察 duplicate 的受检构造与未检查反向。后者是复现旧版问题的反例，切勿把未满足约束的表交给设备库。
2. 改读 nonlinear、rounding、lifetime。前两者分别破坏计算规则与浮点等价。后者有过期的度、错误的原边排列和二次回传旧关系。为每种错误指定一份应该失效的对象。不要只交一个“缓存清空”的开关。

```bash
env -u PYTHONPATH "$cpu" lab/run.py host --full

env -u PYTHONPATH "$cpu" lab/run.py other --full --seed 212
```

3. 对照 host/host.json 的 sizes 与 mem。先只比较 x、w、both，再看 leaf。沿 selected 的 parents 找到两次 to_dense。多项事件可能有相同的底层分配。比较 1024 和 4096 点的单项尺度，再判断该改乘法还是构造器。分配和用时分开采集。至少给进程预留数 GiB 主存，别把 profiler 与正式计时混在一个窗口。
4. [packing.py](packing.py) 生成结构和转置。[alternatives.py](alternatives.py) 包含受检交接与仅采样需要位置的两种一阶原型。请先读失败保护，再对照两份 gradcheck。检查了 CPU 上的指定格式与布局，未验收一般稀疏求导、复数、高阶导数和任意变换组合。
5. [sequence.py](sequence.py) 对应 calls，记录不同预备条件。[builder.py](builder.py) 对应 cpuplan，拆开建表。[lifetime.py](lifetime.py) 对应 life，从每轮第一份计划算起。找一条估算已回本而连续请求仍亏损的路径。换 --seed 只改变调度试验所用随机序列，不能当成换了一批网格。

## 二　cuSPARSE 的证据到哪一步

编译需要 C++17、g++、readelf、nm、匹配主机架构的 CUDA 13 运行时头文件与库、CCCL 和 cuSPARSE。CUDA_ROOT 下应有 include/cuda_runtime_api.h、lib/libcudart.so.13，SPARSE_ROOT 下应有 include/cusparse.h、lib/libcusparse.so.12 和可发现的 nvJitLink。CCCL_INCLUDE 是包含 cuda、thrust 等目录的那一层。作者使用运行时及 nvJitLink 13.4.92、cuSPARSE 12.9.8.2、CCCL 13.3.5.0.6。按实际安装位置导出这三个环境变量。采用工具包的 lib64 布局时，可在工作目录中用链接组织为脚本读取的 include 和 lib。

```bash
env -u PYTHONPATH "$cpu" lab/run.py built --cuda-build
```

看 built/cuda.json 的 dependencies、symbols 与 executed_cuda。默认执行的是两套系数的宿主参照和链接检查。仅在分配到一张兼容 GPU 的环境下另行设置可见设备并执行下行。

```bash
LD_LIBRARY_PATH="$CUDA_ROOT/lib:$SPARSE_ROOT/lib:${LD_LIBRARY_PATH:-}" built/cuda-detail/descriptor --verify
```

本书没有这一步的实机结果。即使它通过，仍要补测同一算法开关预处理的完整窗口、不同布局、描述符创建和首次成本，不能凭一次正确性核验报收益。

## 三　昇腾三入口与完整对照

独立终端使用已加载对应驱动、CANN 9.2.1、PyTorch 2.10.0 与 torch_npu 2.10.0.post7 的开发环境。作者设备是 Ascend950DT_9582。扩展构建还需 Git、CMake、C++、Python 开发头文件、setuptools、wheel、ninja、NumPy 和 SciPy，须能访问固定的 ops-gnn 提交和 Python 包源。rebuild.sh 用当前 python 构建，CANN_TARGET=950、NPU_ARCH=dav-3510，生成 ops-gnn 38967cbf、torch_scatter 2.1.2、torch_sparse 0.6.18。安装在新目录 EXT/deps，无需改全局包。预留数 GiB 构建空间。只在分配给自己的空闲卡上运行，DEVICE 填分配到的单个物理编号。驱动及分析工具的日志目录沿用本机开发环境的工作区设置。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${DEVICE:?set one assigned device}"
bash lab/rebuild.sh EXT

python lab/run.py routes --npu --extensions EXT --only native gnn adapter
python lab/run.py costs --npu --extensions EXT --only boardplan reuse width
python lab/run.py card --npu --extensions EXT
```

完整 card 包含前两组，可直接选它。每项在独立子进程启动。扩展可能影响其他前端的注册，避免提前在同一进程混合导入。设备程序要求只看见一张指定型号的卡，实际用逻辑 0。完整实验包含连续多步与反向，留足空闲设备内存，先从 routes 的小图开始。每次执行检查返回码和本组 .log。未生成结果的分组不能算通过。

|结果文件名|该查哪一项|
|---|---|
|native、gnn、adapter|失败位置、分派表、三种类型、三类求导请求与不求导、no_grad 和 detach 的实际任务|
|prices_gnn、prices_adapter|已有结构与重做结构的差别。度修正与原边梯度必须保留|
|boardplan、reuse、width|建表两个开关、同一对象与克隆、65 列是否还走原任务|
|life_ad、contest|换源点的过期表，以及逐步等待能否改变选路|
|joint|让 pack、quick、degree 都得到同样的快速准备，再比较七条实现|

## 四　从原始样本复算

first 与 second 是两次独立记录，基础种子分别为 211、212。每套 17 个 JSON。新目录最外层为相同命名的汇总，详细文件留在各自的 -detail 下。[clocks.py](clocks.py) 先记录各候选首次调用，随后预热并在每轮打乱次序。warm、orders、repeat 和 samples 一起读。first 指本次测量首个样本，可能在此之前已有正确性调用。每对数依次是到提交结束、到等待完成的累计微秒，默认比较第二个。计时不含前后校验。读取完整窗口时先不要除以步数。

```python
import json, statistics
with open("work/first/contest.json") as f:
    windows = json.load(f)["windows"]
for suffix in ("", "_sync"):
    a = windows["65536_change_32" + suffix]["samples"]
    diff = [u[1]-v[1] for u,v in zip(a["library"], a["mixed"], strict=True)]
    print(statistics.median(diff), sum(t<0 for t in diff), len(diff))
```

先求逐轮差再取中位数。把文件改为 second，看结论是否改变。最后把一条线改成更强的基准，在 joint 中重做评审。不同版本可能改变拒绝理由或设备事件，验收工具不要求新机器复制既有时间排名。遇到差异要保留版本、运行日志和最小输入，先判断哪条承诺发生了变化。

**交付前的最后一问。** 这一轮你让调用者准备了什么，下一轮它仍然有效吗？把足以推翻结论的一次改变，与建议交给同一个工程师。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-adapter-json"></a>`adapter.json` | [run.py](run.py) |
| <a id="data-boardplan-json"></a>`boardplan.json` | [run.py](run.py) |
| <a id="data-calls-json"></a>`calls.json` | [run.py](run.py) |
| <a id="data-cpuplan-json"></a>`cpuplan.json` | [run.py](run.py) |
| <a id="data-gnn-json"></a>`gnn.json` | [run.py](run.py) |
| <a id="data-host-json"></a>`host.json` | [host.py](host.py) |
| <a id="data-joint-json"></a>`joint.json` | [joint.py](joint.py) |
| <a id="data-lesson-json"></a>`lesson.json` | [lesson.py](lesson.py) |
| <a id="data-life-json"></a>`life.json` | [run.py](run.py) |
| <a id="data-life-ad-json"></a>`life_ad.json` | [run.py](run.py) |
| <a id="data-native-json"></a>`native.json` | [run.py](run.py) |
| <a id="data-prices-adapter-json"></a>`prices_adapter.json` | [run.py](run.py) |
| <a id="data-reuse-json"></a>`reuse.json` | [reuse.py](reuse.py) |
