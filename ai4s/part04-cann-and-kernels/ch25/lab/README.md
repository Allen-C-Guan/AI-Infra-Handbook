# 第 25 章实验手册　从共享位置追到真实设备任务

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch25/` 目录执行。使用新目录保存输出，保留 Python 断言。

先证明一份实现能把每个值送回正确的地址。再判断从调用者进入到全部反馈交回之间，是否有必要切换实现。没有设备时，默认程序完成手算、逐块复算、数值边界和实测记录重放。设备和编译器各用独立环境。

## 建立 CPU 工作目录

以下从 ch25 目录开始。使用 Linux、Python 3.12 和相应平台可用的 PyTorch 2.10.0。每次指定一个尚不存在的输出目录。请保留断言，不加 `-O`。可按下列方式建立自己的环境。

```bash
mkdir -p work/tmp work/cache
export XDG_CACHE_HOME="$PWD/work/cache" TMPDIR="$PWD/work/tmp"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPYCACHEPREFIX="$PWD/work/cache/pycache"
unset PYTHONPATH
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
"$p" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$p" -m pip install -r lab/requirements.txt
"$p" lab/run.py work/basic
```

[入口](run.py) 给每个实验建立独立子进程。看 work/basic 中每项的同名日志和 JSON。更详细的输出留在各自的 detail 目录。单独运行某个代码框可设置 `PYTHONPATH="$PWD/lab"`，保持 ch25 为当前工作目录。

|默认结果|阅读位置|先做的检查|
|---|---|---|
|intro|[小输入与分配](intro.py)|看原键 2 的正贡献，全零偏置掩盖的列错误，两个空行失败例与完整分配链|
|validate|[数值边界](validate.py)、[逐块求导](rows.py)|按最后一轮 m 和 l 重建第一块，对比自动求导的保存清单、gradcheck 和中心差分|
|replay|[选路](choices.py)|只用第一套设备记录作决策，再检查第二套实际峰值和同轮时间差|

默认输入为无随机丢弃的合成通用张量。每组所有查询共用一行有效位。keep 为真表示允许使用，原生接口反向解释掩码。请先核对输入约定。有效分数须在计算类型内保持有限。本章不会把 NaN 当作缺测信号。

## CPU 编译与厂商前端

使用可用的 C++ 编译器、开发头文件和 OpenMP 运行库。`--full` 增加 host 和 compiler。另装前端只为运行 public_cpu，不会加载 CUDA 专用核。主环境已有 PyTorch 依赖与 NumPy。额外目录显式安装前端、描述符包、SciPy 与 opt_einsum，避免改写 PyTorch 本身。

```bash
"$p" -m pip install --target work/cue --no-deps -r lab/frontend.txt
"$p" lab/run.py work/more --full --frontend work/cue
```

[CPU 编译对照](compiler.py) 使用 2.10.0 的内部采集接口。检查 compiler-detail 里的每个生成文本及输出行。关闭图级缓存以便重新提取，不能因此假定其他缓存都不存在。FlexAttention 的编译尝试会记录当前平台的失败或成功，其他三条 CPU 编译路线要求交回真实导数。[公开前端实验](public.py) 在普通环境只核对前缀转换、互斥与缺扩展时的行为。仅检查包装层时可不加 `--full`。

若另有 CUDA 设备，在支持 PyTorch 2.10.0 的独立环境中准备匹配构建的 cuEquivariance 0.14.0 及 PyTorch 前端、CUDA 运算扩展，只暴露一张分配给自己的卡。这个额外入口验证数值，无法替代核级轨迹。若全空行或导数失败，先核版本与接口契约。书中没有 CUDA 真机时间，也没有运行过这一项设备验证。

## 昇腾复验

使用已安装 CANN 9.2.1、PyTorch 2.10.0 与 torch_npu 2.10.0.post7 的 Linux aarch64 开发环境。确认 `ASCEND_HOME_PATH`、编译器和链接路径已配置。只使用已分配的一张 950DT，`ASCEND_RT_VISIBLE_DEVICES` 设为单个数字，进程内编号为 0。程序关闭 HF32，限制 CPU 线程并在使用自动微分前装入 NPU 后端。独立版每次运行都从新目录开始。真机时间线需要设备采集权限与足够的输出空间。TorchAir 冷编译和多次采集解析可能需要数分钟。

```bash
python lab/run.py work/card --npu
```

用 `--only` 加下列名称可选取单组或多组，参数只在 `--npu` 下使用。每个子进程的环境相互独立。

|名称|实际任务|检查与退出条件|
|---|---|---|
|units|[原生加共享反馈](ascend.py)|给原生调用空行增加占位，在结果清零。六个工况逐项比较，查前后向任务名和统计槽|
|workspace|[直接查询与执行](workspace.py)、[C++ 桥](workspace.cpp)|用 g++ 编译本地源码，链接 opapi、ascendcl 和 nnopbase。V4 前后向实际运行。独立预填第四个目标缓冲区，不能拿未约定的内容参与求导|
|device|[同一交付窗口](bench.py)|三份与四份反馈分开。核对输入摘要与误差后才进入 21 轮交错比较|
|boundary|[调用者布局](boundary.py)|真实换序和反向交接分别核对。拆分时钟不能相加冒充整步|
|fleet|[校准和四次混合](fleet.py)|在当前进程重新校准，有预算时拒绝未测的尺寸。新输入先验数值再统计|
|lease|[版本变化](lease.py)|交换两个有效位，错误复用后须能检测结果偏差，换版本要恢复正确|
|graph|[图与任务](graph.py)|在普通张量程序中对照即时执行、AOT、GE 和同一请求的真实任务。失败路线不参加排名|
|isolate|[单算子与整层](isolate.py)|只改一个键，重放全空，再试仅本次编译使用的局部分解。保留所装转换器摘要|
|lower|[替换最大值归约](lower.py)|只用于手写一阶反向的程序，核实命中、完整反馈和设备任务|

[通用计时与轨迹](clocks.py) 中 first 指进入计时流程后的首轮。数值验收可能已经执行过相关程序。正式样本记录每轮顺序 orders，samples 下每项是一对微秒值，从同一起点分别到主机提交和设备完成。先按同轮第二项做差。每个窗口在开始以前等待上一次调用完成。峰值记录的三个数是相对驻留输入起点的活动分配峰值、保留结果和释放后增量，单位字节。图编译前后与外部分配器的物理保留不能从中直接推断。设备采集、计时、工作区查询互相独立。

结果分两类。数值参照、补算与明确支持的分解必须交付正确答案。历史未修复路线单独列诊断，新的版本若出现不一样的执行图或已修复的问题，先查对应的版本分支，再按新证据扩展校核程序。时间排序不要求复现。书中两套受控采样的交错种子分别为 251 与 252，重复实验可给 `--seed 252`。输入由每组脚本中的单独固定种子产生。

## 收束

合上原件，先从入口输入画出偏置和有效位各自跨过哪些轴，再把一份共享反馈画回旧列。最后选一次没有任何候选能放进预算的条件，检查程序有没有诚实拒绝。

## 用两轮新测量评审

第 25 章的 `replay` 需要两份 `device.json`。将两次使用不同种子、相同设备与软件版本的独立实验输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。具备这些输入后，把主机命令中的输出目录换成一个新名字再运行，程序会自动加入设备结果比较。只有 CPU 时先完成主机部分。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-boundary-json"></a>`boundary.json` | [boundary.py](boundary.py) |
| <a id="data-compiler-json"></a>`compiler.json` | [compiler.py](compiler.py) |
| <a id="data-device-json"></a>`device.json` | [choices.py](choices.py)、[run.py](run.py) |
| <a id="data-fleet-json"></a>`fleet.json` | [fleet.py](fleet.py) |
| <a id="data-graph-json"></a>`graph.json` | [graph.py](graph.py) |
| <a id="data-intro-json"></a>`intro.json` | [intro.py](intro.py) |
| <a id="data-isolate-json"></a>`isolate.json` | [isolate.py](isolate.py) |
| <a id="data-lease-json"></a>`lease.json` | [lease.py](lease.py) |
| <a id="data-lower-json"></a>`lower.json` | [lower.py](lower.py) |
| <a id="data-public-cpu-json"></a>`public_cpu.json` | [public.py](public.py) |
| <a id="data-replay-json"></a>`replay.json` | [run.py](run.py) |
| <a id="data-units-json"></a>`units.json` | [run.py](run.py) |
| <a id="data-validate-json"></a>`validate.json` | [validate.py](validate.py) |
