# 第 12 章实验　跟踪一条仍在执行的边

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch12/` 目录执行。使用新目录保存输出，保留 Python 断言。

先用五行输入查一次从接收编号到生成地址的完整路径。预报、训练与设备验收分开。打开 [map.json](#data-map-json) 时先看 contract，再沿 source 回到相应的原件。记录里标为 null 的设备活动没有取得。

## 独立环境

本章使用 Linux AArch64、Python 3.12 和 PyTorch 2.10.0+cpu，数值依赖见 [requirements.txt](requirements.txt)。缩小版运行 Dynamo、导出、函数变换及 CPU 采集，完整版本还需要 Inductor、Linux 线程亲和设置与 C++ 编译工具链。严格复核以相同构建为目标。用其他后端移植时保留独立参照，并重新判断具体路线。

在 ch12 目录，已有环境可跳过安装。以下示例将环境、调试资料和临时缓存放在当前目录内。磁盘中的程序需要可信，调试目录中的生成代码用于检查，阅读原件不需要运行其中的字符串。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/python/bin/python -m pip install -r lab/requirements.txt
.work/python/bin/python lab/run.py trial

.work/python/bin/python lab/run.py full_trial --lower --timing
```

[调度入口](run.py)按任务隔离进程。`--lower` 重建后端材料，`--timing` 单独计时。每项有自己的日志和新目录，不覆盖作者的两轮记录。若某一步失败，先看相应 .log 中第一个诊断，再看最后完成的程序。不要关闭断言。

## 固定同一份工作

| 任务 | 对齐条件与独立参照 | 从原件哪里起步 |
|---|---|---|
| 第二篇交接 | 三行一列的 FP32 输入，两步步长均为 1/3，参数独立读回。比较初值、参数梯度和读数，绝对误差不超过 0.000001 | [复原脚本](bridge.py)核对求导后 FX 文本的摘要，[生成原件](#data-bridge-json) |
| 网格 | 逐边以旧值产生消息。保留非零底表及原序，取整输入的结果精确相等。加测列间隔、移位、权重和返回的别名 | [输入合同与参照](fields.py)、[网格](#data-mesh-json)、[独立负例](meaning.py) |
| 频域 | FP32 / complex64，原长 8 和 9，收缩两个频点。全位置对照独立复指数求和，相对与绝对容差均 0.00002 | [五项输入图](#data-capture-json)、[外部调用](#data-fft-json)、[偶数和奇数](#data-meaning-json) |
| 物理约束训练 | 四点、两个参数，对齐残差、损失和完整参数梯度，精确二进制样本。另用两个方向的中心差分 | [训练生成程序](#data-training-json)，按 role 区分前向与反向 |
| 多步 | 四点、四步、右移、初始脉冲 4。整段与历史分别检查。另用阈值 0.5、1.5、0.5 测一次真实数据分支 | [区域顺序](#data-time-json)、[记录后端](recorder.py) |

`capture.json` 的 graphs 按接收图的次序排列，executions 是返回的可调用对象实际被调用的记录。使用原件前核对输入摘要、维度、步幅、存储偏移和外部状态。普通诊断与计时材料中的形状不可混用。

[lower.py](lower.py) 用真实编译器和 CPU profiler，按调试输出保留 FX、融合前后、执行包装与 C++。前缀路径做去标识处理。`pre_groups`、`post_groups` 只记顶层调度组。`calls` 从包装语法树取出本章关注的调用位置、目标和实参，范围为生成的 cpp_fused 函数、extern_kernels 和显式 torch.ops.aten 调用，未把任意 Python 表达式算作同一层的计算。`math_sha` 只排除写入 profiler 标记的行，不能当成最终二进制相同的证明。

[测量程序](measure.py)只计单线程 CPU 上已备输入的调用至返回，含独立首调用记录，单独保存首次顺序、预热数量、41 轮次序、原始微秒、中位数和配对差。第一次写法在第九次编译候选遇到限制。[最小对照](limits.py)在无机器代码生成时重现。当前计时按输入规模分组重置前端，进程内仍可能复用编译资源。切勿把组间重置结果当作连续服务的缓存评估。

## 在目标设备补证据

[离线转换](air.py)使用作者另一份安装中的 torch_npu 2.10.0.post7 与 TorchAir。`python lab/air.py air.json` 只在有对应版本时运行。[记录](#data-air-json)列出 CPU 实跑的输入、输出、转换器摘要、成功展开范围、失败重载和明确的 NetOutput。普通 CPU 环境只核存档。相同实验条件下可用 `python lab/atlas.py work/first new-map.json` 重建 [48 处定位记录](#data-map-json)。[索引程序](atlas.py)中的 input 和 output 是主请求的值摘要，转换行的 host_output 另记该实验实际输出，原因见 scope_change。数值摘要不能代替布局记录或容差检验。

[设备程序](device.py)先准备、再用带有 read12 标记的区域运行和等待，读回实际检查。默认只采四份固定请求。PINN 的设备探针显式交付参数梯度与损失，顺序与 CPU 编译诊断的两步调用不同。以下命令只占用 CPU。

```bash
python lab/device.py cpu one.jsonl --case mesh --trace report
python lab/device.py cpu two.jsonl --mode compiled --case history --trace report
```

迁移时用实际已分配设备的标识替换 cpu，例如 cuda:0、npu:0。每个后端、模式和输入使用独立目录，将各次跟踪放在本工作区中。CPU 和 CUDA 使用 PyTorch 采集。NPU 路径使用安装扩展提供的采集和图接口。当前没有在 GPU 或 NPU 上运行此脚本，目标环境需要验证版本、设备分配、实际发射、回退及流关系。若部分路线不支持，保留报错和最后阶段即可，不能当成零耗时。同步等待与 profiler 都会改变重叠，不能将程序整体执行时间填入在线吞吐表。

最后拿着目标平台的一次真实输入，沿原件从用户栈追到运行结束处。只要中间仍有一处依赖对不上，就先保留这个缺口。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-air-json"></a>`air.json` | [air.py](air.py) |
| <a id="data-bridge-json"></a>`bridge.json` | [bridge.py](bridge.py) |
| <a id="data-capture-json"></a>`capture.json` | [run.py](run.py) |
| <a id="data-fft-json"></a>`fft.json` | [run.py](run.py) |
| <a id="data-latency-json"></a>`latency.json` | [run.py](run.py) |
| <a id="data-limits-json"></a>`limits.json` | [limits.py](limits.py) |
| <a id="data-map-json"></a>`map.json` | [run.py](run.py) |
| <a id="data-meaning-json"></a>`meaning.json` | [meaning.py](meaning.py) |
| <a id="data-mesh-json"></a>`mesh.json` | [run.py](run.py) |
| <a id="data-time-json"></a>`time.json` | [run.py](run.py) |
| <a id="data-training-json"></a>`training.json` | [run.py](run.py) |
