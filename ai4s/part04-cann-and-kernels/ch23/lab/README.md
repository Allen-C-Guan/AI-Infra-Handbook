# 第 23 章实验　从六个乘积到带约束的选路

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch23/` 目录执行。使用新目录保存输出，保留 Python 断言。

目标是复查一段共享通道混合，中心表达式为 `bki,ir,ro->bko`。前面的大写 B、K、I、R、O 表示长度，三份原件依次是 X、A、W。完成实验要能解释一次编译反向为什么被拒绝，修复、计时并找到足以否决候选的形状。只用合成数据，不依赖模型下载。

## 1　搭建 CPU 读者环境

使用 Linux、Python 3.12。下面让创建的环境与临时文件保留在本章目录。已有环境可略过安装。CPU 和设备扩展在各自独立的终端使用。

```bash
mkdir -p work/tmp work/cache work/home
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv work/reader
cpu="$PWD/work/reader/bin/python"
"$cpu" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$cpu" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$cpu" lab/run.py local
```

每个实验输出目录必须是新名字。保留 Python 的断言。手动摘录正文中的 Python 时，将 lab 放到搜索路径最前面，工作目录仍为 ch23。它不要求新的机器重现书中微秒数。不同框架若输出布局、求导保存或错误行为有差异，先检查固定环境再解释差别。

打开 local/lesson.json。先从三份张量独立算 Y[0,0,1]，核对竖向相加的两笔与横向相加的三笔。再找出 perW 中每个样本贡献的 −8 和 −41。把 gate 与 ref 中的原输出对齐，观察 G 更新以后还能否直接用 P。complex 是 CPU 复数双精度。用独立数值扰动检查实轴和虚轴，最后才看共轭错误的代价。

## 2　同时核对 CPU 运行与选择器

```bash
env -u PYTHONPATH "$cpu" lab/run.py host --full

env -u PYTHONPATH "$cpu" lab/run.py another --full --seed 232
```

每个实验组独立进程，单线程绑定允许集合中第一个逻辑 CPU。作者环境 aarch64、PyTorch 2.10.0+cpu、opt_einsum 3.4.0、NumPy 1.26.4。--seed 影响交错顺序，保持输入不变。第一套初始种子 231，第二套 232。各个 JSON 之外有本次命令的 .log 与详细子目录。两个结果目录不可合并覆盖。重要文件如下。

|输出名|对应程序|复查动作|
|---|---|---|
|aten|execution.py|高层到底调用了哪一种规划策略，传了什么顺序？按父事件给复制归属|
|move_cpu|address.py|input_flat 为原输入展平，row_flat 为整段二维实现再要求 bko 连续，两个时钟不能互换|
|plan_cpu|planning.py|分别量搜索、已知路径执行、可调用表达式与有限缓存|
|lease_cpu|lease.py|在改变输入和参数版本的条件下检查预合并何时失效|
|select_cpu|advisor.py|24 个配置完成拟合并单独记录 fit.json，再打开另 16 个配置的测量|
|guard_cpu|guard.py|逐项筛除空间超限候选。没有设备峰值记录时，不批准要求这份证据的选择|
|freq_cpu|frequency.py|对带 G 的完整频域层比较复数参照、输出和五份导数|

阅读 chain.py 与 clocks.py。三输入梯度的目标是输出平方和的一半，复数时对两个实分量一起求和。reference 由手写的双精度反向取得四份答案。默认输入取小整数除以 32。频域层另用实值随机数据，传入独立上游反馈，取回两份结果与五个梯度。每份误差记录的两个数依次是最大绝对差、相对二范数差，分母有下限。真实模型须另验科学指标。

为自己的样本改程序时先冻结留出集合。已读过用时后才挑选的形状只适合诊断。调用 choose 给出工作与保存限制，再检查返回字典的 rows 和 choose。返回 None 表示约束内没有可用项。若希望运行一次包含实际查找的实现，用 guard.Dispatch。只保存整数选择与成本信息，未替用户绑定张量数值。观测峰值键有设备、版本、尺寸、步幅、存储偏移和求导条件。本实验还假定同样的分配环境和执行方式。更换策略时须重建本地决策对象。

## 3　单卡证据

另开一个已配置开发环境的终端，使用当前用户被分配的空闲 950DT。作者使用 Ascend950DT_9582、CANN 9.2.1、PyTorch 2.10.0、torch_npu 2.10.0.post7、扩展配套的 TorchAir、opt_einsum 3.4.0。用当前工作区路径设置临时、编译缓存、日志和个人目录。下面的 DEVICE 应由分配设备的环境提供，仅暴露该物理编号，运行时使用逻辑 0。程序关闭 HF32 选项，不会自动换卡。预留数 GiB 主存、设备内存与足够的编译和采集空间。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${DEVICE:?set one assigned device}"
python lab/run.py graphs --npu --only backend race
python lab/run.py layout --npu --only move_npu plan_npu lease_npu
python lab/run.py select --npu --only guard_npu
python lab/run.py model --npu --only freq_npu
python lab/run.py card --npu
```

最后一行覆盖前面所有组，可只选它。guard_npu 自动先运行 select_npu。实验使用当前版本的图转换、分派、分配和分析器接口。升级后若事件字段或行为改变，保留原始输出再核对。编译异常的对照只记录预期的形状失败，其他异常不会被伪装成通过。

**backend** 依次抓取图捕获入口、前后向的 AOT 图、转换时新建的节点和 GE 提交图。使用与当前安装件匹配的诊断接口，离开测试作用域即恢复。程序不会替换安装目录中的文件。left 和 right 保留被拒绝请求及直接原因，sum 和 reduce 仅对实数三维乘二维、两侧都需梯度的情况启用局部分解。这里各自独立的热窗口用来理解机制。

**race** 将通过的候选同时保留，另测 31 轮单个训练和 25 轮三份训练。损失在编译函数之外。eager_sum 和 eager_reduce 的前向与左路一样，分解只在编译入口生效。原来被拒的训练不能参与这个排名。任务记录只来自成功调用，与正式时钟分开。

**地址和容量** 对应 move_npu、select_npu、guard_npu。peak 等三元数组分别表示相对起点的峰值增量、结果保留时的增量和结果销毁后的增量，单位 B。saved_rows 只观察收缩本身要求的反向记录，并按存储地址去重。不要把这两种口径相加。形状打平例为 [8,20,64,40,64]，先试 20000 B 的保存上限，再给出训练峰值限制，观察原先的决定能否维持。

## 4　cuTENSOR 验证入口

作者用 Linux aarch64，g++、binutils、cuTENSOR 2.9.0、cuBLAS 13.11.0.59、CUDA 运行时 13.4.92 与对应 CCCL 13.3.5.0.6。在开发机上将下列变量指向实际安装目录。也可在独立目录安装兼容架构的开发包。程序使用 CUDA 13 和 cuTENSOR 2 的动态库文件名，编译前先确认头文件和依赖完整。

|变量|程序使用的文件|
|---|---|
|CUTENSOR_ROOT|include/cutensor.h 与 lib/libcutensor.so.2|
|CUDA_ROOT|include/cuda_runtime_api.h 与 lib/libcudart.so.13|
|BLAS_ROOT|lib/libcublasLt.so.13|
|CCCL_INCLUDE|包含 cuda、thrust 等子目录的头文件根路径|

```bash
env -u PYTHONPATH "$cpu" lab/run.py built --cuda-build
```

cuda.json 条目核对版本、六组主机计算、布局覆盖和真实链接符号。该命令不会运行 GPU 计算。作者只有这一层证据。已分配合适 GPU 时，才能在对应可见设备环境执行下面的额外步骤。示例的 67108864 代表 64 MiB 的单计划上限，最后一个数字为句柄缓存容量。

```bash
export LD_LIBRARY_PATH="$CUTENSOR_ROOT/lib:$BLAS_ROOT/lib:$CUDA_ROOT/lib:${LD_LIBRARY_PATH:-}"
built/cuda-detail/tensor --verify L inter 67108864 1
built/cuda-detail/tensor --verify L inter 67108864 2
built/cuda-detail/tensor --verify R row 67108864 2
built/cuda-detail/tensor --verify T inter 67108864 2
```

二元路径串行重用工作区，中间量独立保留。每个进程四轮建计划，每轮九次不同输入。创建窗口包括描述、查询、创建和最终需求核对，不包含最开始创建的句柄和张量描述。执行窗口不含传输与主机验证。L 与 R 使用二元 API，T 尝试三输入描述。任何失败都需要记录对应调用、状态与设备条件。不能将另一个成功入口的时间填给它。不能用编译成功证明运行成功。

## 5　报告中留下什么

clocks.py 里每条 samples 记录到提交结束、到等待完成的累计微秒，二者不可相加。warm、repeat、orders、first 与每组输入共同保留。首次记录是该计时程序的第一个样本，未必是进程第一次执行。新形状另读 select 的 first_order 与 first，调用首次时的公共初始化要单列。两种执行比较先取每轮配对差。对照失败的记录必须连同形状、版本、布局和最后一根仍待归约的轴一起保留。

最后把推荐程序交给额外一份没用来调参的形状。把它真实多花的时间和容量一起写回报告，留一条在模型假设失效时可以执行的退路。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-aten-json"></a>`aten.json` | [run.py](run.py) |
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-freq-cpu-json"></a>`freq_cpu.json` | [run.py](run.py) |
| <a id="data-freq-npu-json"></a>`freq_npu.json` | [run.py](run.py) |
| <a id="data-guard-cpu-json"></a>`guard_cpu.json` | [guard.py](guard.py) |
| <a id="data-guard-npu-json"></a>`guard_npu.json` | [guard.py](guard.py) |
| <a id="data-lease-cpu-json"></a>`lease_cpu.json` | [lease.py](lease.py) |
| <a id="data-lease-npu-json"></a>`lease_npu.json` | [lease.py](lease.py) |
| <a id="data-move-npu-json"></a>`move_npu.json` | [run.py](run.py) |
| <a id="data-plan-cpu-json"></a>`plan_cpu.json` | [run.py](run.py) |
| <a id="data-plan-npu-json"></a>`plan_npu.json` | [run.py](run.py) |
| <a id="data-race-json"></a>`race.json` | [run.py](run.py) |
| <a id="data-select-cpu-json"></a>`select_cpu.json` | [run.py](run.py) |
| <a id="data-select-npu-json"></a>`select_npu.json` | [run.py](run.py) |
