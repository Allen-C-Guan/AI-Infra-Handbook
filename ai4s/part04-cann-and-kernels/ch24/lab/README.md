# 第 24 章实验课　交出正确的 19 个数之后

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch24/` 目录执行。使用新目录保存输出，保留 Python 断言。

需要回答三个问题。哪一个分量交错了，哪条反向关系丢了，哪项局部收益能留到交付窗口？一台 Linux CPU 机器就能核验前两个问题，也能用归档样本复算第三个。重采硬件证据另列。

以下命令从**仓库中的 ch24 目录**开始，每个输出目录都必须是新名字。用支持 Python 3.12 的 Linux 环境。保留断言，不加 `-O`。脚本将每个子实验分进不同进程。可以这样建立局部 CPU 环境。

```bash
mkdir -p work/cache work/tmp
export XDG_CACHE_HOME="$PWD/work/cache" TMPDIR="$PWD/work/tmp"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/pycache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset PYTHONPATH
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
"$p" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$p" -m pip install -r lab/requirements.txt
"$p" lab/run.py work/basic
```

## 从一个分量开始

1. 对照 [lesson.py](lesson.py) 与 [plan.py](plan.py)，在 `work/basic/lesson.json` 找 `plan.paths[3]`。六条指令中第 3 号的 W 段从 16 开始，有四个权重。按 `plan.rows` 中的 X、Y、W、Z、倍率、指令次序把 Z 地址为 0 的八行抽出来。对照 `result`。再看 `wrong_basis`，设想框架只比范数会发生什么。
2. [field.py](field.py) 使用固定合成点表。请对比 `field.json` 的 `central.force` 与 `central.mixed`。三元组依次存展平地址、自动微分、中心差分。`erroneous_force` 的第二项是故意切断导数后的相对误差。改边顺序与改点编号是两件事。
加目录参数还会核对你刚生成的结果。它不调用设备编译器，也不把重新计时的名次作为通过条件。要自己执行单个代码框，从 ch24 将 lab 加入 Python 模块搜索路径，默认用双精度和单线程，关闭第三方设备自动加载。

## 扩大算例并核实真实消费者

```bash
"$p" lab/run.py work/host --full

"$p" -m pip install --target work/frontend --no-deps -r lab/frontend.txt
"$p" -m pip install --target work/mace --no-deps -r lab/mace-extra.txt
"$p" lab/run.py work/full --full --frontend work/frontend --mace work/mace
```

[steps.py](steps.py) 的 host 记录比较三种交付，[layout.py](layout.py) 的 place_cpu 改变边数和副本数。完整命令另运行 [public.py](public.py) 的 cuEquivariance 前端与 [macecase.py](macecase.py) 的两层小模型。只想复核前端可以单用 `--frontend work/frontend`。主环境用 e3nn 0.5.8，模型子进程须优先使用 MACE 0.3.17 的 e3nn 0.4.4，故额外依赖分别装进两个目标目录，由启动器单独安排搜索顺序。不要把两个目录的包一起覆盖主环境。版本清单记录本次 Linux aarch64 实验，若目标平台缺少相应二进制包，请保留实际版本与差异，先按默认小例验收。

签收时查 `public_cpu.variants.requested` 的外层、内层与实际钩子。`mace_cpu.cases` 中检查跳连权重、两个交互层的参数和 24 组训练参数梯度。`rejected.fusion` 是一次被拒绝的请求，不能填上时间。两层网络用随机参数和合成输入，测量服务于接口验证，不能说明模型质量。

## 在匹配的昇腾环境独立运行

切到带 CANN 9.2.1、bisheng、g++、PyTorch 2.10.0、torch_npu 2.10.0.post7 的开发环境，并装入 [主实验依赖](requirements.txt) 所列的 Python 库。不要用 CPU 环境替换目标 PyTorch。确认 `ASCEND_HOME_PATH` 已指向工具包，`PATH` 与动态链接路径已设好。设备源码限定 dav-3510，实测 950DT。只使用已分配的一张空闲卡，将 `ASCEND_RT_VISIBLE_DEVICES` 设为它的单个数字编号，进程内为 0。程序从独立解释器开始，在首次求导前初始化后端。

```bash
python lab/run.py work/build --compile-only
python lab/run.py work/probe --npu --binary work/build/generated --only kernel curvature

python lab/run.py work/card --npu
```

第一行只生成和编译。`--binary` 仅接受由自己检查并构建的目录，包含动态库，不能加载陌生来源。第三、五行仍用先前的 CPU 解释器，可另开终端在相同目录执行。全量设备命令自行重编。它需要有权限使用设备采集工具，输出目录在日志、JSON 和分析报告之外还会保留构建文件与设备轨迹。一次失败后先读同名日志，再用新目录启动。可以用 `--only` 限定以下设备组。

|记录|要看哪里|能推翻什么假设|
|---|---|---|
|kernel|[生成器](generate.py)、[调用处](kernel.py)，保护行、拒绝项、8193 边|一轮线程足够、只读源点也可直接求导|
|board|[三种请求](steps.py) 的数值和完整任务|最短的前向一定给最短训练|
|place_npu|[布局](layout.py) 的 ir、round|读写布局变化没有增加取数|
|fusion|[联合求导](combine.py) 与[完整时钟](fusion.py)|专用调用减少的倍数就是训练加速比|
|consumers|[索引生命周期](consumers.py) 与四帧请求|旧的源表可以无条件跨边序复用|
|curvature|[三种读出](curvature.py) 的 Θ[0,18]|只看程序次数足以判断梯度对错|

[时钟](clocks.py) 中 `first` 是计时流程首轮，之前可能已做数值检查。编译、加载和初始化未计入稳态。`warm` 给出预热轮次，`orders` 保存各轮交错顺序，`samples` 每对是从同一起点到提交、到同步完成的微秒数。以同轮第二项做差后取中位数。CPU 计时进程绑定一个可用逻辑核心。分配增量按峰值、保留输出、释放后相对起点的字节数记录。采集、分配与正式计时各用独立窗口。换设备与线程情况请单列。

## 另有 NVIDIA 设备时

在具有兼容 CUDA PyTorch 2.10.0、cuEquivariance 0.14.0 前端及相应 CUDA 算子包的独立环境中只暴露一张卡，核实工具链与包兼容。请求专用方法而内层未选中时会停止。还需另查设备时间线确认实际核。本章没有 NVIDIA 真机样本，以此入口复验时不能把已有的 CPU 回退时间填到 CUDA 栏。

## 离开实验室之前

对照 [第一份](#data-fusion-json) 与 [第二份](#data-fusion-json) 的 4096 点训练，再用 [四帧记录](#data-consumers-json) 替换单次请求。先按预算删掉放不下的候选，再看剩余结果的时间和误差。若无法说出自己的方案在哪些输入上应该主动退出，移植申请就还没有写完。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-board-json"></a>`board.json` | [run.py](run.py) |
| <a id="data-consumers-json"></a>`consumers.json` | [consumers.py](consumers.py) |
| <a id="data-field-json"></a>`field.json` | [field.py](field.py) |
| <a id="data-fusion-json"></a>`fusion.json` | [fusion.py](fusion.py) |
| <a id="data-host-json"></a>`host.json` | [run.py](run.py) |
| <a id="data-kernel-json"></a>`kernel.json` | [kernel.py](kernel.py) |
| <a id="data-mace-cpu-json"></a>`mace_cpu.json` | [run.py](run.py) |
| <a id="data-place-npu-json"></a>`place_npu.json` | [run.py](run.py) |
