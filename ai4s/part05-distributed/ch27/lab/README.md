# 第 27 章实验手册　对齐两个本地答案

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch27/` 目录执行。使用新目录保存输出，保留 Python 断言。

验收有四件事。表中哪一行属于谁，所需的另一份贡献是否已经合入，错误会先出现在哪里，时钟到哪一步才停。没有加速卡时也可以从头执行第一组实验，再重读随书逐端原件。

## 一　普通主机

保持完整 ch27 目录，从该目录执行。使用 Linux 和 Python 3.12，至少四个可用逻辑 CPU，使用本机回环与 Gloo。每个实验组新建本机进程组与工作目录，不需要另启服务。文件路径必须能被本机各进程共同访问。保留 Python 断言，输出名须为尚不存在的目录。若只可用两个逻辑 CPU，用后面的 --only 先跑双进程项目。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$PWD/work/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py local
```

作者的 CPU PyTorch 是 2.10.0，测试过 aarch64。若安装渠道提供多类轮包，使用与本机兼容、带 Gloo 的 CPU 构建。程序会读取可用 CPU 亲和集合。大输入使用双精度作独立参照，测试程序保留多份候选的输入，主机需给验证过程留足内存，不能依据被测层的张量预算推算整套脚本的资源。先跑局部时可执行下列命令。

```bash
env -u PYTHONPATH "$p" lab/run.py few --only paper placements graph uneven
```

run.py 为每组留下日志、各进程的 JSON、合并件和实验脚本摘要。paper 只用一个进程，直接生成一个文件。其他组中例如 local/graph-work/rank1.json 既是独立原件，也应与 local/graph.json 中 ranks 的第二项一致。单独试一段代码，在 ch27 目录以 `PYTHONPATH="$PWD/lab" "$p"` 打开解释器。

|组名|可以推翻哪种猜想|
|---|---|
|paper|把单张表大小除以卡数，就能证明程序放得下|
|placements|只要本地张量有完整形状，就可以独立做 ReLU|
|graph|发送长度正确就不可能收错点|
|uneven|每个后端都只能按最长分片交换|
|slabs|同样一个数学层只能采用一种分工|
|cache|编号不动，几何数值也能一直沿用|
|mesh|四个进程各自取平均，结果会等于七个有效点的平均|

## 二　领域框架对照

普通环境不要求安装 PhysicsNeMo。要复跑第 27.6 和 27.7 节里调用第三方库的部分，在与正文相同的受测配置中另放两组依赖。extra.txt 与 cloud.txt 是这个导入路径用过的额外轮包，不覆盖核心 torch，也不等于全套训练平台的安装清单。两份组件列表按本次 CPU 环境固定，不为其他架构承诺轮包可得。使用支持这些轮包的平台，在有可用包源时执行。

```bash
mkdir -p work/pn
for d in extra cloud
do
  env -u PYTHONPATH "$p" -m pip install --only-binary=:all: --no-deps --target "work/pn/$d" -r "lab/$d.txt"
done
env -u PYTHONPATH "$p" lab/run.py more --physics work/pn --only shard library
```

如果可用的普通环境缺少本机已经提供的其他依赖，先检查组日志中的具体导入位置。这里固定核对 2.2.2 的实际路径。在本机纯主机后端，shard 中传入显式分片表的三种分法都成功。自动推断处与 library 的列表式交换保留两项失败。换到其他版本可能不再失败，此时保留版本和调用记录，重新核对是否真的进入原来的路径，不要在程序里人为制造报错。只需要查随书数据时，可以跳过本组。

## 三　两端和四端的昇腾实验

开发会话加载与现有安装相符的运行库，保留上面的工作目录、缓存和 CPU 解释器变量 p。python 使用有 torch_npu 的独立解释器。作者环境为 Ascend950DT_9582，CANN 9.2.1、torch_npu 2.10.0.post7、torch 2.10.0+cpu，显式载入后端，关闭矩阵 HF32。首次使用时在自己的调度环境确认设备已分配且空闲，ASCEND_RT_VISIBLE_DEVICES 只填本作业可用的两个或四个物理编号，以逗号分开。脚本的 rank 映射到所列设备的逻辑顺序。

```bash
python lab/run.py accel --npu --physics work/pn
```

四张卡时包括 device_mesh。其余组只使用所列设备的前两张。只有两张卡时跳过四进程训练，不能据此称做过四卡检查。没有可用的可选库时省略 --physics work/pn，device_graph 仍做手写单表的前向、反向和错误次序。每个进程只在本机打开由本次脚本创建的 FileStore。双卡进程组和四卡进程组由不同进程建立。不要把这套脚本当作跨节点复验。

有需要可以只选一组，例如 `python lab/run.py route --npu --only device_placements device_uneven`。device_trace 需要可用的性能采集组件，其窗口含显式结束等待，用来指认工作。计时以单独的未采集组为准。首次使用的时间是当前进程内该程序的第一笔，运行库和进程组本身已有可能预热。遇到版本不符或异常，先看相应日志与组内状态，保留程序和版本，不能忽略某一端失败直接继续比较。

## 四　两个额外的诊断实验

这两个程序有独立的进程组，直接给它们分配同机两张 950DT。确保 ASCEND_RT_VISIBLE_DEVICES 只列这两个编号。meter 用到当前版本的内存历史接口，counter 需要性能采集。它们都把结果写入参数中指定的新目录。

```bash
python lab/meter.py stages 271 2 --npu
python lab/counter.py counts 271 2 --npu
```

meter 按阶段强制等待，单独留存分配和释放事件，只保留进程内的序号，不保留实际地址。counter 在五种分割下先用实际输出核对两端，再查设备事件的 count。断言和读取字段都针对本章验证的版本。不要由其中一个事件独立推算链路带宽。

## 五　复核签字

两套正式轮次的种子为 271、272，默认用 271。run.py 用 --seed 更换。以本文的 17、21、13 轮等口径为准，若自行改变轮数，还要相应更新校验程序。新的测量允许有不同胜负。lab/admit.py 读取两套随书成绩，想让自己的数据参与决策，调用 decide 并显式传入两份新 device_slabs.json 的内容。不要将单端最优、中位数的平均或多组的最好值冒充同一请求。

最终的报告至少给出一张全局与两端的数值对照，一项能抓住故意错误的负例，一份谁向谁送什么的清单，以及一个会令你撤回建议的条件。

## 用两轮新测量评审

本章的候选选择程序按相同逻辑名读取两轮数据。将两次独立实验的输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-counter-json"></a>`counter.json` | [counter.py](counter.py) |
| <a id="data-device-cache-json"></a>`device_cache.json` | [run.py](run.py) |
| <a id="data-device-graph-json"></a>`device_graph.json` | [run.py](run.py) |
| <a id="data-device-mesh-json"></a>`device_mesh.json` | [run.py](run.py) |
| <a id="data-device-placements-json"></a>`device_placements.json` | [run.py](run.py) |
| <a id="data-device-slabs-json"></a>`device_slabs.json` | [admit.py](admit.py) |
| <a id="data-device-uneven-json"></a>`device_uneven.json` | [run.py](run.py) |
