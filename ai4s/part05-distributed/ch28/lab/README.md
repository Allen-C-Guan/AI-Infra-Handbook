# 第 28 章实验手册　一次只换一个分区条件

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch28/` 目录执行。使用新目录保存输出，保留 Python 断言。

下文从仓库中的 ch28 目录运行。所有命令以 Linux、Python 3.12 为例。手册中的实验只用公开结构和合成数值。没有设备的读者也能重放正文的全部 Python 片段。

## 一　检查两端是否在算同一件事

普通 CPU 路线至少给两个逻辑 CPU，使用 Gloo 和本机 FileStore。保持断言开启。给缓存留出独立的本地目录，先装普通依赖。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py local
```

local 内的 lesson 是不启动通信的地址推演。small、balance、project、motion、lease 每组有各自的两个进程。先核自己一端的 rank0.json，再用 rank1.json 核真实收件顺序。比如 local/small-work 内的两份文件与 local/small.json 中的 ranks 应逐项相同。首次试验可用 `python lab/run.py few --only lesson small motion`。运行的解释器要与安装依赖时一致。

|先读哪个文件|从哪一个数开始|哪一项可以让建议失效|
|---|---|---|
|plans.py|全局边号 9|打包位置相同，原边权却不同|
|exchange.py|点 2 的输入反馈 23.5|把点梯度与边权梯度一起去重|
|balance.py|hot 的 147456 与 32768|另一端早就结束但还在等|
|project.py|32 列先投成 128 列|减少矩阵乘行数会放大取行工作|
|motion.py|点 3 的 [8,103]|邻居变了，有向边数仍是 14|
|lease.py|输入和最终都按点数均分|只量中间最快的一步而略去往返|

只运行其中一段正文，在 ch28 内用 `PYTHONPATH="$PWD/lab" "$p"` 打开解释器。交互页最下方的原件查看器也可离线查数。

## 二　按真实构图结果重新分配

本节不需要神经网络权重。两份公开构图源码必须保持指定版本。sources.py 下载它们，并按已登记的 SHA-256 校验后写入一个新目录。断网环境可由本地已有相同提交的仓库目录直接替换命令中的 work/wx，目录下应能找到 weathernext/utils。脚本会复查实际导入文件来自这里。

```bash
env -u PYTHONPATH "$p" -m pip install -r lab/globe.txt
env -u PYTHONPATH "$p" lab/sources.py work/wx
env -u PYTHONPATH "$p" lab/globe.py worldtest work/wx 4
env -u PYTHONPATH "$p" lab/atlas.py worldtest worldtest/atlas.json
```

globe 的末参数是本地工作进程数。原件用 6，独立复验用 4。全球查询消耗的内存多于最后两列编号表，给本机预留足够内存。网格到格点分纬线批次查询，每行三个角点。worldtest/edges.npz 只在复建时保存完整表，供直接核验。随书给出实际计数、行分布、边数组摘要、判定线附近七对的距离差。即使本机恰好查得相同的总数，也要比对两端的编号。不同工具版本、精度或面选择可能改变部分索引。

四分区对照使用 PyMetis 2025.2.2 的本地构建，可能需要 C++ 工具链、Python 开发头和构建依赖。作者平台是 aarch64。constraints.py 的三列辅助程序基于该固定版 C 接口，要求 64 位 idx_t、导出 METIS_PartGraphKway 与 METIS_SetDefaultOptions。手册不要求通过改名或冒充位宽来绕过检查。想复验这一组时应使用兼容构建，先让一列权重的基准和库封装相符。若轮包未导出所需符号，可另在独立目录尝试由同版本源码构建。

```bash
env -u PYTHONPATH "$p" -m pip install --no-binary=pymetis --no-deps --target work/metis pymetis==2025.2.2
PYTHONPATH="$PWD/work/metis" "$p" lab/atlas.py worldtest worldtest/atlas.json
```

仅在此前未生成该目标文件时用上面最后一行。核对 13 种方案的阶段最大值、远端行数和原始切边。METIS 控制目标在中间的无向网格上验证，不能把它的目标值代替三阶段通信量。

## 三　从已安装框架取证

这一条路独立于上面的全球构图。用没有装入 torch-sparse 与 pyg-lib 的普通环境作为第一次探针。另给第二次探针提供与 Python、架构、PyTorch 完全对应的 CPU 插件。实测读者环境为 PyTorch 2.10.0 的 Linux aarch64 CPU 构建，其他后端选相匹配的公开轮包。

```bash
env -u PYTHONPATH "$p" -m pip install -r lab/pyg.txt
env -u PYTHONPATH "$p" -m pip install --target work/pyg --no-deps --only-binary=:all: --no-index --find-links https://data.pyg.org/whl/torch-2.10.0+cpu.html -r lab/plugins.txt
env -u PYTHONPATH "$p" lab/run.py check_graph --pyg work/pyg --only bare pyg
```

bare 允许记录未找到分区后端的错误，pyg 要求真实完成原生分区，保留十二条原边的导出与交叉复核。程序只读取本次自己生成的分区文件。不要把同时改变后端与切口的结果当作负载均衡实验。

若要重现本机 PhysicsNeMo 的构造边界，再准备以下两个目录。两份附加依赖清单只针对这里实际走过的导入和构造路径，不是安装整个训练平台的办法。首次使用需有可访问的软件源，并在同一环境先完成 PyG 的基础安装。

```bash
mkdir work/pn
env -u PYTHONPATH "$p" -m pip install --no-deps --target work/pn/extra -r lab/physics.txt
env -u PYTHONPATH "$p" -m pip install --no-deps --target work/pn/cloud -r lab/cloud.txt
env -u PYTHONPATH "$p" lab/run.py modelcheck --model work/pn --only model
```

本例明确保留了 2.2.2 对 PyG 多分区构造的拒绝。若新版本允许执行，应从头核实实际图后端和训练能力，不能把条件变化当成旧结论必然错误。只读文中记录时可以跳过全部可选依赖。

## 四　两张昇腾卡的独立实测

开发会话加载相应运行库，python 使用 torch_npu 解释器，p 仍指普通主机解释器。测试机器是两张同机 Ascend950DT_9582，PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、CANN 9.2.1，显式导入扩展，关闭矩阵 HF32。按自己的任务配额确认两张空闲设备，将 ASCEND_RT_VISIBLE_DEVICES 设为对应的两个物理编号，以逗号分开。程序按逻辑编号 0、1 工作。trace 另需可开启采集的开发环境。

```bash
python lab/run.py card --npu --seed 281
```

换到第二套正式次序用 --seed 282 和另一目录。启动前保留断言与独立进程。只有部分设备能力时可单独运行 `python lab/run.py duo --npu --only device_small device_motion`。任何一端失败，先保留两端日志与调用版本再处理，不要把另一个进程尚未完成的结果记入表。主表首调与每轮起止都有记录。时间线插入了额外等待，采集又是另一组进程。两者各服务一个问题，都不能顶替未采集的完成时钟。

## 评审交付

review.py 默认重放随书数据。读者使用自己的两套文件时，将两份已加载的同名 JSON 传给 recommend。先给出计划是否已建、状态从哪里来、结果要归还谁、可以保留几步，再看逐轮差。新时钟可以改变推荐。支持更长的复用期需要另测，不要给未测过的请求填上估计成绩。

## 用两轮新测量评审

本章的候选选择程序按相同逻辑名读取两轮数据。将两次独立实验的输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-atlas-json"></a>`atlas.json` | [atlas.py](atlas.py) |
| <a id="data-device-balance-json"></a>`device_balance.json` | [balance.py](balance.py) |
| <a id="data-device-motion-json"></a>`device_motion.json` | [motion.py](motion.py) |
| <a id="data-device-project-json"></a>`device_project.json` | [project.py](project.py) |
| <a id="data-device-small-json"></a>`device_small.json` | [run.py](run.py) |
| <a id="data-global-json"></a>`global.json` | [globe.py](globe.py) |
| <a id="data-model-json"></a>`model.json` | [run.py](run.py) |
| <a id="data-pyg-json"></a>`pyg.json` | [run.py](run.py) |
| <a id="data-small-json"></a>`small.json` | [run.py](run.py) |
| <a id="data-trace-json"></a>`trace.json` | [run.py](run.py) |
