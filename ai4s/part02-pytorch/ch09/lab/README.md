# 第 9 章复验　从一条边查到两份梯度

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch09/` 目录执行。使用新目录保存输出，保留 Python 断言。

进入 ch09，先读 [data.json](data.json)。训练小图的原生、PyG 与 DGL 证据分别由不同程序从这一份文件生成。所有受测程序都用单线程 CPU 执行。小图为 FP64，导出和压力测试为 FP32，非线性投影为 FP64。

## 入口与隔离环境

单独建环境时，下列示例适合有相应 Python 与可用 CPU wheel 的 Linux。两套环境隔离。DGL 1.1.3 应使用和它匹配的 Python、PyTorch 及依赖构建，不要直接覆盖主环境。参考机器为 AArch64。依赖见[主环境](requirements.txt)和[DGL 环境](dgl-requirements.txt)。

```bash
mkdir -p .cache/tmp
export HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 DGLBACKEND=pytorch
python3.12 -m venv .env
.env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
.env/bin/python -m pip install -r lab/requirements.txt
python3.10 -m venv .dgl
.dgl/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
.dgl/bin/python -m pip install -r lab/dgl-requirements.txt
export DGL_PYTHON="$PWD/.dgl/bin/python"
.env/bin/python lab/run.py trial --dgl-python "$DGL_PYTHON"
```

只准备主环境时，取消设置 DGL_PYTHON，不给 run.py 传 --dgl-python。版本变化可能改变调用次序、模板、私有接口与内存事件。严格核查失败时先比对原始差异，不能用汇总通过替代。

## 从哪个文件开始查

| 证据 | 复查目标 |
|---|---|
| [edges.py](edges.py) 与 [edges.json](#data-edges-json) | 每条边的原始标识、两套编号、排序逆映射、平行边和全空行。手算参照独立于张量实现 |
| [pyroute.py](pyroute.py) 和 [dgroute.py](dgroute.py) | A、B、AB、BA。比较[普通与稀疏入口](#data-pyg-json)、[内置与 UDF](#data-dgl-json)，两套环境不作时间排名 |
| [observe.py](observe.py) | 钩子保存、读取、Python 入口和 profiler 子事件分开查。回调只记元数据。记录在 Python 可见的范围，C++ 内部还要核对源码 |
| [pressure.py](pressure.py) 与 [pressure.json](#data-pressure-json) | 只追同一个 PyTorch 运行环境的单次增量，split 为进入反向前的事件数，stops 为释放输出、梯度前的位置。ops 是另外一次执行的操作观察，依次记录阶段、操作、当前反向节点、布局、形状 |
| [sampled.py](sampled.py) 与 [一阶记录](#data-sampled-json) | 结构必须规范。用原始值梯度与数值差分拒绝漏项。明确检验不支持更高阶的范围 |
| [nonlinear.py](nonlinear.py) 与 [投影记录](#data-nonlinear-json) | 两份输出、四类梯度。比较 4,096 行的拼接与先投影，再查错误偏置和激活位置 |
| [handoff.py](handoff.py) 和 [导出记录](#data-export-json) | PyTorch 严格导出按边和按行的两个入口。make_fx 另记原位与功能化的差异 |
| [compare.py](compare.py) 与 [首轮](#data-compare-json)、[另一进程](#data-compare-json) | 比较四帧工作的首轮、三轮预热后的 21 轮交错顺序、微秒和配对差。出版基础种子 1809、1909，新一轮默认 2909。ordered 的范围排除上游整理与梯度复位 |

## 额外环境

[backend.py](backend.py) 在配套 torch_npu 2.10.0.post7 环境单独执行 `python lab/backend.py trial/backend.json`。核对[当前登记与直接转换记录](#data-backend-json)。直接转换只向本地转换器送元数据，不执行设备计算。默认复跑不导入这个扩展。

[单设备程序](device.py) 的 cpu 分支随读者套件执行。针对已分配并可单独使用的逻辑设备，可使用 `python lab/device.py npu:0 trace_npu` 或 `python lab/device.py cuda:0 trace_cuda`。它只给普通张量的两条最小路线准备单设备观察。输入在采集前准备好，前向与反向分别同步，最后核验读回。保留第一项失败位置、框架与驱动配置、真实关联的设备任务及原始日志。若上游已经采用 PyG、DGL 或编译图，还要重新确认实际模型经过的入口。本章没有真机性能结论。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-compare-json"></a>`compare.json` | [compare.py](compare.py) |
| <a id="data-dgl-json"></a>`dgl.json` | [run.py](run.py) |
| <a id="data-edges-json"></a>`edges.json` | [edges.py](edges.py) |
| <a id="data-export-json"></a>`export.json` | [run.py](run.py) |
| <a id="data-nonlinear-json"></a>`nonlinear.json` | [nonlinear.py](nonlinear.py) |
| <a id="data-pressure-json"></a>`pressure.json` | [pressure.py](pressure.py) |
| <a id="data-pyg-json"></a>`pyg.json` | [run.py](run.py) |
| <a id="data-sampled-json"></a>`sampled.json` | [sampled.py](sampled.py) |
