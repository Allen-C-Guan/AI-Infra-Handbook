# 第 17 章实验　一次能保留原图的投影改写

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch17/` 目录执行。使用新目录保存输出，保留 Python 断言。

先验证每次取行是否来自同一份节点值，再查看图、梯度和独立内存窗口。所有试验按输入已在手、结果有人验收来组织。

## 选择一条路线

|输出|做什么|能回答什么|
|---|---|---|
|[guard](#data-guard-json)|默认 CPU，含图变换和故意拒绝|21 项静态用例、动态请求序列、非法编号、孤点污染|
|[spectral](#data-spectral-json)、[paths](#data-paths-json)|默认 CPU，三种实信号长度与分段张量积|行列布局、克隆、复数梯度、系数存储、基底与合并|
|[native](#data-native-json)|CPU 加 --lower|包装程序、内核、别名和分配窗口|
|[cpu](#data-cpu-json)、[npu](#data-npu-json)|各自加 --timing|交错测单个边仿射层，基线与改图只改变投影位置|
|[large](#data-large-json)、[largege](#data-largege-json)|各自加 --large|真实 60 万条边的已预热窗口|
|[cold_base](#data-cold-base-json)、[cold_fx](#data-cold-fx-json)、[tile](#data-tile-json)|昇腾加 --large|各自独立进程测首调、释放、再次调用和分块交付|
|[device](#data-device-json)|--npu|单层实际收到的重载、提交节点和同步窗内的设备任务|
|[learning](#data-learning-json)、[complete](#data-complete-json)|CPU 加 --full|完整模型、参数与优化器恢复、分段重算。再加 --lower 执行整网原生编译|
|[whole_npu](#data-whole-npu-json)|--npu --full|完整模型的单卡转换停止点与两条可训练路线|

每次为新试验取一个不存在的目录。驱动默认不联网、不选卡、不改存档。子进程按任务分别保留日志。包括编译和设备导出时，请为诊断与运行时缓存预留磁盘空间。原尺寸试验需额外数 GB 主机内存，按自身余量选择。不要使用 Python 的 -O。

## 独立配置环境

进入 ch17。以 Linux aarch64、Python 3.12 和 CPU PyTorch 2.10.0 为例，以下将受控输出放在当前目录。基础环境只需 [requirements.txt](requirements.txt)。硬件观察与生成代码可能因系统、打包和后端版本改变。

```bash
mkdir -p .work/home .work/cache .work/tmp
export HOME="$PWD/.work/home" XDG_CACHE_HOME="$PWD/.work/cache" TMPDIR="$PWD/.work/tmp"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv .work/py
py="$PWD/.work/py/bin/python"
"$py" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install -r lab/requirements.txt

"$py" lab/run.py local --lower
```

完整真实模型额外使用 [full.txt](full.txt) 和 torch-scatter 2.1.2。CPU 示例按 PyTorch ABI 编译扩展，缺少头文件时须先配好本机 C++ 与 Python 开发环境。不要把 CPU 扩展的测试结果当成已为 NPU 实现专用内核。当前模型的 sum 路径通过 PyTorch scatter_add_ 执行。作品中用到的是 PhysicsNeMo 的 MeshGraphNet 部分，实际版本摘要由学习与整网脚本保存。

```bash
"$py" -m pip install torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install -r lab/full.txt setuptools wheel
MAX_JOBS=2 CFLAGS="-O1 -g0" CXXFLAGS="-O1 -g0" FORCE_ONLY_CPU=1 "$py" -m pip install --no-build-isolation torch-scatter==2.1.2
"$py" -m pip check
"$py" lab/run.py synthetic --full --lower
```

公共记录可另取 [圆柱绕流验证文件](https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/valid.tfrecord)，约 1.36 GB，不随压缩包分发。[mesh.json](mesh.json) 给出整份 SHA-256 与首网格摘要，[静态解析器](cylinder.py) 来自本书第 15 章，仅解码所需原始字段。随机参数与四步回写只试软件等价，未做预测质量评测。

## 记录在哪里结束

- [原生 CPU](observe.py) 的 wrapper 以生成的 call 起始处重新编号。trace 包含选定的调用与形状，delta 另按同一窗口中全部张量分配事件计。分配报告不覆盖系统全部内存。输入和输出在窗口外仍可能存在。
- [计时](series.py) 的 us 与 first 取两次相对读数，单位 μs，分别到主机返回和同步完成。CPU 固定一个逻辑核。原始 CPU 探查与另一项大表测试共用核心，保留在工作区的预试区，正式表换到单独的 18 号核心。整网 CPU 用 24 号核心。候选共处一个进程，首次调用只作启动线索。CPU 整网第一次生成诊断文件按实际首次归属登记，不能当成无诊断独立冷启动。
- [整网设备](full_device.py) 的 first_ms 含第一次编译，timing.first 是另一段测量的第一次调用。训练失败保留进入的重载与原因。完整网络使用单独的 512 点样本，四次端点读取只在确认模型结构和外部范围后规范。单层读取对照见 [route.py](route.py)。其他图不可直接套用此处的封闭程序。
- [冷进程](resident.py) 与 [八批](tile.py) 每次另起进程，重置统计不能清空已经活跃的分配。检查首调能否容纳，使用输入已就绪后的增量。再次调用以释放第一次输出后的值为基线。
- [频域](spectral.py) 的分配只观察准备输入和 bmm 的边界，数值和导数另外走整条往返。[分段张量积](paths.py) 留出独立副本，验证系数在本版本中是否发生更改。它使用 CPU 参考求值与 PyTorch 导数。

复查时先比较数值与有效输入，再比较图和事件。若原本停止的重载在新版本得到支持，请保留新结果，重查转换器和任务。实验要解释的是哪一个条件让决策改变。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-cold-base-json"></a>`cold_base.json` | [run.py](run.py) |
| <a id="data-cold-fx-json"></a>`cold_fx.json` | [run.py](run.py) |
| <a id="data-complete-json"></a>`complete.json` | [complete.py](complete.py) |
| <a id="data-cpu-json"></a>`cpu.json` | [run.py](run.py) |
| <a id="data-device-json"></a>`device.json` | [device.py](device.py) |
| <a id="data-guard-json"></a>`guard.json` | [guard.py](guard.py) |
| <a id="data-large-json"></a>`large.json` | [run.py](run.py) |
| <a id="data-largege-json"></a>`largege.json` | [run.py](run.py) |
| <a id="data-learning-json"></a>`learning.json` | [learning.py](learning.py) |
| <a id="data-native-json"></a>`native.json` | [run.py](run.py) |
| <a id="data-npu-json"></a>`npu.json` | [run.py](run.py) |
| <a id="data-paths-json"></a>`paths.json` | [paths.py](paths.py) |
| <a id="data-spectral-json"></a>`spectral.json` | [spectral.py](spectral.py) |
| <a id="data-tile-json"></a>`tile.json` | [tile.py](tile.py) |
| <a id="data-whole-npu-json"></a>`whole_npu.json` | [run.py](run.py) |
