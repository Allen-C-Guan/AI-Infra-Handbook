# 第 32 章实验手册　从一份请求查到下一次更新

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch32/` 目录执行。使用新目录保存输出，保留 Python 断言。

你要检查两个程序是否仍把同样的四帧交给同一次参数更新。先在本地核对读块和顺序，再选择是否做设备测量。工作目录为仓库中的 ch32。程序只操作指定的新目录。原始气温切片已随书保留，复算不依赖远端数据服务。

## 一　从同一份气象切片开始

作者环境为 Linux aarch64、Python 3.12、GNU timeout。普通实验至少留五个可用 CPU 核，保留 Python 断言。首次安装需要包源。先把受控缓存与输出放在工作目录。

```bash
mkdir -p work/{home,cache,tmp,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/quick --only field blocks
```

要自己运行正文片段，先在本章目录用 `PYTHONPATH="$PWD/lab" "$p"` 打开解释器。模块名 orders、field 等只在这组示例中使用。

[air.json](air.json) 是 xarray 的 air_temperature.nc 的开头 96 帧、前 24 行、前 48 列，原始有符号整数按小端字节记，附时间轴、坐标、比例因子与摘要。[原始文件](https://raw.githubusercontent.com/pydata/xarray-data/a35297e9da2cc99c811014f0c8a4297345a5c28d/air_temperature.nc) 为 xarray 示例库固定提交的 NCEP 再分析气温。数据由美国科罗拉多州博尔德的 [NOAA PSL](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) 提供。人工遮罩只在 field.py 内应用。若选做来源核查，将固定原件保存为 work/air.nc，运行下列命令，然后核对 raw_sha256、hours、lat、lon、factor。压缩库变化可能影响编码文本。

```bash
env -u PYTHONPATH "$p" lab/extract.py work/air.nc work/slice.json
```

## 二　一次只改一个条件

```bash
env -u PYTHONPATH "$p" lab/run.py work/full --seed 323
```

用新目录重跑，或用 --only 选择表中项目名。未选择 blocks 而后续实验需要文件时，程序会自行生成。启动器用一个子进程完成每项，单项上限 600 秒，超时后留 8 秒终止宽限。主机测量轮次与单独采集不要同时争用同一组 CPU。

|项目|输入与检查|超过哪些条件必须重新验证|
|---|---|---|
|field|核 731 份合法训练键和末帧分母，另查人工洞|不同数据源、时效、统计范围和有效规则需重建清单|
|blocks|按真实 HDF5 块地址匹配 FileIO 读取，Zarr store 与解码器另计|匹配以本实验定长、完整过滤器块为前提。不同读取合并方式要重写分析器|
|orders|单句柄读取，按四种范围排序并恢复|读到的摘要一致不代替逐步参数对照|
|pipeline|比较 15 个 worker、预取和布局组合，首次、后四轮、另一次核验|普通主机用 fork，每个工作进程自己打开文件。CPU 亲和与 PSS 取自 Linux|
|resume|记录第 5 次更新时的游标，重建进程，另用 80 ms 人工暂停|按序单轮、无梯度累积，不模拟主机掉电。乱序到达的第一批可随调度改变|
|cost|同一文件位置表与相同切片重建，交错试八条路径|仅对自己创建的试验文件发出 DONTNEED。mincore 只给本机页驻留快照|

实验保留每轮记录。pipeline 的 records 每行按顺序是读取者序号、索引发出、首个样本开始、拼批开始、拼批完成、取数时长和、整理时长和、样本与拼批等工作的 CPU 时间、next 开始、next 返回、参数完成、发出的批数、可选的排序起止与 CPU 时间。时间字段为 ns，单调时钟只在这台主机上相减。memory 记录 PID、允许核、RSS 与 PSS 字节。第一次与末轮的取样在该轮计时结束后。加载测量包含诊断代码与额外参考数组，不能外推大规模作业绝对容量。

## 三　可选的作者索引核查

不需要下载作者训练数据。另安装 accelerate 1.12.0，取 [固定版本的 base.py](https://raw.githubusercontent.com/camlab-ethz/poseidon/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/base.py) 到 work/base.py。脚本只在摘要核对通过后导入并实例化该文件中的类。传入两条示例轨迹，分别验证五种时间配置。默认验证仅对照已保存的 [poseidon.json](#data-poseidon-json)。

```bash
env -u PYTHONPATH "$p" -m pip install accelerate==1.12.0
env -u PYTHONPATH "$p" poseidon_check.py work/base.py work/pairs.json
```

## 四　从页锁定到计算流

设备运行需要另一个已经配置好后端的 Python，且有 h5py、NumPy、Zarr v2、NumCodecs、psutil。先确认物理设备分配、空闲状态、CPU 亲和与本机采集权限。作者将单卡映射到进程内 0 号，设备数据为 Ascend 950DT，物理 4，CPU 112–127，PyTorch 2.10.0+cpu 配 torch_npu 2.10.0.post7。实际环境见原件中的 environment 和 npu.txt。请按自己的分配设置 NPU_ID 与 NPU_PYTHON。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID:?one assigned card}"
export ASCEND_WORK_PATH="$PWD/work" ASCEND_PROCESS_LOG_PATH="$PWD/work/logs"
ulimit -c 0
"${NPU_PYTHON:?configured device Python}" lab/run.py work/board --device npu --seed 323
```

handoff 先对已备好的输入测试六条路径，再在六个完整作业里计入真实加载器、传输和更新。设备端采用 spawn 启动读取进程。elapsed 依次为迭代器准备、最后一次主机提交与最终同步相对整轮开始的微秒数。ns 是逐批的取数、准备、复制提交和更新提交纳秒数，不能直接当作设备时长。spotlight 另作三次独立采集，每组用六批，先预热再记录。设备明细表和 trace 的显示原点不同，使用 device_zero_minus_host 对齐同一份采集里的设备任务。

CUDA 入口只跑 handoff，要求设备 Python 安装可用的 CUDA 版 PyTorch。设置分配给自己的 GPU_ID 与 CUDA_PYTHON，另在目标机上采集设备事件。作者环境没有执行此路径，不能把昇腾结论直接迁移过去。

```bash
export CUDA_VISIBLE_DEVICES="${GPU_ID:?one assigned GPU}"
"${CUDA_PYTHON:?configured CUDA Python}" lab/run.py work/gpu --device cuda --seed 323
```

最后，先核本轮每个键的归属和时刻，再看首轮与后续轮次。一次迭代器开始读，不等于一次参数更新已经使用了那批样本。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-blocks-json"></a>`blocks.json` | [blocks.py](blocks.py) |
| <a id="data-cost-json"></a>`cost.json` | [cost.py](cost.py) |
| <a id="data-field-json"></a>`field.json` | [field.py](field.py) |
| <a id="data-handoff-json"></a>`handoff.json` | [handoff.py](handoff.py) |
| <a id="data-orders-json"></a>`orders.json` | [orders.py](orders.py) |
| <a id="data-pipeline-json"></a>`pipeline.json` | [pipeline.py](pipeline.py) |
| <a id="data-poseidon-json"></a>`poseidon.json` | [run.py](run.py) |
| <a id="data-resume-json"></a>`resume.json` | [resume.py](resume.py) |
| <a id="data-spotlight-json"></a>`spotlight.json` | [spotlight.py](spotlight.py) |
