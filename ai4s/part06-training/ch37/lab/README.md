# 第 37 章实验手册　复算一次达标时间

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch37/` 目录执行。使用新目录保存输出，保留 Python 断言。

第一组只读公开系统事件，用标准 Python 就能完成。第二组在独立主机上建设数值参照，第三组检查真实单卡图和双端交换。全部模型操作使用合成通用张量。计时条款、官方论文与合成假设分别见资料说明。

## 一　没有设备也可以重建十轮

进入本章目录后在 ch37 中运行。建议使用 Linux、Python 3.12、GNU timeout。全部新输出使用新目录，首次运行建立隔离缓存。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 lab/replay.py work/score.json
python3.12 lab/weather.py work/weather.json
python3.12 lab/run.py work/short --events
```

公开事实在 public.json，逐行只摘取需要的字段。每份保留对应的原始文件散列和行号。replay.json 的 origin 是原始时间戳，train、eval 和 parts 已减去该轮起点，单位为毫秒。train 保留越过正式停止点的完整末段，parts 才是裁过的分区。weather.json 的单位为课堂假设的秒。两类记录不能混加。

若要独立核对公开数据，可以提供 hpc_results_v3.0 在 dfea490b1e7b6545eb5c8b7a4ff9b05021cba098 的本地目录，也可以选择联网下载这一份系统清单与十份纯文本事件，数据进入指定的新目录。下面选用后者，随后可离线重复提取。

```bash
python3.12 lab/extract.py work/raw --fetch
python3.12 lab/extract.py work/raw
```

这个检查不会运行外部模型，也不需要权重。

## 二　主机、数值参照和独立天气指标

```bash
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/host --seed 374
```

需要两个可用逻辑核，Gloo 用回环和本地文件建立进程组。每批有独立日志，最长 780 秒，终止宽限 12 秒。保留断言。用 `PYTHONPATH="$PWD/lab" "$p"` 单独运行正文中读记录的代码。

如需实际调用 WeatherBench 2，使用独立的环境和已经过审的固定提交源码，下面假设它位于 work/weatherbench2，含子目录 weatherbench2。提交为 87a0abd2c86cf54471757d9b23e1a53a282f2861。普通验证已有 wb.json，能离线比较两种开方顺序，不要求安装这一组包。

```bash
python3.12 -m venv work/weather
j="$PWD/work/weather/bin/python"
env -u PYTHONPATH "$j" -m pip install -r lab/weather.txt
env -u PYTHONPATH "$j" lab/compare_weather.py work/weatherbench2 work/wb.json
```

两个环境的输入都是当前版本构造的误差数组。亲手把某一条纬带的误差放大一倍，再按面积和按格点计两次。不要将课堂门槛当作公开天气榜单的目标。

## 三　单卡重放与双卡执行

独立设备环境需要本机驱动、CANN、HCCL、采集与图捕获能力，以及匹配的 torch 2.10.0 和 torch_npu 2.10.0.post7。先配置设备运行环境，再设置工作目录与缓存。本次只用单机两张昇腾 950DT，下面为本机物理编号及核范围，请按独占空闲资源替换。设备命令里的 python 指该环境。

```bash
npu-smi info
npu-smi info -t topo
export HCCL_NPU_SOCKET_PORT_RANGE=auto
ASCEND_RT_VISIBLE_DEVICES=4,5 LESSON_CPU_RANGES=112-127,128-143 \
  taskset -c 112-143 python lab/run.py work/card --seed 374 --npu
```

local 在一张卡上运行，用同一条合成链对照即时、原位重放、输入拷入、交付独立结果。axis 在两个进程中运行，切换布局，并有两个独立的错误分支。额外峰值是相对输入已准备好的起点，图准备另列。保留 pair/work0、pair/work1 下的采集目录以便重新提取原始 CSV 和事件。device.py 在本版本按屏障识别三个窗口，只求设备通信事件与 BatchMatMulV3 的时间交集。统计不能直接推到不同库版本。

first 与 second 的种子分别为 371、372。每套主机四项与设备两项，另带公开事实、WeatherBench 2 实测、脚本摘要、拓扑与原始计时。提交和同步完成分别保留微秒，独立记录首次、预热和交错次序。双端按每轮较大值再取中位。设备交集计数仅作诊断，不和无采集变体合并计时。

给同一个任务重新排序时，先检查到达的是同一份质量结果。主机重建的分钟、单卡测得的微秒、合成队列里的秒各有独立定义。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-wb-json"></a>`wb.json` | [run.py](run.py) |
