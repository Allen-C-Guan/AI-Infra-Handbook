# 第 45 章　独立重建、损坏测试和新一轮复验

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch45/` 目录执行。使用新目录保存输出，保留 Python 断言。

建议使用本地 Linux、Python 3.12，保留断言。新作业写到单独目录，不覆盖 first、second 和 recheck。所有输入均为本章合成数据。

## 一　只用标准库

```bash
mkdir -p work/{tmp,home,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3.12 lab/ledger.py > work/demo.json
```

先读[协议](plan.json)、[首批冻结](#data-freeze-json)和[最终表](#data-score-json)的每个字段，再查[重放代码](score.py)。h 是主机，d 是单卡。blocks 每个进程一项，列顺序稳定、动态。t0 与 t1 是两条路径的混合代表时间，单位微秒。saving 与 dynamic 都按时间缩短为正，动态项出现负数表示退化。worst 从零起算，lo、hi 是成对重采端点。ledger 是独立的教学数字，与实测分列。

## 二　主机和负例

```bash
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/new --seed 464

env -u PYTHONPATH "$p" lab/misread.py work/bad.json

env -u PYTHONPATH "$p" lab/audit_clock.py work/clocks
```

[运行入口](run.py)创建父进程与一个工作子进程，收到的目录应尚不存在。[候选程序](candidate.py)用于全部方法。451 至 454 为首批，461 至 463 是换宽度、程序副本和输入的确认批。其他种子走 512 列，registered 为假，不会并入原统计。新的测量建议另开协议并保留新一套摘要。

报告的 config 中 launch、entry、loaded、inputs_ready 依次为父进程准备启动、子进程入口、框架准备以及参考与输入准备完成。每项的 start、post、end 都是同机单调时钟纳秒，us 为端点差的微秒，peak 是相对起点的新增活跃设备字节，主机为空。first 含 12 个组合各一次。warm 为 3×12，rounds 为 9×12，列表位置保留执行次序。new 只换一份新宽度的稳定组，六条实现依次执行。所有结果要求全部帧正确，正式计时统计仅取 rounds，各阶段的 timeout 都保留。

## 三　分离选择与确认

先跑四个主机进程，冻结候选。再运行确认批。`score.py` 只读当前平台的数据。更换平台后重复下面的过程，设备端要使用配套解释器。

```bash
mkdir -p work/first work/second
for i in 451 452 453 454
do
  "$p" lab/run.py "work/h$i" --seed "$i"
  cp "work/h$i/report.json" "work/first/h$i.json"
done
"$p" lab/score.py --first-only > work/freeze-h.json
for i in 461 462 463
do
  "$p" lab/run.py "work/h$i" --seed "$i"
  cp "work/h$i/report.json" "work/second/h$i.json"
done
"$p" lab/score.py > work/score-h.json
```

## 四　可选的昇腾设备

作者为 Ascend950DT_9582、CANN 9.2.1、torch_npu 2.10.0.post7、PyTorch 2.10.0、NumPy 1.26.4。另用有匹配运行库的设备解释器，确认已分配的空闲单卡、线程与日志目录。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one assigned card}"
"${DEVICE_PYTHON:?device interpreter}" lab/run.py work/card --seed 464 --npu

"$DEVICE_PYTHON" lab/audit_clock.py work/clocks-device --npu
```

[端点诊断](audit_clock.py)单独运行。新目录内保留六份文件和 extra.json。timer 的 raw 与 automatic.values 按秒，external 的 us 按微秒，从同一调用入口到提交、设备副本可用、主机可用与文件同步依次排列。device 为两个设备相对时间，不能与主机时钟直接相加。主机才另行采集 CPU Profiler。要复核主实验无需在设备上开 Profiler。

本章只研究受控的逐请求程序，不包含外部到达负载或未经预登记的样本重选。重跑时不要求计时器自动选出相同块长或得到相同排名。

设备复验时把前面两段循环中的 `h$i` 改为 `d$i`，给 `run.py` 和 `score.py` 都加 `--npu`，冻结文件与汇总文件分别写作 `work/freeze-d.json` 和 `work/score-d.json`。正文取 d 栏；仅运行主机时读 h 栏，用各自的输入和结果评价。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-d-extra-json"></a>`d-extra.json` | [run.py](run.py) |
| <a id="data-d451-json"></a>`d451.json` | [run.py](run.py) |
| <a id="data-d452-json"></a>`d452.json` | [run.py](run.py) |
| <a id="data-d453-json"></a>`d453.json` | [run.py](run.py) |
| <a id="data-d454-json"></a>`d454.json` | [run.py](run.py) |
| <a id="data-d461-json"></a>`d461.json` | [run.py](run.py) |
| <a id="data-d462-json"></a>`d462.json` | [run.py](run.py) |
| <a id="data-d463-json"></a>`d463.json` | [run.py](run.py) |
| <a id="data-freeze-json"></a>`freeze.json` | [run.py](run.py) |
| <a id="data-h-extra-json"></a>`h-extra.json` | [run.py](run.py) |
| <a id="data-h451-json"></a>`h451.json` | [run.py](run.py) |
| <a id="data-ledger-json"></a>`ledger.json` | [ledger.py](ledger.py) |
| <a id="data-misread-json"></a>`misread.json` | [misread.py](misread.py) |
| <a id="data-score-json"></a>`score.json` | [score.py](score.py) |
