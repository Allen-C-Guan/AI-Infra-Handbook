# 综合课实验 · 快了一半的作业能否交付

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

选择一个在两个进程中都能追踪的位置，比较更新前的时间窗、分母和中断恢复后的下一批。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 独立复算

```bash
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r requirements.txt
env -u PYTHONPATH "$p" run.py work/new --seed 604
env -u PYTHONPATH "$p" ticks.py work/probe.json
```

## 可选设备实验

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPUS:?two idle cards required}"
"${DEVICE_PYTHON:?use device interpreter}" run.py work/device --seed 604 --npu
"$DEVICE_PYTHON" ticks.py work/device-probe.json --npu
```
