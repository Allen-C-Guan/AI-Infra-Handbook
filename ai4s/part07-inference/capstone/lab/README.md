# 综合课实验 · 第一份越界的场

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

先枚举交付顺序，分别记第一份命中和全体答复的时刻，再核对各个执行段保留的场。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 主机试算

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 delivery.py work/orders.json
```

## 独立复算

```bash
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r requirements.txt
env -u PYTHONPATH "$p" run.py work/fresh --seed 704
```

## 可选设备实验

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPU:?one assigned idle device}"
"${DEVICE_PYTHON:?device interpreter}" run.py work/card --seed 704 --npu
"$DEVICE_PYTHON" fair.py work/fair.json
```
