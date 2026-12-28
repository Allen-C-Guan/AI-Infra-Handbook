# 综合课实验 · 连做四步，场该留在哪里

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

在普通主机启动四个进程。先查每个名次上的输出，再查同时结束一轮的时间。rebuild.py 从新目录独立复算结果。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 主机试算

```bash
mkdir -p work/{tmp,cache,home,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r requirements.txt
env -u PYTHONPATH "$p" run.py work/quick --seed 503 --only check
env -u PYTHONPATH "$p" rebuild.py work/quick
env -u PYTHONPATH "$p" entry.py work/entry 0 4
```

## 独立复算

```bash
env -u PYTHONPATH "$p" run.py work/hostrun --seed 503
env -u PYTHONPATH "$p" rebuild.py work/hostrun
```

## 可选设备实验

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASSIGNED_NPUS:?four assigned cards}"
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_WORK_PATH="$PWD/work" ASCEND_PROCESS_LOG_PATH="$PWD/work/logs"
ulimit -c 0
"${NPU_PYTHON:?configured device interpreter}" run.py work/board --seed 503 --npu
env -u PYTHONPATH "$p" rebuild.py work/board
env -u PYTHONPATH "$p" align.py work/board work/aligned.json
```

用新的种子和新目录 `work/board2` 重做上一组四卡实验，再比较两次结果。

## 对照实验

```bash
python evidence.py work/board work/board2
```
