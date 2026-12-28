# 综合课实验 · 为什么接收点求和可以整段消失

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

先用 reference.py 计算小输入，再查看 check 的位置梯度和 spectrum 的存储关系。设备部分复用第 26 章的构建产物。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 主机试算

```bash
mkdir -p work/{home,tmp,cache}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp"
export TEMP="$TMPDIR" TMP="$TMPDIR" XDG_CACHE_HOME="$PWD/work/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r ../../ch26/lab/requirements.txt
env -u PYTHONPATH "$p" reference.py
env -u PYTHONPATH "$p" run.py local --seed 411
env -u PYTHONPATH "$p" spectrum.py local_view 411
```

## 可选设备实验

```bash
python ../../ch26/lab/run.py build26 --npu --only inventory direct board_exam reverse
export LOCAL26="$PWD/build26/binary"
python run.py actual --seed 411 --npu "$LOCAL26"
python spectrum.py actual_view 411 --npu
```
