# 综合课实验 · 只回答点名的查询

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

先复算直接点名和整表求值的列数。对照程序中的选择位置、捕获图和编译结果，再比较含反向的请求。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 主机试算

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/cpu
py="$PWD/.work/cpu/bin/python"
"$py" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install numpy==1.26.4 networkx==3.7 deepxde==1.15.0
"$py" example_test.py
"$py" run.py trial --library --lower
```

## 可选设备实验

```bash
ASCEND_RT_VISIBLE_DEVICES="${DEVICE_ID:?choose one assigned device}" python run.py card --npu
```
