# 综合课实验 · 三台仪器停在同一处

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

先在 survey.py 中定位同步点，再用 quadratic.py 检查逐条观测与合并表示的差异。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

## 主机试算

```bash
python -m venv work
p="$PWD/work/bin/python"
export PIP_CACHE_DIR="$PWD/work/cache" TMPDIR="$PWD/work"
"$p" -m pip install -r requirements.txt
"$p" run.py fresh --seed 804
"$p" quadratic.py extra
```
