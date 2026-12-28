# 综合课实验 · 总梯度也会放过的错误

[返回综合课](../README.md) · [实验指南](../../../guide/experiments.md)

先比较共享参数的总反馈，再把两次读取分开。reference.py 给出独立答案，case.py 借用第 10 章的算子，compare.py 在 Linux 上编译并计时。

从本课的 `capstone/lab/` 目录执行。使用 Linux 和 Python 3.12，保持断言开启。主机与设备实验使用各自的运行环境。输出名请选尚未使用的路径。

主机示例使用 PyTorch 2.10.0 CPU 构建与 NumPy 1.26.4。先在独立虚拟环境中安装这两个包。

## 主机试算

```bash
python reference.py
```

## 独立复算

```bash
mkdir -p .local/tmp .local/cache .local/home
export HOME="$PWD/.local/home" XDG_CACHE_HOME="$PWD/.local/cache" TMPDIR="$PWD/.local/tmp"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python case.py replay.json
```

## 扩展实验

```bash
python compare.py replay-clock.json 232
```

在 torch_npu 2.10.0.post7 和配套 TorchAir 环境中复查转换。元数据转换本身不能证明设备执行。

## 可选设备实验

```bash
python convert.py replay-ge.json
```
