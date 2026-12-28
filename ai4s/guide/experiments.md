# 随书实验指南

[AI Infra 一本通](../../README.md) · [AI4S 全书目录](../README.md) · [模型路线](model-routes.md) · [实验环境](experiments.md) · [结业评审](final-review.md)

## 第一次运行

从 [第 7 章](../part02-pytorch/ch07/README.md) 开始。准备一套 Linux、Python 3.12 和适配主机的 PyTorch CPU 环境。以下命令从仓库根执行。

```bash
cd ai4s/part02-pytorch/ch07
python3.12 -m venv .env
.env/bin/python -m pip install -r lab/requirements.txt
.env/bin/python lab/check.py --no-time --out work/first
.env/bin/python lab/owners.py work/first/events.json --storage 5
```

打开 `work/first/summary.json`，比较完整求导和截断版本的损失、参数梯度与保留存储。再沿着 `owners_after` 找出最后一次读取。若存储编号发生变化，按事件的形状与生命周期重新定位。第 7 章的[实验手册](../part02-pytorch/ch07/lab/README.md)还给出了计时、扩展和设备复查的入口。

每章的实验命令从该章目录执行。综合课从 `capstone/lab` 目录执行。主机与设备软件版本见对应手册。编译器、DGL、JAX 与 torch_npu 一类实验可能需要单独的环境。设备试验只在具备匹配的工具链、运行库与已分配设备时执行。阅读正文、例题和测量表无须硬件。

## 文件名和轮次

书中给出了观测值和实验条件。引用 JSON 的片段演示如何分析自己采集的结果。`work/first`、`work/second`、`work/recheck` 分别约定为第一次、第二次和追加复测。每次在新目录运行。同一实验可直接把手册的目标目录换成相应路径，也可以在代码段中使用自己的路径。

多个独立进程各自创建目录时，用[整理程序](lab/collect.py)把需要的文件归到同一轮。从第 43 章目录举例，第一次只做主机实验。

```bash
mkdir -p work
python lab/run.py work/host --seed 431
python lab/verify.py work/host
python ../../guide/lab/collect.py work/first h-=work/host
```

`h-=work/host` 把输出中的 `cases.json` 复制为 `work/first/h-cases.json`。有单独的设备结果后可用 `d-=work/card` 补充同一轮。第 26 章可以用 `python ../../guide/lab/collect.py work/first basic ordinary` 原名收集两组结果。需要改名单个文件时可写 `目标名=路径/文件名`。程序遇到重名会在复制前停止。它只整理指定的本地输出，不能生成未运行的设备结果。

正文中不同程序使用的同名变量要在各自上下文中解释。带 `from ... import` 的短例若导入章内模块，可在本章用 `PYTHONPATH="$PWD/lab" python` 操作。程序片段沿用同一节先前定义的模型、输入和辅助函数。涉及硬件的精确时间、地址、进程编号、哈希与事件序号都可能因环境变化。

## 看数字时先对四个单位

**位置。** 行号从 0 起。程序地址可以变，成员、输入来源和用户需要的结果要沿同一条逻辑历史找回。

**空间。** KiB、MiB、GiB 各相差 1024 倍。区分算法中数组的体积、编译器计划的临时空间、分配器峰值与实际设备余量。跨多轮发出的总字节也不能直接加进容量。

**时间。** 1000 微秒等于 1 毫秒。冷启动、热态、设备完成和用户收齐是不同终点。注意表中是否开启了额外采集。

**证据。** 课堂给定、主机重算、逻辑设备和真实设备各自标明。固定提交的源码帮助定位，执行事件与数值实验帮助核对真正运行的分支。只在实际覆盖的条件内使用结论。
