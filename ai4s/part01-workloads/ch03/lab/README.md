# 第 3 章实验　先问谁收到了最后一帧

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch03/` 目录执行。使用新目录保存输出，保留 Python 断言。

同一份程序有三类证据。依赖图的持续时间由题目给定，CPU 张量、事件与计时来自实际运行，设备探针只核对了主机数值参照。第一组证据不能替代最后一组。

## 开始

准备 Python 3.12、NumPy 1.26.4 和 PyTorch 2.10.0 CPU 版。在 ch03 目录执行以下任一命令。目标目录须尚未创建。

```bash
python lab/run.py lab/quick --quick
python lab/run.py lab/run01
```

每组试验另启一个进程。first、second 是未改写的出版记录。快跑不采集成组计时。

## 从哪个文件查起

| 程序 | 记录 | 读者任务 |
|---|---|---|
| [flow.py](flow.py) | [flow.json](#data-flow-json) | 修改 A、B 的时长，检查两条关键路同时存在的情况。用 host 一栏的两处观察确认单支标记遗漏的结果 |
| [message.py](message.py) 与 [record.py](record.py) | [ledger.json](#data-ledger-json) | 从 4×3 输入重建峰值。检查矩阵两份视图、临界尺寸和全轨迹误差 |
| [record.py](record.py) | [trace.json](#data-trace-json) | 按父项展开 field/model。核对 CPU 自用时间和区间净分配，找同名拼接的不同归属 |
| [measure.py](measure.py) | [time.json](#data-time-json) | 分开形状首次出现、反复调用与钩子代价。关注同轮时间差的方向 |
| [route.py](route.py) | [route.json](#data-route-json) | 还原整理边表、更新八次、完整写出与有限值检查的交付范围。对比已整理输入和在线排序 |
| [device.py](device.py) | [device.json](#data-device-json) | CPU 只给出预期的三个值。检查提前取标量与最后确认以后再取的差别 |

## 记录口径

时间线字段 start、stop、inclusive、own 分别为采集局部起止、包含与自用 CPU 微秒，delta 是包含下层的净变化，self_delta 扣掉直接子项，单位为字节。同步 CPU 树只在相同线程、节点与完整采集范围里复算。事件编号与微小归属可能随构建变化。采集器若提示轮次结束会清空事件，本章各采集作用域只使用一个周期。

计时字段 first 指该次基准的第一笔调用，进程内可能已经运行过同类代码。shape_sequence 另列进程中第一种和后来各形状的一次观察。raw_us 每项 21 笔、轮内顺序在 orders。q_us 依次为 25%、50%、75% 分位数。时间差以键名中前一方案减后一方案，wins 数正差轮次。hooks.overhead 使用带钩子减无钩子。配对重采样用固定种子 311，抽 5000 轮。若输入不具有独立性，这段区间只能描述当前重复设计。不要要求另一主机给出相同排序。

容量阈值与单层误差线只适用于随书程序。两次规模边界试验都是在宽裕主机上执行并检查具名存储。不得将超额测试直接用来在共享设备上耗尽内存。

## 可选设备对照

在匹配、已分配且可独立运行的环境中，按实际设备选 `python lab/device.py cuda:0 cuda-run.json` 或 `python lab/device.py npu:0 npu-run.json`。设备分支用默认主流与一条辅助流，同一份输入均在开始前准备好，两版都在主流求和。标量一版在主流标记后立即读，另一版在主机等待汇合事件后读。读数按主机 ns 和设备事件 ms 分列，输出与 CPU 对照。16 个交错轮次中，建议先检查开头的初始化与波动，再另行决定正式环境的热身和重复数。探针面向解释依赖与等待，工作很小，不能用来发布芯片性能。

本书没有取得设备分支的真机结果。核对时优先把源文件、输入、版本与流顺序交给复现者。若确认结果都正确，再讨论时长与瓶颈。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-device-json"></a>`device.json` | [device.py](device.py) |
| <a id="data-flow-json"></a>`flow.json` | [flow.py](flow.py) |
| <a id="data-ledger-json"></a>`ledger.json` | [run.py](run.py) |
| <a id="data-route-json"></a>`route.json` | [route.py](route.py) |
| <a id="data-time-json"></a>`time.json` | [run.py](run.py) |
| <a id="data-trace-json"></a>`trace.json` | [run.py](run.py) |
