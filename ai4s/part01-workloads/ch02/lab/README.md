# 第 2 章实验　什么样的批次可以放行

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch02/` 目录执行。使用新目录保存输出，保留 Python 断言。

本章将策略给出的组合、经独立检查获准的组合、实际运行的张量，以及额外挂在事件上的教学时钟分开保存。两次结果分别位于 first 和 second。Python 3.12、CPU PyTorch 2.10.0 与 PyG 2.7.0，具体版本见 [queue.json](#data-queue-json)。不依赖独立安装的 torch_scatter。

## 先运行一次

从 ch02 目录执行。目标目录须尚未存在。`--quick` 跳过主机耗时试验。两条可以独立运行。

```bash
python lab/run.py lab/quick --quick
python lab/run.py lab/run01
```

```bash
python lab/replay.py lab/run02
python lab/validity.py lab/run02/path.json
python lab/metadata.py lab/run02/time.json
python lab/preflight.py --ids AB --out lab/run02/AB.jsonl
python lab/preflight.py --ids CD --out lab/run02/CD.jsonl
```

## 四次复核

1. 查 [work.py](work.py) 的 stream 和 graph。输入均为确定性人工图。`reference` 使用 Python 逐边遍历，每一个接收节点上的相加次序与原边表一致。执行器实际调用 PyG 合批后按目的端累积。FP32 小输入在此环境逐元素相等。更换程序时先检查归并顺序和数值约定。
2. 查 [replay.py](replay.py) 的 propose、verify、assess。`queue.json` 中 rows 是十二份原始工单。`policies` 包含固定两份、按节点、按边、按字节、短请求优先、只提前 H。proposals 是提议，accepted 是通过后实际走的批次，rejected 为单独仍不能进入的 ID。J 只做独立正确性参照，不进入获准执行器。每轮按稳定 ID 记录实际活跃图与六表容量。最大峰值只指同时观察的具名存储，包含合批输入，不含源样本、图归属、框架或设备工作区。
3. 查 [path.json](#data-path-json) 的 full 与 early。每条 trace 的四个字段表示外层步、内部区间、调用位置、参与的成员数。程序是教学构造。另查 `stress.oversize` 的逻辑。关闭和打开跳过选项在本版 PyG 中产生不同序列，主策略不跳过。未来版本若有变化，应先重新查实现。
4. 查 [time.json](#data-time-json) 中每组首调、预热后 25 轮的顺序和原始数值。每笔耗时代表 12 份主机记录，单位为微秒。`queue.json` 的 ticks 使用正文的人为时钟，不能与主机计时相加。改进生产服务须另做真实请求到达、运行和响应的端到端测量。

## 目标设备与复核边界

[preflight.py](preflight.py) 默认只查主机端。先记录工作量和许可决定，拒绝时不作设备提交。通过后另核对一轮 CPU 输出与用量。只有在匹配的 torch_npu、CANN 与有权使用的空闲 NPU 上，才为已通过的组合额外指定 `--device npu:0` 和新输出文件，并关闭自动载入扩展。实际编号按分配替换。可选分支仅测试一次操作、输出容差与分配器计数。本章未验证 NPU 执行。

最后试着拿掉一条准入条件。让输入多带一块母存储、把索引放到范围之外、故意只核对 ID 集合或取消 J 的拒绝回执。指出是哪一个检查首先发现你的改动。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-ab-jsonl"></a>`AB.jsonl` | [run.py](run.py) |
| <a id="data-cd-jsonl"></a>`CD.jsonl` | [run.py](run.py) |
| <a id="data-path-json"></a>`path.json` | [run.py](run.py) |
| <a id="data-queue-json"></a>`queue.json` | [replay.py](replay.py) |
| <a id="data-time-json"></a>`time.json` | [run.py](run.py) |
