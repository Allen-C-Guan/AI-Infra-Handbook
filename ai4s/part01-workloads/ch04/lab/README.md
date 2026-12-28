# 第 4 章实验　同一项归并，哪些能力真的能接过来

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch04/` 目录执行。使用新目录保存输出，保留 Python 断言。

本章所有默认输入为人工数组，不需要真实模型或在线数据。运行默认程序需要 Python 3.12、PyTorch 2.10.0 CPU 版。完整对照还需要 NumPy 1.26.4、JAX 和 jaxlib 0.5.3、cuEquivariance 0.14.0 的 CPU 描述与求值包。出版记录 first、second 与额外五个进程的 repeats.json 保持原样。选择尚未创建的结果目录。

## 读者重放

在仓库中的 ch04 目录执行以下一条。三个命令按顺序分别是 PyTorch、完整跨框架、再加五次独立复测。

```bash
python lab/run.py lab/quick --quick
python lab/run.py lab/run01
python lab/run.py lab/run02 --repeat
```

默认程序在不同进程里核对 PyTorch 与 JAX。本书实验不会在测试失败时更换了设备再报通过。跨版本更改需先核对支持范围和源码位置。

| 程序 | 哪一份证据最适合先读 |
|---|---|
| [ops.py](ops.py) | 从 [ops.json](#data-ops-json) 取五行消息，逐条加回非零初值。再看索引类型、缩放、别名、非法输入、过期排序及两种导数的结果 |
| [graphs.py](graphs.py) | 从 [graphs.json](#data-graphs-json) 比较局部副本和外部输入的函数化。Dynamo 的自定义后端仅记图。aot_eager 单独验证一阶梯度 |
| [xla.py](xla.py) | [xla.json](#data-xla-json) 含真实 CPU 降低文本。检查更新区域的加法、索引轴和非唯一标记，再对照合法输入的输出与两次求导 |
| [library.py](library.py) | [library.json](#data-library-json) 中查 FFT 步幅、原长、旋转与错置反例。领域库使用 CPU 求值，没有测 GPU 性能 |
| [compare.py](compare.py) | [原始进程](#data-timing-json)和[重启进程](#data-timing-json)保存三条静态和两条变化路径。raw_us 为每份八帧请求的微秒，交错 21 轮，每轮每项 3 份请求 |
| [replicate.py](replicate.py) | [五个进程](#data-repeats-json)各自交错 15 轮。fixed_call_order 保存每轮的实际排列。两条整理路径都以 index_select 取消息。delta 取同轮原生减分段时间的中位数 |

## 上游与扩展的单独核验

[workitem.py](workitem.py) 只在用户指定的本地源文件与固定摘要一致时才载入它。需要 loguru 0.7.3 和出版记录中对应的 [Earth2Studio work.py](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L60-L75)。已核验来源时，可运行 `python lab/workitem.py path/to/work.py items.json`。这里只运行构造、成员种子与进程分配。没有下载权重，也没有执行预报任务。可直接查看[固定输入结果](#data-workitem-json)。

[ascend.py](ascend.py) 应当从干净进程启动，例如 `python lab/ascend.py dispatch.json`。它先关闭扩展自动加载，查询直接登记和实际表项，发现可用 torch_npu 时重新核验。仅指定发布版本继续执行随包转换器。GE 实验只构建含元数据的单操作子图。没有设备的宿主上导入扩展可能有驱动告警或失败，CPU 环境可以直接查[出版时记录](#data-ascend-json)。[版本清单](#data-links-json)保留真实子模块指针。

[device.py](device.py) 先将 CPU 或指定设备的试验条件写到新文件，再查函数式和局部原地改写、索引两种整数宽度、前向与两种导数。默认套件只执行 CPU。只有具备版本匹配、已分配且可独立使用的设备时，才使用例如 `python lab/device.py npu:0 npu.jsonl` 或 `python lab/device.py cuda:0 cuda.jsonl`。若中途停止，保留最近标记、失败输入与标准错误。数值通过以后还需在采集工具里确认实际设备、传输与回退。脚本本身不能证明内核选择或完成性能验收。

## 最后一项检查

试着从 [主记录](#data-ops-json) 中单独删掉最高那层求导要求，或者只将订正任务的边表替换成每次不同的目的序列。为两种候选分别写一句保留理由和一句停止条件。能明确写出哪些旧证据仍然有效，才有资格扩大这次复用范围。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-ascend-json"></a>`ascend.json` | [ascend.py](ascend.py) |
| <a id="data-device-jsonl"></a>`device.jsonl` | [device.py](device.py) |
| <a id="data-graphs-json"></a>`graphs.json` | [graphs.py](graphs.py) |
| <a id="data-library-json"></a>`library.json` | [library.py](library.py) |
| <a id="data-links-json"></a>`links.json` | [run.py](run.py) |
| <a id="data-ops-json"></a>`ops.json` | [ops.py](ops.py) |
| <a id="data-repeats-json"></a>`repeats.json` | [run.py](run.py) |
| <a id="data-timing-json"></a>`timing.json` | [run.py](run.py) |
| <a id="data-workitem-json"></a>`workitem.json` | [workitem.py](workitem.py) |
| <a id="data-xla-json"></a>`xla.json` | [xla.py](xla.py) |
