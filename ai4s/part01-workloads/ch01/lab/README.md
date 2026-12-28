# 第一章实验　四个形状相同的请求

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch01/` 目录执行。使用新目录保存输出，保留 Python 断言。

先观察一个输出，再尝试推翻自己的解释。准备 Python 3.12、PyTorch CPU、NumPy 和 SciPy，依赖版本见 [requirements.txt](requirements.txt)，实验实际版本由 check.py 写入 versions.json。从本章的 ch01 目录运行，输出目录需未创建。

```bash
mkdir -p work
python lab/check.py --out work/first
python lab/contrast.py work/first/contrast.json
```

读者用普通 CPU 即可。`check.py` 先生成四个压缩数组，随即重新加载，核对保存值，分别运行无探针参照与有探针的路径。`contrast.py` 比较窗口归约和第一层边投影的候选写法。

## 从数据开始

四份 `.npz` 各含一份 FP32 的 `x` 和一份 `relation`。x 的轴为样本、行号、通道，形状为 1 × 4096 × 64。可在 lab 内用 `from scenes import load` 和 `list(load(Path("../work/first")))` 读入，Path 来自 pathlib。默认使用内置生成器，无需联网。

| 名称 | relation 是什么 | 最小检查 |
|---|---|---|
| window | 64 × 64 的行号安排，程序按此固定顺序分窗 | 给 185 放一个脉冲，观察非零行 |
| mesh | 两排端点编号，一列是一条有向边 | 先算 185 的第 0 通道，再检查重排 |
| moving | 两列平面坐标，FP64 | 比较横坐标相差半格的两帧，查 stale 测试 |
| pair | 8 个查询编号 | 检查视图与差值的存储，八个查询保留全部参考位置 |

## 沿执行路径查

1. [结果表](#data-results-json)的 one 对应窗口 7 的第 0 通道、节点 185 的第 0 通道或查询 185 与参考 186 之间的分数。remap 表示重排且还原交付顺序后对照的最大绝对差。mini 用整数区分读取错误，fp32 另查舍入。
2. [第一轮采集](#data-timeline-json)中，seq 是每个工作负载在单次采集里按开始时刻排序的序号。只保留具名标记和后代，允许跳号。parent 指向直接上层，scope 指向记录者标的阶段。shape 是工具看见的输入形状，列表里的空项可能对应非张量参数。轴名由程序在 axis 中补充。
3. start_us、end_us 使用各次采集的局部微秒钟。CPU profiler 的 self_bytes 是本层归属的净变化，net_bytes 含子事件。两者都可能为负。宿主库的外部分配可能不可见。这份记录用于辨认结构，有采集开销，不能据此发布吞吐。若看到 profiler 提醒周期结束清空事件，每个 profile 作用域只采集一轮，未将其他周期事件合并。
4. [两种干预](#data-contrast-json)中 positive_self_bytes 累加大于零的本层净分配，不等于峰值。linear 在 FP64 下核对边输入、节点输入、权重和偏置梯度。MACs 只计算线性投影的乘加次数。
5. [第二轮](#data-results-json)由独立进程生成。若换了版本，先核对测试的数学条件，再读节点和时序。不得把事件序号作为跨版本约定。

复核通过以后，试着只改变一项约定。允许传感器缺测、把窗内均值改成逐位置输出，或让每条边使用不同的权重。指出哪一个原来通过的测试已经不足以批准改写。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-attribution-json"></a>`attribution.json` | [contrast.py](contrast.py) |
| <a id="data-contrast-json"></a>`contrast.json` | [contrast.py](contrast.py) |
| <a id="data-results-json"></a>`results.json` | [check.py](check.py) |
| <a id="data-timeline-json"></a>`timeline.json` | [check.py](check.py) |
| <a id="data-versions-json"></a>`versions.json` | [check.py](check.py) |
