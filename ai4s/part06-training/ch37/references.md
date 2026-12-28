# 第 37 章参考资料与适用条件

[返回正文](README.md)

本章的复核对象是系统事件与交付时间。用公式或本机小实验不能替大型训练提交背书。

## 一　正式窗口与十份原件

[MLCommons HPC 介绍](https://mlcommons.org/benchmarks/training-hpc/)和[当年发布说明](https://mlcommons.org/2023/11/mlperf-training-v3-1-hpc-v3-0-results/)给出基准背景。以 [HPC 专用规则](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L13-L29)为起点，按其冻结引用核[通用规则关于计时和去极值的条款](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L432-L456)。另比对 2023 年 9 月版本的 HPC 文件与本章采用的专用规则逐字节相同。

[提交目录](https://github.com/mlcommons/hpc_results_v3.0/tree/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold) 与 [系统清单](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/systems/eos_n260_ngc23.09_pytorch.json#L1-L43)同一固定提交。按公开事件复核结果，不做合规认证。十份文件的原始名称、散列、字段位置与必要时间见 public.json。下列链接直达各轮的开始与停止事件之间。

[第 0 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L53-L159) · [第 1 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_1.txt#L53-L145) · [第 2 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_2.txt#L53-L145) · [第 3 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_3.txt#L53-L138) · [第 4 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_4.txt#L53-L138) · [第 5 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_5.txt#L53-L152) · [第 6 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_6.txt#L53-L152) · [第 7 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_7.txt#L53-L138) · [第 8 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_8.txt#L53-L138) · [第 9 轮](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_9.txt#L53-L166)

## 二　论文的报告与工程说明

[ScaleFold 论文](https://arxiv.org/pdf/2404.11068) 第 1 页和第 7 页区分指定起点的部分工作、单步配置与从头开始的初始阶段。图 7 的数字保留原配置。[NVIDIA 的工程文章](https://developer.nvidia.com/blog/optimizing-openfold-training-for-drug-discovery/)说明加载、轴向分片和评估安排。系统清单确认机器规模，职责划分来自作者报告。论文近似分项、日志标记和本地合成张量分别取证。

## 三　本地问题和覆盖范围

[PyTorch CUDA Graphs 实践](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)与[分布式通信文档](https://docs.pytorch.org/docs/2.10/distributed.html)帮助定义地址生命周期和交换边界。固定两套提交的 Python 入口见正文。本章本地只使用 CPU、Gloo 和同机昇腾 950DT、HCCL。换轴与归约为数学层面的通用合成对照。没有在原公开机器上执行任务，不把模拟的队列间隔、受控的 FP32 计算和公开基准的资源直接互换。

## 四　天气验证

[WeatherBench 2](https://arxiv.org/abs/2308.15560)、[评估教程](https://weatherbench2.readthedocs.io/en/latest/evaluation.html)与[指标实现](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L240-L305)用于复核纬带面积、起报聚合和开方位置。用独立 CPU 环境对两种指标运行固定输入，程序与实际结果见 compare_weather.py 和 wb.json。天气阈值与排队时间是为课堂构造的反例。

回到评审时，先指认每张表所对应的窗口和工作。只有在任务相同的列之间比较变化，数字才足以支撑下一笔投入。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| mlcommons/hpc_results_v3.0 | [result_0.txt · L43-L46](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L43-L46) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [eos_n260_ngc23.09_pytorch.json · L1-L39](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/systems/eos_n260_ngc23.09_pytorch.json#L1-L39) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L4-L14](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L4-L14) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L14-L21](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L14-L21) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L53-L58](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L53-L58) | dfea490b1e7b |
| mlcommons/training_policies | [hpc_training_rules.adoc · L53-L56](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L53-L56) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L13-L16](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L13-L16) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L22-L29](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L22-L29) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L179-L190](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L179-L190) | 14bc89fe0069 |
| mlcommons/training_policies | [training_rules.adoc · L440-L458](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L440-L458) | 5a910009c991 |
| mlcommons/training_policies | [training_rules.adoc · L432-L438](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L432-L438) | 5a910009c991 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L58-L69](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L58-L69) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L123-L141](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L123-L141) | 14bc89fe0069 |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L49-L64](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L49-L64) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L149-L162](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L149-L162) | dfea490b1e7b |
| mlcommons/training_policies | [training_rules.adoc · L454-L458](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L454-L458) | 5a910009c991 |
| pytorch/pytorch | [distributed_c10d.py · L4633-L4656](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L4633-L4656) | 449b17684101 |
| Ascend/pytorch | [graphs.py · L591-L650](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L591-L650) | 3363ea59d49f |
| google-research/weatherbench2 | [metrics.py · L41-L61](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L41-L61) | 87a0abd2c86c |
| google-research/weatherbench2 | [metrics.py · L142-L165](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L142-L165) | 87a0abd2c86c |
| google-research/weatherbench2 | [metrics.py · L118-L140](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L118-L140) | 87a0abd2c86c |
| google-research/weatherbench2 | [metrics.py · L276-L306](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L276-L306) | 87a0abd2c86c |
| google-research/weatherbench2 | [metrics.py · L240-L273](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L240-L273) | 87a0abd2c86c |
| mlcommons/training_policies | [hpc_training_rules.adoc · L13-L29](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L13-L29) | 14bc89fe0069 |
| mlcommons/training_policies | [training_rules.adoc · L432-L456](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L432-L456) | 5a910009c991 |
| mlcommons/hpc_results_v3.0 | [eos_n260_ngc23.09_pytorch.json · L1-L43](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/systems/eos_n260_ngc23.09_pytorch.json#L1-L43) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_0.txt · L53-L159](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_0.txt#L53-L159) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_1.txt · L53-L145](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_1.txt#L53-L145) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_2.txt · L53-L145](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_2.txt#L53-L145) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_3.txt · L53-L138](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_3.txt#L53-L138) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_4.txt · L53-L138](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_4.txt#L53-L138) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_5.txt · L53-L152](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_5.txt#L53-L152) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_6.txt · L53-L152](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_6.txt#L53-L152) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_7.txt · L53-L138](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_7.txt#L53-L138) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_8.txt · L53-L138](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_8.txt#L53-L138) | dfea490b1e7b |
| mlcommons/hpc_results_v3.0 | [result_9.txt · L53-L166](https://github.com/mlcommons/hpc_results_v3.0/blob/dfea490b1e7b6545eb5c8b7a4ff9b05021cba098/NVIDIA/results/eos_n260_ngc23.09_pytorch/strong/openfold/result_9.txt#L53-L166) | dfea490b1e7b |
| google-research/weatherbench2 | [metrics.py · L240-L305](https://github.com/google-research/weatherbench2/blob/87a0abd2c86cf54471757d9b23e1a53a282f2861/weatherbench2/metrics.py#L240-L305) | 87a0abd2c86c |
