# 第 45 章参考资料与适用条件

[返回正文](README.md)

查证表和 plan.json 分开保存。本地协议在执行前存入第二版检查点 20261224-193400-564880，实验程序尚未建立。首批四个主机进程和四个单卡进程结束后，额外选型在 20261224-193757-709059 固定，再运行确认批。没有注册为对外的官方基准。

## 数值和强对手

[NASA CFD 验证与确认教程](https://www.grc.nasa.gov/WWW/wind/valid/tutorial/tutorial.html)用于区分代码是否实现预期方程、离散误差和现实任务验证。[McGreivy 与 Hakim](https://arxiv.org/abs/2407.07218)讨论了偏弱对照和选择性报告。文中的十四倍、三对纸条和不完整服务日志都来自课堂生成器。对本章合成周期网格只核程序和数值等价，不能说明真实模型的科学误差。

## 计时和边界

[PyTorch 2.10 Benchmark](https://docs.pytorch.org/docs/2.10/benchmark_utils.html)与[工程教程](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)用于提问，实跑以 2.10.0、449b1768 版本为准。[Timer 调用路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L256-L275)同固定文件逐字节一致。网络取 common.py 遇到限流，采用报告相同完整 Git 提交的已安装轮包内[Measurement 源码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/common.py#L105-L122)核对，引用清单保留读到的实际字节摘要，未将这份本地文件称为第二次独立网络下载。

计时上参读 [CUDA 的时间测量](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)、[NVIDIA 的事件例子](https://developer.nvidia.com/blog/how-implement-performance-metrics-cuda-cc/)、[PyTorch CUDA 事件](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.Event.html)、[加速器同步](https://docs.pytorch.org/docs/2.10/generated/torch.accelerator.synchronize.html)、[Profiler](https://docs.pytorch.org/docs/2.10/profiler.html)及 [Python 文件刷新](https://docs.python.org/3.12/library/os.html#os.fsync)。正文真实事件来自 torch_npu 2.10.0.post7，未在 CUDA 上跑对照。主时钟不包含 Profiler。补充诊断只是单机文件 flush、fsync 返回并另读回数值，未承诺目录持久性、远端可见性或掉电试验。

## 分层样本和训练口径

[Kalibera 和 Jones 的原始论文](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf)说明程序内重复、重新执行和重建等不同层次的变异。[SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)区分配对与方法选择。本章独立穷举经验分布，按进程整体有放回抽样，仅做敏感度演示。

[MLCommons HPC 入口](https://mlcommons.org/benchmarks/training-hpc/)与[HPC 规则中的时间和吞吐定义](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L123-L165)用来区分单任务达标与多个达标实例。正文引用固定仓库快照内的 HPC 说明和相应历史范围，不能把同仓库后来新增的训练模型、窗口和当年榜单混为一套规则。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [timer.py · L14-L22](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L14-L22) | 449b17684101 |
| pytorch/pytorch | [timer.py · L178-L195](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L178-L195) | 449b17684101 |
| pytorch/pytorch | [timer.py · L256-L275](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L256-L275) | 449b17684101 |
| pytorch/pytorch | [common.py · L105-L122](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/common.py#L105-L122) | 449b17684101 |
| pytorch/pytorch | [common.py · L163-L171](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/common.py#L163-L171) | 449b17684101 |
| pytorch/pytorch | [timer.py · L307-L325](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L307-L325) | 449b17684101 |
| pytorch/pytorch | [timer.py · L283-L305](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/benchmark/utils/timer.py#L283-L305) | 449b17684101 |
| Ascend/pytorch | [streams.py · L28-L41](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L41) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L258) | 3363ea59d49f |
| Ascend/pytorch | [utils.py · L65-L81](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/utils.py#L65-L81) | 3363ea59d49f |
| mlcommons/training_policies | [hpc_training_rules.adoc · L13-L16](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L13-L16) | 14bc89fe0069 |
| mlcommons/training_policies | [training_rules.adoc · L432-L438](https://github.com/mlcommons/training_policies/blob/5a910009c991cb3b98448c9baf60b7ba018c3c06/training_rules.adoc#L432-L438) | 5a910009c991 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L58-L69](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L58-L69) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L21-L29](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L21-L29) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L31-L56](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L31-L56) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L123-L152](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L123-L152) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L155-L167](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L155-L167) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L179-L190](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L179-L190) | 14bc89fe0069 |
| mlcommons/training_policies | [hpc_training_rules.adoc · L123-L165](https://github.com/mlcommons/training_policies/blob/14bc89fe00691a5181f401bd67dc242dc928b205/hpc_training_rules.adoc#L123-L165) | 14bc89fe0069 |
