# 第 35 章参考资料与适用条件

[返回正文](README.md)

先固定求导对象，再读软件栈。设备数字来自随书程序的执行。读者可以沿下列四条路线分别复查。滚动手册只用于理解设计，调用边界按固定源码与真实事件核实。

## 求力与嵌套求导

[MACE 的能量与力计算](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L50) 与 [NequIP 的输出实现](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L229)说明前向里就可能需要反向，并由训练路径决定是否还要继续求导。本章只保留其计算关系，用合成张量及离散更新检查导数，未执行这两个完整模型。[PyTorch grad](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad.html) 支持分段传入末端梯度。两格平均、十六步与方向导数分别排除求逆误解、漏加共享贡献和端点错位。

## 框架与可重放输入

[PyTorch 2.10 激活检查点](https://docs.pytorch.org/docs/2.10/checkpoint.html) 与 PT12 同读。非重入式的登记与按任务重建、默认元数据检查和随机状态保存需分别核对。[工程博客](https://pytorch.org/blog/activation-checkpointing-techniques/) 给出选择性重算和预算背景。[社区讨论](https://github.com/pytorch/pytorch/issues/166926) 记录了检查点包裹编译程序时缓存选择引起的问题，讨论中的现象不能代替本章版本证据。普通与图捕获的随机跟踪有不同分支，正文对照 Megatron、torch_npu 固定源码，本机只测即时模式，独立随机生成器用 CPU 显式传入。

## 多层重算与编译

[次线性内存的研究](https://arxiv.org/abs/1604.06174)、[大规模 Transformer 中的重算代价](https://arxiv.org/abs/2205.05198) 以及 [Megatron Bridge 的模式说明](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/activation-recomputation.html) 是候选来源。[PhysicsNeMo 的处理器选择](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html) 有助于理解科学处理器内的分段。一次求力会在外层反向之前读取保存值，不能照搬只在末端求导的计数。CPU 图模块的保存项和反向节点看 PT5。JAX 方面对照 [remat 教程](https://docs.jax.dev/en/latest/gradient-checkpointing.html) 与 [接口](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html)，取 0.11.2 实装的 git 提交 32544801e26115ac1794926d027148abf3baf009，ad_checkpoint.py 与该提交逐字节核对。Jaxpr 与图模块都不是设备计时。昇腾 950DT 通过明确的分隔形状另取真实 MatMulV3 任务。

## 连续与离散

[Neural ODE](https://arxiv.org/abs/1806.07366) 与 [ANODE 对数值误差的讨论](https://arxiv.org/abs/1902.10298) 给出采用和质疑反向积分的背景。[Diffrax](https://docs.kidger.site/diffrax/api/adjoints/) 与 [SciMLSensitivity](https://docs.sciml.ai/SciMLSensitivity/stable/manual/differential_equation_sensitivities/) 展示连续、离散和利用轨迹数据的不同方式。本章只实跑 torchdiffeq 0.2.5 的 CPU FP64，adjoint.py 与所引提交逐字节相同。用同样的前向离散、不同的观察点和反向求解器识别误差来源。

复查结束时应分别交代程序求导的数值语义、当前版本的执行路径、目标机上的资源读数。任何一项变化都需要重审采用条件。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [checkpoint.py · L349-L409](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L349-L409) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1063-L1076](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1063-L1076) | 449b17684101 |
| ACEsuit/mace | [utils.py · L33-L50](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L50) | dfa569adf258 |
| mir-group/nequip | [grad_output.py · L214-L229](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L229) | 627ea6cea848 |
| pytorch/pytorch | [checkpoint.py · L493-L517](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L493-L517) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1592-L1610](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1592-L1610) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1142-L1154](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1142-L1154) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1154-L1188](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1154-L1188) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1081-L1127](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1081-L1127) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L135-L189](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L135-L189) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1560-L1592](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1560-L1592) | 449b17684101 |
| Ascend/pytorch | [random.py · L13-L72](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/random.py#L13-L72) | 3363ea59d49f |
| pytorch/pytorch | [checkpoint.py · L440-L457](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L440-L457) | 449b17684101 |
| NVIDIA/Megatron-LM | [random.py · L555-L587](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/tensor_parallel/random.py#L555-L587) | b962f2ce7a5c |
| NVIDIA/Megatron-LM | [recompute.py · L230-L274](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/activation_policy/recompute/recompute.py#L230-L274) | b962f2ce7a5c |
| pytorch/pytorch | [checkpoint.py · L1321-L1358](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1321-L1358) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1361-L1398](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1361-L1398) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1216-L1231](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1216-L1231) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2930-L2962](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2962) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L3011-L3036](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3011-L3036) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2468-L2504](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2468-L2504) | 449b17684101 |
| jax-ml/jax | [ad_checkpoint.py · L478-L500](https://github.com/jax-ml/jax/blob/32544801e26115ac1794926d027148abf3baf009/jax/_src/ad_checkpoint.py#L478-L500) | 32544801e261 |
| jax-ml/jax | [ad_checkpoint.py · L79-L96](https://github.com/jax-ml/jax/blob/32544801e26115ac1794926d027148abf3baf009/jax/_src/ad_checkpoint.py#L79-L96) | 32544801e261 |
| rtqichen/torchdiffeq | [adjoint.py · L8-L35](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L8-L35) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L63-L104](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L63-L104) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L115-L145](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L115-L145) | a88aac53cae7 |
