# 第 27 章参考资料与适用条件

[返回正文](README.md)

本章把高分辨率场放不下的投诉拆回每端实际持有的值。文档按 2026 年 12 月工作区可见版本核查，固定代码、随包二进制和当前网站可能具有不同的能力边界。

## 为什么按位置切

- [FourCastNet](https://arxiv.org/abs/2208.05419)、[MeshGraphNets](https://arxiv.org/abs/2010.03409)、[傅里叶神经算子](https://arxiv.org/abs/2010.08895)用来区分空间局部、图邻域与全长依赖。另看 [NVIDIA 对高分辨率预报的工程说明](https://developer.nvidia.com/blog/gen-ai-super-resolution-accelerates-weather-prediction-with-scalable-low-compute-models/)理解分辨率的实际需求。预算表、参数宽度和场值都是教学构造。没有运行完整模型。
- [并行网格图上的一致性](https://arxiv.org/abs/2410.01657)提供把分布式结果与不切分的计算逐项比较的动机。[PETSc 对物理边界的约定](https://petsc.org/release/manualpages/DM/DMBoundaryType/)与[带借用位置的局部范围](https://petsc.org/release/manualpages/DMDA/DMDAGetGhostCorners/)解决不同问题。五格实验在真实外沿重复端点，不借 PETSc 的镜像枚举给这个自定义规则命名。
- 以 [Megatron-LM](https://arxiv.org/abs/1909.08053) 和 [PyTorch 张量并行教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)作为读者已有经验的对照。只借用先按列分、再按行分的接口。文中第一维的空间切口不由张量并行接口自动生成。

## 核对框架能做什么

PyTorch 2.10。固定仓库 449b1768。由策略表、目标规格、布局转换、实际通信四处对读。PyTorch 的[通信调试工具](https://docs.pytorch.org/tutorials/recipes/distributed_comm_debug_mode.html)会随项目演进，正文把它与普通分派和主机记录分开执行。[2.10 文档](https://docs.pytorch.org/docs/2.10/distributed.html)用来查接口。用户报告的[不等长收集差异](https://discuss.pytorch.org/t/dist-all-gather-with-uneven-tensor-sizes/221417)只当作检查入口。Gloo 的[归约分发实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp#L1508-L1546)可帮助解释为何外层 ReduceScatter 请求下还出现 all_reduce。不能把不同层上的名字相加当作发射数。

PhysicsNeMo 2.2.2。与 NVIDIA/physicsnemo 072465a1 的分片、重分布、规格及同步文件按字节核对。以[领域层的扩展方式](https://docs.nvidia.com/physicsnemo/latest/user-guide/domain_parallelism/implementing_new_layers_in_shard_tensor.html)和[样本与空间并行的组合](https://docs.nvidia.com/physicsnemo/latest/user-guide/domain_parallelism/fsdp_and_shard_tensor.html)作为设计参照。本章在纯 CPU 实跑普通与非均匀重组，显式形状可还原，自动推断保留失败。另在设备端单独跑 NVIDIA 提供的 indexed_all_to_all_v，保留库代码摘要。使用的是 NVIDIA 软件接口与 HCCL 后端，未测 CUDA 设备、NCCL 性能或完整 GraphCast 训练。列表交换与单缓冲入口、领域张量与索引交换也分别验证。

## 每条“省下”怎么复查

torch_npu 2.10.0.post7，源码 3363ea59。Ascend950DT_9582，CANN 9.2.1。以 [NCCL 的常规集合接口](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)对照等长约定。用固定 Python 接口、HCCL 后端、实际输出、两套事件核查变长操作。count 在五组分割中与特定对象相符，不断言这是跨版本协议。两进程本机与四卡本机的同步时钟不能外推多机。主机 profiler、设备采集、分配历史、无采集计时各有独立窗口。

第一轮带 24 GiB 限制的评审只根据显式张量排除不可能的方案。其后以不同尺寸对照计算结果和实际额外分配。meter 只查阶段，counter 只核字段。二者是另起的补充程序。没有因为小例观察到固定申请，就给大输入的每一行都加上 16 MiB。

读者应当同时核对一个成功和一个失败。例如先跟到分片形状已经准确的显式构造，再查本机推断失败。或者对比局部均值错误与正确 DDP。把能运行、能正确返回、能节省空间和能缩短等待分开签字。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [distributed.py · L328-L340](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L328-L340) | 449b17684101 |
| pytorch/pytorch | [style.py · L118-L128](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/parallel/style.py#L118-L128) | 449b17684101 |
| pytorch/pytorch | [style.py · L240-L256](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/parallel/style.py#L240-L256) | 449b17684101 |
| pytorch/pytorch | [style.py · L279-L287](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/parallel/style.py#L279-L287) | 449b17684101 |
| pytorch/pytorch | [_matrix_ops.py · L250-L254](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_ops/_matrix_ops.py#L250-L254) | 449b17684101 |
| pytorch/pytorch | [_einsum_strategy.py · L134-L148](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_ops/_einsum_strategy.py#L134-L148) | 449b17684101 |
| pytorch/pytorch | [_matrix_ops.py · L74-L96](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_ops/_matrix_ops.py#L74-L96) | 449b17684101 |
| pytorch/pytorch | [_redistribute.py · L854-L902](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_redistribute.py#L854-L902) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L911-L934](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L911-L934) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L303-L316](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L303-L316) | 449b17684101 |
| pytorch/pytorch | [_pointwise_ops.py · L415-L430](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_ops/_pointwise_ops.py#L415-L430) | 449b17684101 |
| pytorch/pytorch | [_pointwise_ops.py · L541-L553](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_ops/_pointwise_ops.py#L541-L553) | 449b17684101 |
| pytorch/pytorch | [_dispatch.py · L452-L487](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_dispatch.py#L452-L487) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L451-L481](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L451-L481) | 449b17684101 |
| pytorch/pytorch | [_collective_utils.py · L46-L66](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_collective_utils.py#L46-L66) | 449b17684101 |
| NVIDIA/physicsnemo | [README.md · L147-L165](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/examples/cfd/swe_distributed_gnn/README.md#L147-L165) | 072465a1a568 |
| NVIDIA/physicsnemo | [autograd.py · L198-L242](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/distributed/autograd.py#L198-L242) | 072465a1a568 |
| NVIDIA/physicsnemo | [utils.py · L579-L605](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/distributed/utils.py#L579-L605) | 072465a1a568 |
| NVIDIA/physicsnemo | [utils.py · L665-L704](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/distributed/utils.py#L665-L704) | 072465a1a568 |
| pytorch/pytorch | [distributed_c10d.py · L4633-L4677](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L4633-L4677) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L31-L78](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L31-L78) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L100-L125](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L100-L125) | 449b17684101 |
| NVIDIA/physicsnemo | [shard_tensor.py · L1595-L1610](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_tensor.py#L1595-L1610) | 072465a1a568 |
| NVIDIA/physicsnemo | [_shard_tensor_spec.py · L590-L646](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/_shard_tensor_spec.py#L590-L646) | 072465a1a568 |
| NVIDIA/physicsnemo | [shard_tensor.py · L1770-L1799](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_tensor.py#L1770-L1799) | 072465a1a568 |
| NVIDIA/physicsnemo | [_shard_redistribute.py · L82-L124](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/_shard_redistribute.py#L82-L124) | 072465a1a568 |
| NVIDIA/physicsnemo | [_shard_tensor_spec.py · L355-L370](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/_shard_tensor_spec.py#L355-L370) | 072465a1a568 |
| NVIDIA/physicsnemo | [__init__.py · L41-L77](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/__init__.py#L41-L77) | 072465a1a568 |
| Ascend/pytorch | [__init__.py · L26-L30](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/distributed/__init__.py#L26-L30) | 3363ea59d49f |
| Ascend/pytorch | [distributed_c10d.py · L410-L466](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/distributed/distributed_c10d.py#L410-L466) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5934-L5983](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5934-L5983) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5803-L5849](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5803-L5849) | 3363ea59d49f |
| pytorch/pytorch | [device_mesh.py · L617-L662](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/device_mesh.py#L617-L662) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L403-L418](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L403-L418) | 449b17684101 |
| Ascend/pytorch | [memory.py · L447-L485](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L485) | 3363ea59d49f |
| Ascend/pytorch | [memory.py · L836-L895](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L836-L895) | 3363ea59d49f |
| pytorch/pytorch | [ProcessGroupGloo.cpp · L1508-L1546](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp#L1508-L1546) | 449b17684101 |
