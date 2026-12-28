# 第 31 章参考资料与适用条件

[返回正文](README.md)

先问位置编号和贡献，再问实际发起的命令，最后问一次交付用了多久。三类问题各有能回答它的材料。逐条索引保留正文与此表使用的公开链接。源码按提交、文件、行号和内容摘要复核。文档站点可能重排或按地区重定向。下表列的是每一步所需的最小阅读，不把任何厂商的示例性能当成本章数据。

## 一　为什么取这三种通信

|问题|阅读依据|可迁移与不可迁移的内容|
|---|---|---|
|网格图中的借用|[分布式网格图工作](https://arxiv.org/abs/2410.01657)|读边界的上下文和一致性要求。环只是让每个邻居读者在纸上可见|
|天气模型的换轴|[FourCastNet](https://arxiv.org/abs/2208.05419)、[cuFFTMp 使用约定](https://docs.nvidia.com/cuda/cufftmp/usage/api_usage.html)|用频域层说明全局位置的依赖。具体通信方法取决于变换布局，本章没有复现整套预报|
|集合成员上的贡献|[集合数据同化框架](https://arxiv.org/abs/2011.11635)|把已准备好的成员偏差抽象成按列分片的特征。归一化、观测算子与真实协方差估计不在成对位置原型内|
|分行求和与独立梯度工作|[序列并行](https://arxiv.org/abs/2205.05198)、[Megatron Core 的次序](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/tensor_parallel/layers.py#L854-L883)|前向分段、反向通信与独立工作可迁移。科学场中能用来重叠的有时只是几个逐元素核|

## 二　从契约走到具体实现

- 传送表按 [MPI 4.1 的全交换定义](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node128.htm) 逐对核对，结合 [mpi4py 入口](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Comm.pyx#L1049-L1066)。主机实际为 MPICH。MPI 的元素、位移单位与本章按行切分的 PyTorch 参数分列。
- PyTorch 2.10.0 固定提交 449b1768。用 [DTensor 说明](https://docs.pytorch.org/docs/2.10/distributed.tensor.html)、[重新分布](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_redistribute.py#L861-L903)、[通信计数教程](https://docs.pytorch.org/tutorials/recipes/distributed_comm_debug_mode.html) 顺次读懂目标与意图。到 [Gloo 的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp#L1499-L1544) 后才能解释底层记录。显式的 dist.all_reduce 与 DTensor 的函数式调用分别追踪。
- 沿 [调试包装](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L70-L103) 核对序列化长度。对端的操作文字与本端调用记录不合时，回到同一提交的 [枚举表](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/Work.hpp#L15-L25)。这个重现只覆盖指定的 Gloo 调试路径。
- 昇腾的软件接口以 [HcclAllReduce](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclAllReduce.md) 和 [HcclAllGather](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclAllGather.md) 对照参数。这里查阅的是 9.1 系列文档，地区重定向有时无法重开。以实装扩展提交 3363ea59 的 [提交回调](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5315)、[事件等待](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1128-L1143) 和本次采集解释实际调用。实测环境的 CANN 路径为 cann-9.2.1。管理视图与事件字段不能单独推出路由和有效链路流量。
- NVIDIA 侧对照 [NCCL 2.28.9 文档](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2289/user-guide/docs/usage/collectives.html)、[选择逻辑](https://github.com/NVIDIA/nccl/blob/dbc86fd06e8b0c4517b95d8958a09ccacf9520c9/src/enqueue.cc#L1918-L1949)、[nccl-tests 的算法带宽定义](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md#L49-L99) 和 [工程调优案例](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/)。另读 [NCCL 2.28 的通信与计算融合](https://developer.nvidia.com/blog/fusing-communication-and-compute-with-new-device-api-and-copy-engine-collectives-in-nvidia-nccl-2-28/) 理解不同执行资源的选择。具体支持范围与硬件、构建、注册和调用路径有关。本章普通设备路径没有测这些扩展。
- [浮点精度说明](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html) 用于设计几种相加次序。[社区关于归约重复性的报告](https://github.com/NVIDIA/nccl/issues/2479) 是另一类检查的来源。不能用该报告说明昇腾的误差机制。八项拟合、逐步梯度和误差均由随书原型独立产生。

## 三　如何质疑本章

若你只想找一处能推翻原本判断的证据，拿 4 MiB 的归约记录，在两批中各查一次直接和拆开的配对差。再到 32 MiB 比照。若想给内核立项，先用当前部署的实现重复完整路径，证明消除某一笔开销真的改变第一次消费。若想按通信精度立项，先将主机输入舍入与真实归并分开，再复核更新轨迹。最后再看设备中断摘录，成功取数与确认稳定性依赖不同证据。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/Megatron-LM | [mappings.py · L380-L414](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/tensor_parallel/mappings.py#L380-L414) | b962f2ce7a5c |
| mpi4py/mpi4py | [Comm.pyx · L1049-L1066](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Comm.pyx#L1049-L1066) | 1c40e59629fc |
| pytorch/pytorch | [_redistribute.py · L789-L816](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_redistribute.py#L789-L816) | 449b17684101 |
| pytorch/pytorch | [_redistribute.py · L861-L903](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_redistribute.py#L861-L903) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L911-L933](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L911-L933) | 449b17684101 |
| pytorch/pytorch | [placement_types.py · L218-L256](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py#L218-L256) | 449b17684101 |
| pytorch/pytorch | [Functional.cpp · L180-L202](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/Functional.cpp#L180-L202) | 449b17684101 |
| pytorch/pytorch | [ProcessGroupGloo.cpp · L1499-L1544](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp#L1499-L1544) | 449b17684101 |
| pytorch/pytorch | [_collective_utils.py · L46-L66](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/_collective_utils.py#L46-L66) | 449b17684101 |
| pytorch/pytorch | [distributed_c10d.py · L2982-L3015](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L2982-L3015) | 449b17684101 |
| pytorch/pytorch | [ProcessGroup.hpp · L239-L267](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroup.hpp#L239-L267) | 449b17684101 |
| pytorch/pytorch | [Ops.cpp · L171-L194](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/Ops.cpp#L171-L194) | 449b17684101 |
| pytorch/pytorch | [Ops.cpp · L534-L551](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/Ops.cpp#L534-L551) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5270-L5315](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5315) | 3363ea59d49f |
| pytorch/pytorch | [ProcessGroupNCCL.cpp · L4433-L4489](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L4433-L4489) | 449b17684101 |
| NVIDIA/nccl | [collectives.cc · L107-L118](https://github.com/NVIDIA/nccl/blob/dbc86fd06e8b0c4517b95d8958a09ccacf9520c9/src/collectives.cc#L107-L118) | dbc86fd06e8b |
| NVIDIA/nccl | [enqueue.cc · L1918-L1949](https://github.com/NVIDIA/nccl/blob/dbc86fd06e8b0c4517b95d8958a09ccacf9520c9/src/enqueue.cc#L1918-L1949) | dbc86fd06e8b |
| pytorch/pytorch | [ProcessGroupNCCL.cpp · L5213-L5302](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L5213-L5302) | 449b17684101 |
| pytorch/pytorch | [nccl.cpp · L818-L927](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/cuda/nccl.cpp#L818-L927) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7493-L7554](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7493-L7554) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7590-L7660](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7590-L7660) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7636-L7657](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7636-L7657) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L305-L331](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L305-L331) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L4562-L4582](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4562-L4582) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L4737-L4749](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4737-L4749) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1216-L1227](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1216-L1227) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1128-L1143](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1128-L1143) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1168-L1191](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1168-L1191) | 3363ea59d49f |
| pytorch/pytorch | [ProcessGroupNCCL.cpp · L778-L818](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L778-L818) | 449b17684101 |
| pytorch/pytorch | [ProcessGroupWrapper.cpp · L573-L601](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L573-L601) | 449b17684101 |
| pytorch/pytorch | [ProcessGroupWrapper.cpp · L287-L326](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L287-L326) | 449b17684101 |
| pytorch/pytorch | [ProcessGroupWrapper.cpp · L70-L103](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L70-L103) | 449b17684101 |
| pytorch/pytorch | [ProcessGroupWrapper.cpp · L139-L177](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L139-L177) | 449b17684101 |
| pytorch/pytorch | [Work.hpp · L15-L25](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/Work.hpp#L15-L25) | 449b17684101 |
| pytorch/pytorch | [distributed_c10d.py · L3238-L3264](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L3238-L3264) | 449b17684101 |
| NVIDIA/nccl-tests | [PERFORMANCE.md · L49-L99](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md#L49-L99) | 826b3e67e00e |
| NVIDIA/Megatron-LM | [layers.py · L854-L883](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/tensor_parallel/layers.py#L854-L883) | b962f2ce7a5c |
| NVIDIA/Megatron-LM | [layers.py · L935-L965](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/tensor_parallel/layers.py#L935-L965) | b962f2ce7a5c |
