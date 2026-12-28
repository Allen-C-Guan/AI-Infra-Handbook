# 第 34 章参考资料与适用条件

[返回正文](README.md)

本章用原理确定应该查看的状态，用固定版本确认控制点，再让双端、四端和单进程互相校验。PyTorch 固定到 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0，torch_npu 固定到 3363ea59d49f3e08cfd8d4a1f532b756ccda0682。滚动教程是实践背景，接口行为以 2.10 与本机事件为准。

## 状态与分配

[AdamW](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html) 说明参数、权重衰减和多张量更新的内存风险。本章用一张大矩阵改变 foreach 得到另一个方向的结果，不能由此推出全模型也会如此。[Storage](https://docs.pytorch.org/docs/2.10/storage.html)、[视图](https://docs.pytorch.org/docs/2.10/tensor_view.html) 与 [detach](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.detach.html) 用来区分有效值、跨度和存储。[CUDA 内存管理](https://docs.pytorch.org/docs/2.10/notes/cuda.html#memory-management)、[分配快照](https://docs.pytorch.org/docs/2.10/torch_cuda_memory.html) 和 [跨流登记](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.record_stream.html) 提供另一平台的对照。昇腾侧从 NP3 的登记、释放请求、挂事件、处理完成到扣除活跃量逐段核对，设备计数只支持本章观察的即时路径。

## 分组、预取与域

[ZeRO](https://arxiv.org/abs/1910.02054) 与 [DeepSpeed 实现说明](https://www.deepspeed.ai/tutorials/zero/) 支持按长期所有者分状态的思路。[PyTorch 的 FSDP2 说明](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html)、[使用教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)、[DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) 与 [TorchTitan 迁移讨论](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md) 一起使用。旧接口、默认策略和显式设置须分开。[AWS 与 PyTorch 的早期规模实践](https://pytorch.org/blog/efficient-large-scale-training-with-pytorch/) 说明分组和激活都会影响实际运行，仅用作问题背景。

PT18 指出普通 DDP 梯度就绪处的责任，PT10 可核 FSDP2 请求与消费结果之间的分支。实验不以 Python 函数进入次数代表集合通信次数，也不以通信事件的整段持续时间代表链路忙碌时间。两套完整设备采集分开留存。原始设备时钟上的同窗口求交与无采集计时互相独立。

## 科学输入与恢复

[网格模拟原论文](https://arxiv.org/abs/2010.03409) 和 [PhysicsNeMo MeshGraphNet](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html) 提供处理器、几何特征和选择重算的背景。静态边、坐标求导、成对表示和四端区域划分均用合成张量隔离机制，无真实模型训练或科学精度主张。

[Autograd 说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html)、[求导接口](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad.html)、[激活检查点](https://docs.pytorch.org/docs/2.10/checkpoint.html) 和 [PyTorch 工程文章](https://pytorch.org/blog/activation-checkpointing-techniques/) 用于区分保存、重放和分配峰值。[DCP](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html) 的模板、读取目标和安装顺序另核 state_dict.py 与 default_planner.py。重新分片实际测两端到单机和两端到两端，未覆盖多机共享存储或跨版本兼容。

若重跑后与表中结论不同，请先定位第一个改变的边界。先比较输入、程序和归约组，再按分配阶段比较读数。最后才用完整时间决定是否沿用策略。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [adamw.py · L20-L49](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/optim/adamw.py#L20-L49) | 449b17684101 |
| pytorch/pytorch | [adam.py · L215-L269](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/optim/adam.py#L215-L269) | 449b17684101 |
| pytorch/pytorch | [adam.py · L139-L199](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/optim/adam.py#L139-L199) | 449b17684101 |
| pytorch/pytorch | [optimizer.py · L1020-L1082](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/optim/optimizer.py#L1020-L1082) | 449b17684101 |
| Ascend/pytorch | [memory.py · L274-L345](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L274-L345) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1637-L1645](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1637-L1645) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1524-L1565](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1524-L1565) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3195-L3218](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3195-L3218) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3241-L3269](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3241-L3269) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L2516-L2529](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L2516-L2529) | 3363ea59d49f |
| pytorch/pytorch | [reducer.cpp · L872-L914](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L872-L914) | 449b17684101 |
| pytorch/pytorch | [_fully_shard.py · L130-L160](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L130-L160) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L120](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L120) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L429-L466](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L429-L466) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L303-L346](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L303-L346) | 449b17684101 |
| pytorch/pytorch | [_fsdp_collectives.py · L81-L110](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L81-L110) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L347-L422](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L347-L422) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param.py · L694-L714](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param.py#L694-L714) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L476-L496](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L476-L496) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L495-L580](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L495-L580) | 449b17684101 |
| pytorch/pytorch | [_fsdp_collectives.py · L114-L152](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L114-L152) | 449b17684101 |
| pytorch/pytorch | [_fully_shard.py · L433-L470](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fully_shard.py#L433-L470) | 449b17684101 |
| pytorch/pytorch | [_fsdp_param_group.py · L400-L421](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py#L400-L421) | 449b17684101 |
| pytorch/pytorch | [default_planner.py · L457-L498](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/default_planner.py#L457-L498) | 449b17684101 |
| pytorch/pytorch | [state_dict.py · L886-L902](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/state_dict.py#L886-L902) | 449b17684101 |
| pytorch/pytorch | [state_dict.py · L615-L654](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/state_dict.py#L615-L654) | 449b17684101 |
