# 第 33 章参考资料与适用条件

[返回正文](README.md)

对一项训练改动，要独立核查用户的损失定义、数据结构、通信实现与执行记录。本章在同一道小题里故意改变这四项中的一个。

## 从模型和已有工程经验确定问题

[Learning Mesh-Based Simulation with Graph Networks](https://arxiv.org/abs/2010.03409) 给出非均匀离散和变化网格的场景来源。四点读数、六张图和成对任务都是本章合成的控制输入，并非对论文模型精度的复现。位置权重由要评估的对象决定。按图平均、按点平均与面积积分是本课刻意对比的三种选择。

[Hugging Face 的梯度累积修正](https://huggingface.co/blog/gradient_accumulation) 与 [PyTorch 社区关于不同批量下梯度累积的讨论](https://discuss.pytorch.org/t/how-do-gradients-accumulate-when-using-different-batch-sizes-on-one-gpu-and-multiple-gpus/99148) 用来核清微批均值和全局有效量的区别。再对照 [Megatron Core 的分母传递](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/distributed/finalize_model_grads.py#L884-L900)，看流水线组广播与数据组求和的分工。这里没有执行 Megatron 或 NVIDIA 硬件试验。

## 逐层查证

- [DistributedDataParallel 文档](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html) 给出归并与钩子的使用约定。固定 PyTorch 提交 449b1768，从 [稠密梯度写入](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L371-L419) 对齐默认的乘写标记。再用同步诊断钩子把数值保留下来。观察原生和自定义两条路径时不合并事件计数。
- [通用 Join 机制](https://docs.pytorch.org/tutorials/advanced/generic_join.html) 和 [PyTorch 的通知代码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/algorithms/join.py#L298-L350) 提示要查用户额外操作相对于通知的先后。退出后的模型与动量对照只在 Gloo 两进程复验。对照 [AdamW](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html) 与实际记录时区分零梯度和没有梯度。
- PyG 的[拼接规则](https://pytorch-geometric.readthedocs.io/en/2.7.0/advanced/batching.html)、[动态组批的公开实现](https://pytorch-geometric.readthedocs.io/en/2.7.0/_modules/torch_geometric/loader/dynamic_batch_sampler.html)与[社区讨论](https://github.com/pyg-team/pytorch_geometric/discussions/10466) 分别用于解释数据布局、扫描和边界。真实程序导入 2.7.0 并记录其源文件摘要。另核固定的 2.8.0 和一个后续提交，只对这个源文件做比对，不声称其他版本全部运行过相同工作负载。
- [编译条件与开销](https://docs.pytorch.org/devlogs/dynamo/2025-06-04-inside-torch-compile-guards/)及[零与一的特化](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html) 帮助定位单例分支。本机仍以 重编译原因 和每次后端入口捕获的真实形状为准。对静态入口在 CPU 上另行调用 Inductor，动态入口用 FX 计数后端。二者都不等于设备核数。
- 昇腾普通 SUM 可以对照同版扩展的 [HcclAllreduce 回调](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5315)。对一次合并量的单位、梯度来源与后端操作需分层验证。双端实测单机 Ascend 950DT，物理卡、进程亲和与运行版本见每端 environment。分析器窗口与未开分析器的计时作业分开。

不要以代码声称启用了什么为结论。先找第一处偏离的键、权重或梯度。如果它们都没变，再以相同读者与相同达标条件评价调度收益。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/Megatron-LM | [finalize_model_grads.py · L884-L900](https://github.com/NVIDIA/Megatron-LM/blob/b962f2ce7a5c0440ddd4a2c44c85314f8e3a60e5/megatron/core/distributed/finalize_model_grads.py#L884-L900) | b962f2ce7a5c |
| pytorch/pytorch | [reducer.cpp · L872-L914](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L872-L914) | 449b17684101 |
| pytorch/pytorch | [reducer.cpp · L537-L556](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L537-L556) | 449b17684101 |
| pytorch/pytorch | [reducer.cpp · L371-L419](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L371-L419) | 449b17684101 |
| pytorch/pytorch | [reducer.cpp · L935-L947](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L935-L947) | 449b17684101 |
| pytorch/pytorch | [default_comm_hooks.cpp · L46-L58](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/default_comm_hooks.cpp#L46-L58) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1953-L1994](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1953-L1994) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1442-L1468](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1442-L1468) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1602-L1617](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1602-L1617) | 449b17684101 |
| pytorch/pytorch | [reducer.cpp · L1909-L1978](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L1909-L1978) | 449b17684101 |
| pytorch/pytorch | [reducer.cpp · L1827-L1885](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/distributed/c10d/reducer.cpp#L1827-L1885) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L104-L137](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/distributed.py#L104-L137) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1738-L1763](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1738-L1763) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1720-L1737](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1720-L1737) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1805-L1825](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1805-L1825) | 449b17684101 |
| pytorch/pytorch | [distributed.py · L1780-L1804](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/parallel/distributed.py#L1780-L1804) | 449b17684101 |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L66-L99](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/dynamic_batch_sampler.py#L66-L99) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L100-L107](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/dynamic_batch_sampler.py#L100-L107) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [batch.py · L82-L110](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/batch.py#L82-L110) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L159-L184](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L159-L184) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L77-L98](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/dynamic_batch_sampler.py#L77-L98) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L66-L99](https://github.com/pyg-team/pytorch_geometric/blob/726310a486eae37a89cd6359072b82bbbbb71579/torch_geometric/loader/dynamic_batch_sampler.py#L66-L99) | 726310a486ea |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L66-L99](https://github.com/pyg-team/pytorch_geometric/blob/45d0d08c62e787291af7cb2e107930795e44481f/torch_geometric/loader/dynamic_batch_sampler.py#L66-L99) | 45d0d08c62e7 |
| pytorch/pytorch | [join.py · L298-L350](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/algorithms/join.py#L298-L350) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5270-L5315](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5315) | 3363ea59d49f |
