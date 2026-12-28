# 第 8 章参考资料与适用条件

[返回正文](README.md)

- [PyTorch 的向量与矩阵导数教程](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html)、[JAX 的变换指南](https://docs.jax.dev/en/latest/jacobian-vector-products.html)、[社区的批内依赖讨论](https://discuss.pytorch.org/t/how-to-calculate-jacobians-for-a-batch/217805)用于确定求和、按点取样和向量化反向的不同条件。[随机估计迹的论文](https://arxiv.org/abs/2312.14499)只用来划分估计与精确契约。
- [检查点文档](https://docs.pytorch.org/docs/2.10/checkpoint.html)、[PyTorch 工程文章](https://pytorch.org/blog/activation-checkpointing-techniques/)、[早期的次线性保存方法](https://arxiv.org/abs/1604.06174)与[动态重算](https://arxiv.org/abs/2006.09616)分别支持算法思路、API 限制和编译决策的对照，未转用原文性能数字。
- [PhysicsNeMo 的 PhysicsInformer](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/sym/eq/phy_informer.html)用于辨认公开接口。源码走读以 NVIDIA/physicsnemo 152ce8b5 为准。仅用公开模块中的自动微分计算与合成输入核验，不运行完整训练作业。
- [自定义反向教程](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)、[AOTAutograd 双重反向问题记录](https://github.com/pytorch/pytorch/issues/91469)及[cuEquivariance 的后端讨论](https://github.com/NVIDIA/cuEquivariance/issues/268)用于提问。按 2.10.0+cpu 的实际执行位置与返回值定结论。

## 核验边界

源码摘要包含固定 PyTorch、PhysicsNeMo、MACE、NequIP 与配套 TorchAir 文件。安装的 tanh 与 tanh_backward 转换器和两个固定文件逐项匹配。其他库的阅读范围以正文链接为准。MACE 与 NequIP 只核对输出语义，未运行。PhysicsNeMo 实际运行只取自动微分模块，比较全体输出收缩与特定对角读取。

计量原件保留普通网络的跨阶段持有者、每个方案的 CPU 张量分配事件与引擎事件计数。使用当前构建的内部 Kineto API，无法替代设备分配器或物理带宽。AOT 和显式 Inductor 测试分开运行。另一次探索日志保留八条输出和异常退出状态。这个进程没有提供可靠的最后一项结果。默认读者测试不重复异常路径。原始路径名已替换为工作区占位符，不影响失败地点。

CPU 配置为单线程，未独占整台主机。重复试验改变次序种子。有时间重叠的其他进程可能干扰绝对时间，书中保留两组原值，避免将很小的时间差写成平台优势。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [eager_transforms.py · L985-L1016](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L985-L1016) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L1084-L1118](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1084-L1118) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L350-L400](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L350-L400) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L586-L633](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L586-L633) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L431-L465](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L431-L465) | 449b17684101 |
| NVIDIA/physicsnemo | [train.py · L125-L140](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/examples/cfd/ldc_pinns/train.py#L125-L140) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [phy_informer.py · L139-L166](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/phy_informer.py#L139-L166) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [phy_informer.py · L190-L217](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/phy_informer.py#L190-L217) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [phy_informer.py · L234-L249](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/phy_informer.py#L234-L249) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [gradients.py · L64-L94](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py#L64-L94) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [gradients.py · L517-L528](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py#L517-L528) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [gradients.py · L129-L156](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py#L129-L156) | 152ce8b5c6ed |
| ACEsuit/mace | [utils.py · L33-L49](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L49) | dfa569adf258 |
| mir-group/nequip | [grad_output.py · L47-L70](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L47-L70) | 627ea6cea848 |
| pytorch/pytorch | [graph.py · L259-L289](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/graph.py#L259-L289) | 449b17684101 |
| pytorch/pytorch | [graph.py · L310-L324](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/graph.py#L310-L324) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1593-L1609](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1593-L1609) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L392-L415](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L392-L415) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1142-L1152](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1142-L1152) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1154-L1178](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1154-L1178) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1088-L1122](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1088-L1122) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1179-L1202](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1179-L1202) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1560-L1591](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1560-L1591) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1063-L1075](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1063-L1075) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1399-L1446](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1399-L1446) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L1382-L1395](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1382-L1395) | 449b17684101 |
| pytorch/pytorch | [runtime_wrappers.py · L2342-L2358](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L2342-L2358) | 449b17684101 |
| pytorch/pytorch | [runtime_wrappers.py · L2476-L2494](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L2476-L2494) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2930-L2951](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2951) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L3011-L3026](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3011-L3026) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L2707-L2710](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2707-L2710) | 449b17684101 |
| Ascend/torchair | [tanh.py · L12-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/tanh.py#L12-L15) | 05552ce174dd |
| Ascend/torchair | [tanh_backward.py · L10-L21](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/tanh_backward.py#L10-L21) | 05552ce174dd |
| Ascend/torchair | [detach.py · L4-L7](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/detach.py#L4-L7) | 05552ce174dd |
