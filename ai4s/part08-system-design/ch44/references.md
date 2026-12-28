# 第 44 章参考资料与适用条件

[返回正文](README.md)

逐项来源记录固定源码、行段与摘要。实验所用输入只来自本书的已有公开或合成记录，以及本章新建的合成向量和三点环。

## 对手选择

[McGreivy 与 Hakim 原文](https://arxiv.org/html/2407.07218v1)的统计限于作者在特定流体问题与论文样本中所作的评价。对照[MeshGraphNets](https://arxiv.org/abs/2010.03409)、[PyG CPU 实践](https://pytorch.org/blog/how-to-accelerate/)、[PyTorch 稀疏图编译 RFC](https://dev-discuss.pytorch.org/t/pytorch-sparse-gnn-compiler-rfc/1644)、[PyTorch sparse.mm](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.mm.html)和 [cuSPARSE SpMM](https://docs.nvidia.com/cuda/cusparse/#cusparsespmm)区分接入与性能论断。版本的 CSR 适用算法与活动工作缓冲条件以所引用文档为准，未在 CUDA 上执行本章程序。

## 实际开关

[PhysicsNeMo 公开模块说明](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)用于查找入口。实际运行 2.2.2，三个安装文件与 072465a1 中的[边块](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L58-L97)、[合并入口](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L461-L495)和[工具函数](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/utils.py#L105-L133)字节摘要一致。另一个固定标签只看参数传递。MACE 看[方法限制](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L146-L171)，与[加速文档](https://mace-docs.readthedocs.io/en/latest/guide/cuda_acceleration.html)、[cuEquivariance 布局示例](https://docs.nvidia.com/cuda/cuequivariance/tutorials/pytorch/MACE.html)对读，不把版本条件相互推定。[NVIDIA 图发起的工程文章](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)讨论直线型图的重复发起开销，不可用于预测别的架构、拓扑和用户交付时间。

## 两套观测

重放原件从全书第 17、26 和 41 章的两次实验中另行提取。每组八个来源保留路径及摘要。第 17 章真实四次推理与训练、另行首调的 60 万边局部实验，第 26 章主表与库对照及其 msprof 阶段、CPU 回退，第 41 章几何表规定列。第 26 章设备代码阅读点是该章 lab/receive.cpp 的任务分工、lab/plan.py 的区间计划和 lab/industry.py 的库前向和反向适配。本章把其中的决定与正文 GitCode 锁定版本对齐。无采集计时与采集任务不能逐轮相减。

本章新增双流是 torch_npu 2.10.0.post7 [事件计时](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L179-L202)与[同步读取](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L238-L258)。另读 [Nsight Systems 手册](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)确认不同类型的时间线应分开检查。设备标记只能支持区间观察。三点环与整网结果没有相同输入规模。100 毫秒窗口、两种用户群、年度请求量与价值换算都是可改的课堂条件。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| Ascend/pytorch | [streams.py · L179-L202](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L179-L202) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L236](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L236) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L238-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L238-L258) | 3363ea59d49f |
| cann/ops-gnn | [api_reference.md · L248-L298](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/docs/zh/api_reference.md#L248-L298) | 38967cbf85a8 |
| cann/ops-gnn | [segment_csr.py · L36-L41](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/segment_csr.py#L36-L41) | 38967cbf85a8 |
| cann/ops-gnn | [pybind.cpp · L210-L223](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/pybind.cpp#L210-L223) | 38967cbf85a8 |
| cann/ops-gnn | [segment_csr.cpp · L1684-L1695](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/segment_csr/op_host/segment_csr.cpp#L1684-L1695) | 38967cbf85a8 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L150-L178](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/meshgraphnet/meshgraphnet.py#L150-L178) | 072465a1a568 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L224-L242](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/meshgraphnet/meshgraphnet.py#L224-L242) | 072465a1a568 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L344-L360](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/meshgraphnet/meshgraphnet.py#L344-L360) | 072465a1a568 |
| NVIDIA/physicsnemo | [mesh_edge_block.py · L58-L97](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L58-L97) | 072465a1a568 |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L270-L279](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L270-L279) | 072465a1a568 |
| NVIDIA/physicsnemo | [utils.py · L105-L133](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/utils.py#L105-L133) | 072465a1a568 |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L420-L449](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L420-L449) | 072465a1a568 |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L461-L495](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L461-L495) | 072465a1a568 |
| NVIDIA/physicsnemo | [utils.py · L218-L260](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/nn/module/gnn_layers/utils.py#L218-L260) | 072465a1a568 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L150-L244](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L150-L244) | 152ce8b5c6ed |
| Ascend/pytorch | [_fft_plan_cache.py · L7-L23](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/_fft_plan_cache.py#L7-L23) | 3363ea59d49f |
| Ascend/op-plugin | [fft_plan_op_api.h · L30-L58](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L30-L58) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L20-L51](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L20-L51) | 79a42714ebf7 |
| ACEsuit/mace | [wrapper_ops.py · L79-L110](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L79-L110) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L139-L171](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L139-L171) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L146-L171](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L146-L171) | e37c8583a8b1 |
