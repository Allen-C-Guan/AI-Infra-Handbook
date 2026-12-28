# 第 1 章参考资料与适用条件

[返回正文](README.md)

## 全景问题

[Wang 等人的综述](https://www.nature.com/articles/s41586-023-06221-2)讨论数据、建模与科学发现的多个环节。[物理信息方法综述](https://www.nature.com/articles/s42254-021-00314-5)、[SINDy](https://arxiv.org/abs/1509.03580)和[自动化实验室案例](https://www.nature.com/articles/s41586-023-06734-w)帮助区分预测、反演、方程识别与外部验证。案例只取系统交接关系，不采用其发现数量或成功率作本章数字。

## 模型与行业实现

- 天气以原版 [FourCastNet](https://arxiv.org/pdf/2202.11214)、[Pangu-Weather](https://arxiv.org/abs/2211.02556)、[GraphCast](https://arxiv.org/abs/2212.12794)、[GenCast](https://www.nature.com/articles/s41586-024-08252-9) 对比。配合[盘古伪代码](https://github.com/198808xc/Pangu-Weather)、[对其架构的独立研究](https://gmd.copernicus.org/articles/17/8873/2024/gmd-17-8873-2024.html)、[移窗边界问题报告](https://github.com/NVIDIA/physicsnemo/issues/1599)和 [NVIDIA 的球面算子说明](https://developer.nvidia.com/blog/?p=68433)。移动的仓库分支仅提供检索方向，社区问题用于设计负例，不据此认定某版存在缺陷。GraphCast 与 GenCast 分别查同一固定版本 weathernext1_graph 与 weathernext1_gen 包内文件。两个时间步不能混用。另参照 [FGN](https://arxiv.org/abs/2506.10772)，避免把所有概率预报都写成相同扩散循环。
- 工程计算对照 [MeshGraphNets](https://arxiv.org/abs/2010.03409)、[FNO](https://arxiv.org/abs/2010.08895)、[PINN](https://arxiv.org/abs/1711.10561) 和 [Poseidon](https://arxiv.org/abs/2405.19101)。[PhysicsNeMo 26.05 文档](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)与固定 Git 提交分别引用。处理器、PyG 路线与 do_concat_trick 取自 Git 版本，不能默认与阅读文档中所有实现完全相同。
- [MACE](https://arxiv.org/abs/2206.07697)、[NequIP](https://arxiv.org/abs/2101.03164)提供几何模型背景。[成对表示的架构例子](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/)只讲张量轴和保存开销，程序用合成传感器，不涉及任何领域工作流程。

## 可观测性

对照 [PyTorch 2.10](https://docs.pytorch.org/docs/2.10/profiler.html)、[官方示例](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)与[昇腾 PyTorch 采集说明](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md)。本机使用 CPU 立即执行，记录事件序号、嵌套关系、张量形状和可见分配。使用昇腾仓库发布提交中的接口和当前用户指南说明如何补证。用户指南的 master 路径无法在同一发布提交按原名取得，因此实现只引用锁定的 Python 文件。npu-smi 初始化返回 -8020，本章不报告设备运行时间。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVlabs/FourCastNet | [afnonet.py · L58-L109](https://github.com/NVlabs/FourCastNet/blob/93360c1720a9f97aabf970689f21c9fad8737788/networks/afnonet.py#L58-L109) | 93360c1720a9 |
| 198808xc/Pangu-Weather | [pseudocode.py · L385-L442](https://github.com/198808xc/Pangu-Weather/blob/72bdd99096721e1a1f8912c37a9a3aff9ff0a4f2/pseudocode.py#L385-L442) | 72bdd9909672 |
| 198808xc/Pangu-Weather | [inference_iterative.py · L24-L42](https://github.com/198808xc/Pangu-Weather/blob/72bdd99096721e1a1f8912c37a9a3aff9ff0a4f2/inference_iterative.py#L24-L42) | 72bdd9909672 |
| google-deepmind/graphcast | [graphcast.py · L305-L329](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L305-L329) | f2f2c5117d2f |
| google-deepmind/graphcast | [graphcast.py · L408-L427](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L408-L427) | f2f2c5117d2f |
| google-deepmind/graphcast | [graphcast.py · L499-L518](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L499-L518) | f2f2c5117d2f |
| google-deepmind/graphcast | [graphcast.py · L364-L379](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L364-L379) | f2f2c5117d2f |
| google-deepmind/graphcast | [dpm_solver_plus_plus_2s.py · L160-L187](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L160-L187) | f2f2c5117d2f |
| pytorch/pytorch | [profiler.py · L645-L659](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/profiler/profiler.py#L645-L659) | 449b17684101 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L246-L273](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L246-L273) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [meshgraphnet.py · L352-L391](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L352-L391) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [meshgraphnet.py · L461-L486](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L461-L486) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_edge_block.py · L66-L97](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L66-L97) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L145-L151](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L145-L151) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_node_block.py · L81-L91](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_node_block.py#L81-L91) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L290-L304](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L290-L304) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L461-L495](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L461-L495) | 152ce8b5c6ed |
| Ascend/pytorch | [profiler.py · L201-L232](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/profiler.py#L201-L232) | 3363ea59d49f |
| Ascend/pytorch | [profiler.py · L296-L306](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/profiler.py#L296-L306) | 3363ea59d49f |
