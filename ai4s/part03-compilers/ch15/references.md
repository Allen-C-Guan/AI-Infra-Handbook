# 第 15 章参考资料与适用条件

[返回正文](README.md)

本章把同一条几何汇聚放到固定输入、公共网格和单卡软件栈中复查。源码出处与本机执行边界分开。详细函数定位在正文相应论断处，另有固定位置的源文件与行段摘要。

## 实际形状从哪来

- [MeshGraphNets 原论文](https://arxiv.org/abs/2010.03409)、[代码仓库与数据说明](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/README.md#L62-L82)、[原始下载入口](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/download_dataset.sh#L23-L32)、[字段元数据](https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/meta.json)与[圆柱绕流验证集](https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/valid.tfrecord)。原始文件大小 1,363,987,289 字节。SHA-256 为 `79171fa282fcd4fd5ff93d13e04ade43e83c1b11a0b96eee0951e4e0ed37f3ca`。书中采用静态坐标和三角形，逐项核对数据类型、帧数、节点与边分布、重建的有序边摘要。公开文件保留在编写工作区，读本附统计和提取程序。离线替身只保留各组 N、E 与类型，不提供原场景的几何或性能参照。
- [GraphCast](https://arxiv.org/abs/2212.12794)、[MACE](https://arxiv.org/abs/2206.07697)、[NequIP](https://arxiv.org/abs/2101.03164)用于思考几何结构和状态的不同更新节奏。模型接入时另查具体实现、分区和求导请求。没有在这些网络上运行完整预报或训练。
- [LAMMPS 的候选邻居表](https://docs.lammps.org/Developer_par_neigh.html)与[重建选项](https://docs.lammps.org/neigh_modify.html)用于核对位移界的前提。小例只用固定边界的一维几何，未装入完整分子模拟系统。

## 前端语义与社区方案

- 对照 [PyTorch 2.10 编译接口](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html)、[动态形状说明](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html)、[核心概念](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html)、[零和一的特化](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html)、[高级选项](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html)和[日志选项](https://docs.pytorch.org/docs/2.10/logging.html)。是否会复用这份程序，以随书原始守卫和真实进入次数判断。
- [PyG 编译指南](https://pytorch-geometric.readthedocs.io/en/2.7.0/tutorial/compile.html)与[按大小组批](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/loader/dynamic_batch_sampler.html)属于不同层的决定。不要把动态批次的示例当成每个维度都应开放的依据。
- [重编译隔离的开发日志](https://docs.pytorch.org/devlogs/dynamo/2026-05-04-dynamo-isolate-recompiles/)记录了接口演进。书中用 2.10 的独立函数体重现，不要求更高版本具备相同共享行为。[缓存配置](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html)和 [JAX 持久化缓存](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)是查证冷启动口径的入口。可参考另一类模型的[工程优化记录](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/)，但本章不迁移其加速数字。

## 编译后端

- [NVIDIA TensorRT 动态形状](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dynamic-shapes.html)、[TensorRT for RTX 的优化配置](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/dynamic-shapes-basics.html)和[性能测量](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)用于区分可接受范围、优化点与真实流量。这里没有跑 CUDA 负载。
- [TorchAir 接入说明](https://www.hiascend.com/document/detail/zh/Pytorch/720/modthirdparty/torchairuseguide/torchair_00076.html)、[导图功能](https://www.hiascend.com/document/detail/zh/Pytorch/710/modthirdparty/torchairuseguide/torchair_00015.html)供了解术语。以安装的 torch_npu 2.10.0.post7 与其配套 TorchAir 源码和实际运行证据为准。单卡返回名 Ascend950DT_9582。实际使用的编译入口、实图转换与形状生成文件指纹保存在 GE 记录中。
- 两份原始模型程序均采用公开网格上的教学算子。未将数据集文件顺序解释为用户到达时间，未把 CPU 的守卫、缓存命中或单步耗时当作昇腾实测。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [cfd_model.py · L40-L61](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/cfd_model.py#L40-L61) | f5de0ede8430 |
| google-deepmind/deepmind-research | [dataset.py · L27-L54](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/dataset.py#L27-L54) | f5de0ede8430 |
| google-deepmind/deepmind-research | [common.py · L33-L50](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/common.py#L33-L50) | f5de0ede8430 |
| pytorch/pytorch | [guards.py · L3563-L3586](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/guards.py#L3563-L3586) | 449b17684101 |
| pytorch/pytorch | [extra_state.cpp · L157-L205](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/dynamo/extra_state.cpp#L157-L205) | 449b17684101 |
| pytorch/pytorch | [guards.cpp · L208-L237](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/dynamo/guards.cpp#L208-L237) | 449b17684101 |
| pytorch/pytorch | [guards.py · L4463-L4496](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/guards.py#L4463-L4496) | 449b17684101 |
| pytorch/pytorch | [guards.py · L4501-L4517](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/guards.py#L4501-L4517) | 449b17684101 |
| pytorch/pytorch | [symbolic_shapes.py · L5092-L5136](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/experimental/symbolic_shapes.py#L5092-L5136) | 449b17684101 |
| pytorch/pytorch | [symbolic_shapes.py · L7068-L7079](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/experimental/symbolic_shapes.py#L7068-L7079) | 449b17684101 |
| pytorch/pytorch | [builder.py · L3547-L3561](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/builder.py#L3547-L3561) | 449b17684101 |
| pytorch/pytorch | [builder.py · L3575-L3630](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/builder.py#L3575-L3630) | 449b17684101 |
| pytorch/pytorch | [decorators.py · L630-L661](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/decorators.py#L630-L661) | 449b17684101 |
| pytorch/pytorch | [decorators.py · L747-L762](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/decorators.py#L747-L762) | 449b17684101 |
| pytorch/pytorch | [codecache.py · L965-L984](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codecache.py#L965-L984) | 449b17684101 |
| pytorch/pytorch | [codecache.py · L1559-L1617](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codecache.py#L1559-L1617) | 449b17684101 |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L66-L104](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/dynamic_batch_sampler.py#L66-L104) | 76ff9c2ce18c |
| pytorch/pytorch | [utils.py · L1355-L1369](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/utils.py#L1355-L1369) | 449b17684101 |
| pytorch/pytorch | [config.py · L61-L81](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/config.py#L61-L81) | 449b17684101 |
| pytorch/pytorch | [cache_size.py · L135-L155](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/cache_size.py#L135-L155) | 449b17684101 |
| pytorch/pytorch | [cache_size.py · L169-L187](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/cache_size.py#L169-L187) | 449b17684101 |
| pytorch/pytorch | [convert_frame.py · L1668-L1709](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/convert_frame.py#L1668-L1709) | 449b17684101 |
| pytorch/pytorch | [extra_state.cpp · L190-L205](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/dynamo/extra_state.cpp#L190-L205) | 449b17684101 |
| pytorch/pytorch | [eval_frame.py · L371-L390](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/eval_frame.py#L371-L390) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1058](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1058) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1304-L1318](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1304-L1318) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1161-L1196](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1161-L1196) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1521-L1559](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1521-L1559) | 05552ce174dd |
| Ascend/torchair | [utils.py · L319-L349](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/utils.py#L319-L349) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1995-L2004](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1995-L2004) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L27-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L27-L62) | 05552ce174dd |
| NVIDIA/physicsnemo | [graph_cast_net.py · L351-L379](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/graphcast/graph_cast_net.py#L351-L379) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [graph_cast_net.py · L384-L409](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/graphcast/graph_cast_net.py#L384-L409) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [graph_cast_net.py · L131-L154](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/graphcast/graph_cast_net.py#L131-L154) | 152ce8b5c6ed |
| ACEsuit/mace | [utils.py · L440-L455](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L440-L455) | dfa569adf258 |
| mir-group/nequip | [grad_output.py · L214-L225](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L225) | 627ea6cea848 |
| google-deepmind/deepmind-research | [README.md · L62-L82](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/README.md#L62-L82) | f5de0ede8430 |
| google-deepmind/deepmind-research | [download_dataset.sh · L23-L32](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/download_dataset.sh#L23-L32) | f5de0ede8430 |
