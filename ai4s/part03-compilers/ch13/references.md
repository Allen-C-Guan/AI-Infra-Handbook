# 第 13 章参考资料与适用条件

[返回正文](README.md)

- [MeshGraphNets 论文](https://arxiv.org/abs/2010.03409)、[PhysicsNeMo 中一个实现的结构](https://docs.nvidia.com/physicsnemo/26.05/user-guide/model_architecture/meshgraphnet.html)、[PyG 的孤立节点说明](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.data.Data.html)与[编译建议](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/compile.html)供确认数据合同。PyG 的最小归约输出、从全边表推节点数、模型委托的目标域是三件不同的事。按实际实现逐一核查。
- [PyTorch 2 论文](https://docs.pytorch.org/assets/pytorch2-2.pdf)、[Dynamo 解释机制](https://docs.pytorch.org/docs/main/torch.compiler_dynamo_deepdive.html)、[2.10 编译参数](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html)和[2.10 日志说明](https://docs.pytorch.org/docs/2.10/logging.html)用于搭建捕获实验。[常见图中断](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.common_graph_breaks.html)中的取值示例要和具体参数、版本一起读。本章不沿用早期版本对 fullgraph 的推断。
- [FakeTensor](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_fake_tensor.html)、[两种符号整数](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html)、[数据条件排查](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting_guardon_errors.html)与[开发团队的背景讨论](https://dev-discuss.pytorch.org/t/backed-to-unbacked-from-guardable-to-guardless-shapes-in-pytorch/3333)用来识别追踪位置与可证条件。在线技术说明覆盖不同版本。实验以固定源码、实际字节码和原始诊断为准。
- [PyTorch 2.10 条件操作](https://docs.pytorch.org/docs/2.10/generated/torch.cond.html)、[自定义算子教程](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)、[开发者对算子边界的讨论](https://dev-discuss.pytorch.org/t/custom-ops-under-torch-compile-autograd-function-vs-torch-library-custom-op/3338)与[工程案例](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/)用来选择修复位置。原型限制保留，模型特定的加速数字不迁移。
- [NVIDIA 对动态模式的应对](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/handling-dynamic-patterns.html)、[TorchAir 的图记录](https://www.hiascend.com/document/detail/zh/Pytorch/2600/modthirdparty/torchairuseguide/docs/zh/ascend_ir/features/basic/debug_save.md)和 [torch.nonzero](https://docs.pytorch.org/docs/2.10/generated/torch.nonzero.html)用来分清捕获前端、后端图、CUDA Graph 重放与硬件等待。设备实测与安装包离线验证分列。
- [点式物理约束](https://arxiv.org/abs/1711.10561)与[可变步数模拟](https://arxiv.org/abs/1806.07366)只提供迁移问题的动机。随书数据皆为合成数值。

## 转换器定位

按直接调用的重载查看，范围从登记处到相应函数末行。直接抛错的函数也保留。文件摘要来自安装包。

- [aten.max.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/max.py#L11-L17)
- [aten._local_scalar_dense.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_local_scalar_dense.py#L4-L7)
- [aten.ge.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ge.py#L45-L56)
- [aten.ge.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ge.py#L65-L69)
- [aten.new_zeros.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/new_zeros.py#L12-L32)
- [aten.index_add.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L5-L62)
- [aten.ones_like.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ones_like.py#L10-L30)
- [aten.clamp.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/clamp.py#L28-L36)
- [aten.arange.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/arange.py#L7-L24)
- [aten.index_select.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15)
- [aten.add.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/add.py#L15-L26)
- [aten.lt.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/lt.py#L5-L9)
- [aten.lt.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/lt.py#L13-L17)
- [aten.bitwise_and.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_and.py#L10-L18)
- [aten.select.int](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select.py#L16-L20)
- [aten.eq.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/eq.py#L16-L21)
- [aten.eq.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/eq.py#L34-L40)
- [aten.slice.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/slice.py#L16-L43)
- [aten.all.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/all.py#L5-L10)
- [aten.bitwise_not.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_not.py#L10-L17)
- [aten.bitwise_or.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_or.py#L12-L20)
- [aten.where.self](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/where.py#L11-L16)
- [aten.le.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/le.py#L58-L72)
- [aten.unsqueeze.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/unsqueeze.py#L11-L14)
- [aten.zeros_like.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/zeros_like.py#L10-L24)
- [aten.gt.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/gt.py#L20-L26)
- [aten.nonzero.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/nonzero.py#L4-L7)

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/physicsnemo | [mesh_node_block.py · L84-L91](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_node_block.py#L84-L91) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L337-L346](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L337-L346) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L296-L304](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L296-L304) | 152ce8b5c6ed |
| pyg-team/pytorch_geometric | [_scatter.py · L47-L70](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/utils/_scatter.py#L47-L70) | 76ff9c2ce18c |
| pytorch/pytorch | [__init__.py · L2577-L2585](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/__init__.py#L2577-L2585) | 449b17684101 |
| pytorch/pytorch | [tensor.py · L1028-L1046](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/tensor.py#L1028-L1046) | 449b17684101 |
| pytorch/pytorch | [eval_frame.py · L946-L953](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/eval_frame.py#L946-L953) | 449b17684101 |
| pytorch/pytorch | [convert_frame.py · L1335-L1348](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/convert_frame.py#L1335-L1348) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L1291-L1317](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L1291-L1317) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L967-L988](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L967-L988) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L2902-L2925](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L2902-L2925) | 449b17684101 |
| pytorch/pytorch | [resume_execution.py · L362-L377](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/resume_execution.py#L362-L377) | 449b17684101 |
| pytorch/pytorch | [guards.py · L3563-L3587](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/guards.py#L3563-L3587) | 449b17684101 |
| pytorch/pytorch | [config.py · L95-L100](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/config.py#L95-L100) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L797-L815](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L797-L815) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L730-L740](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L730-L740) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L829-L838](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L829-L838) | 449b17684101 |
| pytorch/pytorch | [fake_impls.py · L663-L683](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_impls.py#L663-L683) | 449b17684101 |
| pytorch/pytorch | [symbolic_shapes.py · L4933-L4950](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/experimental/symbolic_shapes.py#L4933-L4950) | 449b17684101 |
| pytorch/pytorch | [tensor.py · L1512-L1523](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/tensor.py#L1512-L1523) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L1717-L1734](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/__init__.py#L1717-L1734) | 449b17684101 |
| pytorch/pytorch | [aot_autograd.py · L116-L131](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/aot_autograd.py#L116-L131) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1072](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1072) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1761-L1787](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1761-L1787) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1616-L1626](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1616-L1626) | 05552ce174dd |
| Ascend/torchair | [max.py · L11-L17](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/max.py#L11-L17) | 05552ce174dd |
| Ascend/torchair | [_local_scalar_dense.py · L4-L7](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_local_scalar_dense.py#L4-L7) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L5-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L5-L62) | 05552ce174dd |
| Ascend/torchair | [nonzero.py · L4-L7](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/nonzero.py#L4-L7) | 05552ce174dd |
| Ascend/torchair | [ge.py · L45-L56](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ge.py#L45-L56) | 05552ce174dd |
| Ascend/torchair | [ge.py · L65-L69](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ge.py#L65-L69) | 05552ce174dd |
| Ascend/torchair | [new_zeros.py · L12-L32](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/new_zeros.py#L12-L32) | 05552ce174dd |
| Ascend/torchair | [ones_like.py · L10-L30](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ones_like.py#L10-L30) | 05552ce174dd |
| Ascend/torchair | [clamp.py · L28-L36](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/clamp.py#L28-L36) | 05552ce174dd |
| Ascend/torchair | [arange.py · L7-L24](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/arange.py#L7-L24) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [add.py · L15-L26](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/add.py#L15-L26) | 05552ce174dd |
| Ascend/torchair | [lt.py · L5-L9](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/lt.py#L5-L9) | 05552ce174dd |
| Ascend/torchair | [lt.py · L13-L17](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/lt.py#L13-L17) | 05552ce174dd |
| Ascend/torchair | [bitwise_and.py · L10-L18](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_and.py#L10-L18) | 05552ce174dd |
| Ascend/torchair | [select.py · L16-L20](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select.py#L16-L20) | 05552ce174dd |
| Ascend/torchair | [eq.py · L16-L21](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/eq.py#L16-L21) | 05552ce174dd |
| Ascend/torchair | [eq.py · L34-L40](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/eq.py#L34-L40) | 05552ce174dd |
| Ascend/torchair | [slice.py · L16-L43](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/slice.py#L16-L43) | 05552ce174dd |
| Ascend/torchair | [all.py · L5-L10](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/all.py#L5-L10) | 05552ce174dd |
| Ascend/torchair | [bitwise_not.py · L10-L17](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_not.py#L10-L17) | 05552ce174dd |
| Ascend/torchair | [bitwise_or.py · L12-L20](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bitwise_or.py#L12-L20) | 05552ce174dd |
| Ascend/torchair | [where.py · L11-L16](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/where.py#L11-L16) | 05552ce174dd |
| Ascend/torchair | [le.py · L58-L72](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/le.py#L58-L72) | 05552ce174dd |
| Ascend/torchair | [unsqueeze.py · L11-L14](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/unsqueeze.py#L11-L14) | 05552ce174dd |
| Ascend/torchair | [zeros_like.py · L10-L24](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/zeros_like.py#L10-L24) | 05552ce174dd |
| Ascend/torchair | [gt.py · L20-L26](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/gt.py#L20-L26) | 05552ce174dd |
