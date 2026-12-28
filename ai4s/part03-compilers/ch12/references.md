# 第 12 章参考资料与适用条件

[返回正文](README.md)

- [PyTorch 2 论文](https://docs.pytorch.org/assets/pytorch2-2.pdf)与[作者的教程入口](https://pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/)、[2.10 编译接口](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html)、[Dynamo 后端协议](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_custom_backends.html)与[PyG 的编译建议](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/compile.html)用于区分图捕获、断点、后端返回与真正的执行。网页版本不一，行为以 PyTorch 2.10.0+cpu 与固定源码为准。
- [Inductor 设计讨论](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)、[CPU 代码生成与向量化](https://dev-discuss.pytorch.org/t/torchinductor-update-9-harden-vectorization-support-and-enhance-loop-optimizations-in-torchinductor-cpp-backend/2442)、[官方 CPU 调试实例](https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html)、[融合示例](https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/)与[CPU 推理工程](https://pytorch.org/blog/accelerated-cpu-inference/)提示应收集何种调度和包装记录。不要将 GPU 逐点融合的举例外推到 CPU 索引归约。
- [MeshGraphNets](https://arxiv.org/abs/2010.03409)、[Fourier Neural Operator](https://arxiv.org/abs/2010.08895)、[物理约束训练](https://arxiv.org/abs/1711.10561)、[连续深度模型](https://arxiv.org/abs/1806.07366)提供四类任务背景。标本只保留足以改变编译选择的部分，图规模与时间不可当作原模型指标。
- [函数化](https://docs.pytorch.org/docs/2.14/generated/torch.func.functionalize.html)解释去掉原位操作后为何还可能写回。[实信号逆变换](https://docs.pytorch.org/docs/2.15/generated/torch.fft.irfft.html)用于核对原长度与奇偶性。[NVIDIA 的 FNO 参考](https://docs.nvidia.com/physicsnemo/26.05/physicsnemo/api/models/fnos.html)、[MeshGraphNet](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html)及后文固定版本中的图网络和频域模块分别定位通道收缩、二端取数与归约。
- [Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)、[Ascend PyTorch Profiler](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/ascend_pytorch_profiler/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md)、[TorchAir 图记录](https://www.hiascend.com/document/detail/zh/Pytorch/2600/modthirdparty/torchairuseguide/docs/zh/ascend_ir/features/basic/debug_save.md)帮助确定待交付的硬件活动、关联字段与等待时刻。主机记录与真机结果分列，TorchAir 用实际安装文件校对固定提交。

## 直接转换器逐项索引

按实际试验捕获的重载核对转换器，其中也有抛出异常的入口。安装文件摘要记录在 air.json。下列每项从登记位置到对应函数体结束。

- [aten.index_select.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15)
- [aten.sub.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/sub.py#L13-L22)
- [aten.mul.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L28-L44)
- [aten.mul.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L52-L56)
- [aten.index_add.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L5-L62)
- [aten.expand.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L12-L23)
- [aten._fft_r2c.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_fft_r2c.py#L4-L13)
- [aten.select.int](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select.py#L16-L20)
- [aten.pow.Tensor_Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/pow.py#L25-L29)
- [aten.add.Tensor](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/add.py#L15-L26)
- [aten.ones_like.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ones_like.py#L10-L30)
- [aten.mean.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mean.py#L10-L18)
- [aten.div.Scalar](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/div.py#L28-L32)
- [aten.sum.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/sum.py#L68-L72)
- [aten.select_backward.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select_backward.py#L9-L25)
- [aten.roll.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12)

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/physicsnemo | [utils.py · L145-L151](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L145-L151) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L290-L304](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L290-L304) | 152ce8b5c6ed |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1189-L1197](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1189-L1197) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1203-L1226](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1203-L1226) | 449b17684101 |
| pytorch/pytorch | [registry.py · L74-L96](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/registry.py#L74-L96) | 449b17684101 |
| pytorch/pytorch | [graph_module.py · L459-L482](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/graph_module.py#L459-L482) | 449b17684101 |
| pytorch/pytorch | [output_graph.py · L2379-L2414](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/output_graph.py#L2379-L2414) | 449b17684101 |
| pytorch/pytorch | [node.py · L466-L488](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/node.py#L466-L488) | 449b17684101 |
| pytorch/pytorch | [graph.py · L1360-L1396](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/graph.py#L1360-L1396) | 449b17684101 |
| pytorch/pytorch | [registry.py · L119-L142](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/registry.py#L119-L142) | 449b17684101 |
| pytorch/pytorch | [inductor.py · L19-L31](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/inductor.py#L19-L31) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2803-L2821](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2803-L2821) | 449b17684101 |
| pytorch/pytorch | [debug.py · L581-L598](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/debug.py#L581-L598) | 449b17684101 |
| pytorch/pytorch | [debug.py · L626-L628](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/debug.py#L626-L628) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L4298-L4314](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_refs/__init__.py#L4298-L4314) | 449b17684101 |
| pytorch/pytorch | [decomposition.py · L215-L231](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L215-L231) | 449b17684101 |
| pytorch/pytorch | [decompositions.py · L2825-L2862](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_decomp/decompositions.py#L2825-L2862) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L3903-L3907](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3903-L3907) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L4000-L4019](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4000-L4019) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L4055-L4069](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4055-L4069) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L2757-L2778](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2757-L2778) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L2823-L2857](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2823-L2857) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L3552-L3584](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3552-L3584) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L2942-L2951](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2942-L2951) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L6016-L6024](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L6016-L6024) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5495-L5511](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5495-L5511) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5451-L5469](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5451-L5469) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5534-L5549](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5534-L5549) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L1119-L1144](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L1119-L1144) | 449b17684101 |
| pytorch/pytorch | [exported_program.py · L1422-L1462](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/export/exported_program.py#L1422-L1462) | 449b17684101 |
| pytorch/pytorch | [_unlift.py · L292-L338](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/export/_unlift.py#L292-L338) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L1466-L1500](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1466-L1500) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L1653-L1673](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1653-L1673) | 449b17684101 |
| NVIDIA/physicsnemo | [spectral_layers.py · L72-L99](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/spectral_layers.py#L72-L99) | 152ce8b5c6ed |
| pytorch/pytorch | [SpectralOps.cpp · L198-L218](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L198-L218) | 449b17684101 |
| pytorch/pytorch | [decomposition.py · L293-L318](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L293-L318) | 449b17684101 |
| pytorch/pytorch | [ir.py · L7693-L7703](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L7693-L7703) | 449b17684101 |
| pytorch/pytorch | [ir.py · L8296-L8314](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L8296-L8314) | 449b17684101 |
| pytorch/pytorch | [wrapper.py · L2116-L2137](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/wrapper.py#L2116-L2137) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L2155-L2168](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L2155-L2168) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L3029-L3034](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3029-L3034) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L218-L247](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L218-L247) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L246-L273](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L246-L273) | 449b17684101 |
| NVIDIA/physicsnemo | [gradients.py · L64-L94](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py#L64-L94) | 152ce8b5c6ed |
| pytorch/pytorch | [eager_transforms.py · L1387-L1397](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1387-L1397) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2251-L2276](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2251-L2276) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2361-L2385](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2361-L2385) | 449b17684101 |
| pytorch/pytorch | [ir.py · L5550-L5587](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L5550-L5587) | 449b17684101 |
| pytorch/pytorch | [symbolic_convert.py · L578-L630](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L578-L630) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L896-L925](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/npu_fx_compiler.py#L896-L925) | e1118e8b0fc1 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1072](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1072) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1073-L1107](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1073-L1107) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1761-L1785](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1761-L1785) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1616-L1626](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1616-L1626) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L26-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L26-L62) | 05552ce174dd |
| Ascend/torchair | [expand.py · L11-L23](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L11-L23) | 05552ce174dd |
| Ascend/torchair | [mul.py · L28-L44](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L28-L44) | 05552ce174dd |
| Ascend/torchair | [_fft_r2c.py · L4-L13](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_fft_r2c.py#L4-L13) | 05552ce174dd |
| Ascend/torchair | [roll.py · L4-L12](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12) | 05552ce174dd |
| Ascend/pytorch | [LocalScalarDenseNpu.cpp · L14-L34](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp#L14-L34) | 3363ea59d49f |
| Ascend/pytorch | [_trace_view_parser.py · L71-L105](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/analysis/prof_view/_trace_view_parser.py#L71-L105) | 3363ea59d49f |
| pytorch/pytorch | [config.py · L60-L83](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/config.py#L60-L83) | 449b17684101 |
| pytorch/pytorch | [cache_size.py · L169-L187](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/cache_size.py#L169-L187) | 449b17684101 |
| pytorch/pytorch | [convert_frame.py · L1676-L1702](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/convert_frame.py#L1676-L1702) | 449b17684101 |
| Ascend/torchair | [index_select.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [sub.py · L13-L22](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/sub.py#L13-L22) | 05552ce174dd |
| Ascend/torchair | [mul.py · L52-L56](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L52-L56) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L5-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L5-L62) | 05552ce174dd |
| Ascend/torchair | [expand.py · L12-L23](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L12-L23) | 05552ce174dd |
| Ascend/torchair | [select.py · L16-L20](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select.py#L16-L20) | 05552ce174dd |
| Ascend/torchair | [pow.py · L25-L29](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/pow.py#L25-L29) | 05552ce174dd |
| Ascend/torchair | [add.py · L15-L26](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/add.py#L15-L26) | 05552ce174dd |
| Ascend/torchair | [ones_like.py · L10-L30](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/ones_like.py#L10-L30) | 05552ce174dd |
| Ascend/torchair | [mean.py · L10-L18](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mean.py#L10-L18) | 05552ce174dd |
| Ascend/torchair | [div.py · L28-L32](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/div.py#L28-L32) | 05552ce174dd |
| Ascend/torchair | [sum.py · L68-L72](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/sum.py#L68-L72) | 05552ce174dd |
| Ascend/torchair | [select_backward.py · L9-L25](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/select_backward.py#L9-L25) | 05552ce174dd |
