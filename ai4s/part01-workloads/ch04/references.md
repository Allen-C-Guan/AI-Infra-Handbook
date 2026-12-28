# 第 4 章参考资料与适用条件

[返回正文](README.md)

## 调查边界

- 重读 [MeshGraphNets](https://arxiv.org/abs/2010.03409)、[MACE](https://arxiv.org/abs/2206.07697)、[PhysicsNeMo 26.05 模型文档](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)、[Earth2Studio 的任务与运行器](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)。模型模块和预报管线分别按所引用提交跟踪。仅对后者的独立工作项模块运行探针，无真实预报权重或整网验证。
- [PyTorch 分派器的开发说明](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/)、[PrivateUse1 教程](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)与[维护者的后端回退讨论](https://dev-discuss.pytorch.org/t/backend-fallbacks/195)帮助区分表项与实际执行。行为均按本章二进制、提交和重载重新核对。[函数化说明](https://docs.pytorch.org/docs/2.10/generated/torch.func.functionalize.html)与[编译后端接口](https://docs.pytorch.org/docs/stable/torch.compiler_custom_backends.html)用于区分图入口。外部[展开视图的讨论](https://github.com/pytorch/pytorch/issues/183986)只用来选取布局反例，不将问题单视为所用版本行为的依据。
- [JAX 的 at 语义](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html)、[分阶段编译](https://docs.jax.dev/en/latest/aot.html)和 [OpenXLA 架构](https://openxla.org/xla/architecture)用来复核中间表示与执行的区别。JAX CPU 降低过程只验证教学形状。NVIDIA [cuFFT 手册](https://docs.nvidia.com/cuda/cufft/index.html)查布局和工作区，[cuEquivariance 教程](https://docs.nvidia.com/cuda/cuequivariance/tutorials/stp.html)与[领域库的工程背景](https://developer.nvidia.com/cuequivariance)查表示段、系数和路径。两项试验均分开写清实测与源码边界。
- [昇腾的 TorchAir 说明](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/TorchAir/docs/en/overview.md)、[迁移文章](https://www.hiascend.com/developer/techArticles/20260227-1?envFlag=1)、[aclnnIndexAdd 文档入口](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnIndexAdd.md)提供版本检索线索。接口签名以本地 CANN 9.2.1 头文件为准。设备初始化查询仍报 -8020。本章没有条件证明硬件路径或性能。
- 安装包 torch_npu 的构建修订为 3363ea59。按 Git 树取两个 gitlink。op-plugin 锁在 79a42714，TorchAir 锁在 05552ce1。通过 GitCode 取得后者的 index_add.py，摘要与本机随包版本一致。另查 GitHub 的 [e1118e8b 文件](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L28-L61)，哈希不同，不能借另一个提交的行号引用本机实现。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/earth2studio | [work.py · L60-L75](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L60-L75) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L107-L142](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L107-L142) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L218-L266](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L218-L266) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L189-L215](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L215) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L586-L609](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L609) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L297-L310](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L297-L310) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L596-L620](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L596-L620) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L358-L391](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L358-L391) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L447-L462](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L447-L462) | afcd58c7bfc7 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L202-L273](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L202-L273) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_edge_block.py · L66-L97](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L66-L97) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L461-L495](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L461-L495) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L290-L304](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L290-L304) | 152ce8b5c6ed |
| pytorch/pytorch | [native_functions.yaml · L8354-L8370](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8370) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1151-L1198](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1151-L1198) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1203-L1230](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1203-L1230) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1229-L1260](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1229-L1260) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1456-L1459](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1130-L1169](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1169) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1196-L1252](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1196-L1252) | 449b17684101 |
| Ascend/pytorch | [.gitmodules · L1-L12](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/.gitmodules#L1-L12) | 3363ea59d49f |
| Ascend/torchair | [index_add.py · L28-L61](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L28-L61) | e1118e8b0fc1 |
| Ascend/torchair | [index_add.py · L1-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L1-L62) | 05552ce174dd |
| pytorch/pytorch | [register_dispatch_key.py · L763-L781](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L763-L781) | 449b17684101 |
| pytorch/pytorch | [register_dispatch_key.py · L926-L953](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L926-L953) | 449b17684101 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| Ascend/pytorch | [CpuFallbackUtils.h · L16-L35](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35) | 3363ea59d49f |
| Ascend/op-plugin | [op_plugin_functions.yaml · L2696-L2706](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2706) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L22-L76](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L76) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpu.cpp · L24-L75](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L24-L75) | 79a42714ebf7 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1070](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1070) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1118-L1146](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1118-L1146) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L4-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L4-L62) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L65-L77](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L65-L77) | 05552ce174dd |
| pytorch/pytorch | [CuFFTPlanCache.h · L29-L59](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L29-L59) | 449b17684101 |
| pytorch/pytorch | [CuFFTPlanCache.h · L283-L297](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L283-L297) | 449b17684101 |
| pytorch/pytorch | [CuFFTPlanCache.h · L324-L347](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L324-L347) | 449b17684101 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L24-L52](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L24-L52) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L106-L120](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L106-L120) | 79a42714ebf7 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5270-L5310](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5310) | 3363ea59d49f |
| pytorch/pytorch | [SegmentReduce.cpp · L386-L410](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L386-L410) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L853-L860](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L2998-L3001](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2998-L3001) | 449b17684101 |
