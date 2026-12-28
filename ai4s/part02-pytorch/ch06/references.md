# 第 6 章参考资料与适用条件

[返回正文](README.md)

- 从 [MeshGraphNets 原文](https://arxiv.org/abs/2010.03409)、[NVIDIA PhysicsNeMo 的实现](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)核对消息与聚合。只抽出目的重复的归约，并显式添加一份要保留的旧表。没有假定某个完整模型都调用同一个 ATen 操作。
- [PyTorch 工程团队的分派说明](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/)、[Edward Yang 的实现文章](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)、[社区调试指南](https://dev-discuss.pytorch.org/t/torchdispatchmode-for-debugging-testing-and-more/717)、[扩展设备登记](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)与 [ATen 走读](https://github.com/pytorch/pytorch/wiki/PyTorch-dispatcher-walkthrough)用于理解分派键、重新分派、Python 探针与默认实现。旧文章不能替代 2.10.0 的实际分派表与生成器。
- [Autograd 的版本检查](https://docs.pytorch.org/docs/2.10/notes/autograd.html)、[函数化的输入修改规则](https://docs.pytorch.org/docs/2.10/generated/torch.func.functionalize.html)和[确定性要求](https://docs.pytorch.org/docs/2.10/generated/torch.use_deterministic_algorithms.html)分别对照错误程序、FX 与 CUDA 分支。[CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)用于解释浮点与次序约束。没有 CUDA 设备时间。
- [aclnnIndexAdd](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnIndexAdd.md)定位两阶段接口。[TorchAir 图导出说明](https://www.hiascend.com/document/detail/zh/Pytorch/60RC2/modthirdparty/torchairuseguide/torchair_0012.html)只提供概念。版本以现场 CANN 9.2.1 头文件、torch_npu 2.10.0.post7、子模块实际安装文件与探针为准。设备查询失败不外推为产品不支持。

## 版本与复查界面

- 分派表由 backend.py查询，两次独立进程结果一致。导入扩展前的表已含组合默认。用 TORCH_SHOW_DISPATCH_TRACE=1 单独加载本机 CPU wheel 时未得到逐层日志，故以自己的命名空间、实际键集与显式默认 C++ 包装的运行结果做对照。没有在目标程序替换任何 ATen 内核。
- 对照 子模块引用及源码文件摘要，TorchAir 的 index_add.py 与 index_add_.py 两份均与安装文件一致。公开仓库链接取该子模块指向的 GitCode 版本。本机没有对应整个扩展的生成源文件和运行任务记录。OpAPI 宏的可行路线仅作条件分析。
- 引文锚点和文件摘要包含随包 torchgen、操作声明、CPU/CUDA、扩展与图转换所在的固定提交。自定义命名空间的教学日志和显式进入通用默认的 C++ 程序只用 CPU。服务负载来自合成网格。原始微秒与参数分别见首轮及重启进程。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [native_functions.yaml · L8354-L8374](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8374) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L438-L447](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L438-L447) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L379-L424](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L379-L424) | 449b17684101 |
| pytorch/pytorch | [gen.py · L1562-L1607](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/gen.py#L1562-L1607) | 449b17684101 |
| pytorch/pytorch | [register_dispatch_key.py · L764-L782](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L764-L782) | 449b17684101 |
| pytorch/pytorch | [register_dispatch_key.py · L928-L953](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L928-L953) | 449b17684101 |
| pytorch/pytorch | [OperatorEntry.cpp · L352-L384](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L352-L384) | 449b17684101 |
| pytorch/pytorch | [OperatorEntry.cpp · L387-L405](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L387-L405) | 449b17684101 |
| pytorch/pytorch | [OperatorEntry.cpp · L460-L470](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L460-L470) | 449b17684101 |
| pytorch/pytorch | [gen_variable_type.py · L604-L626](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/gen_variable_type.py#L604-L626) | 449b17684101 |
| pytorch/pytorch | [Dispatcher.h · L775-L796](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/Dispatcher.h#L775-L796) | 449b17684101 |
| pytorch/pytorch | [DispatchKeyExtractor.h · L186-L199](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L186-L199) | 449b17684101 |
| pytorch/pytorch | [DispatchKeyExtractor.h · L24-L49](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L24-L49) | 449b17684101 |
| pytorch/pytorch | [OperatorEntry.h · L182-L202](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.h#L182-L202) | 449b17684101 |
| pytorch/pytorch | [Dispatcher.h · L835-L851](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/Dispatcher.h#L835-L851) | 449b17684101 |
| pytorch/pytorch | [library.py · L280-L302](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L280-L302) | 449b17684101 |
| pytorch/pytorch | [profiler_util.py · L560-L573](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler_util.py#L560-L573) | 449b17684101 |
| pytorch/pytorch | [_python_dispatch.py · L53-L87](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/_python_dispatch.py#L53-L87) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1151-L1175](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1151-L1175) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1177-L1227](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1177-L1227) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1229-L1269](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1229-L1269) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L853-L860](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L42-L55](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L42-L55) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L160-L194](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L160-L194) | 449b17684101 |
| pytorch/pytorch | [gen_inplace_or_view_type.py · L533-L551](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/gen_inplace_or_view_type.py#L533-L551) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L1642-L1671](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1642-L1671) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1456-L1459](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1130-L1158](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1158) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1158-L1178](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1158-L1178) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1200-L1220](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1200-L1220) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1254-L1275](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1254-L1275) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1221-L1252](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1221-L1252) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1012-L1039](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1012-L1039) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1062-L1095](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1062-L1095) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1182-L1198](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1182-L1198) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1114-L1128](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1114-L1128) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L516-L527](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L516-L527) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L2696-L2708](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2708) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L22-L52](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L54-L77](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L54-L77) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L485-L493](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L485-L493) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L343-L381](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L343-L381) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L410-L453](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L410-L453) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L94-L119](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L94-L119) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpu.cpp · L24-L53](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L24-L53) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpu.cpp · L57-L78](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L57-L78) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L379-L404](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L379-L404) | 79a42714ebf7 |
| Ascend/op-plugin | [op_api_common.h · L449-L477](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L449-L477) | 79a42714ebf7 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| Ascend/pytorch | [CpuFallbackUtils.h · L16-L35](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35) | 3363ea59d49f |
| pytorch/pytorch | [CPUFallback.cpp · L141-L162](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/CPUFallback.cpp#L141-L162) | 449b17684101 |
| pytorch/pytorch | [CPUFallback.cpp · L317-L334](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/CPUFallback.cpp#L317-L334) | 449b17684101 |
| Ascend/torchair | [index_add.py · L56-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L56-L62) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L30-L46](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L30-L46) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L48-L57](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L48-L57) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L4-L29](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L4-L29) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L65-L77](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L65-L77) | 05552ce174dd |
| Ascend/torchair | [index_add_.py · L4-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add_.py#L4-L15) | 05552ce174dd |
| Ascend/pytorch | [profiler.py · L180-L217](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/profiler.py#L180-L217) | 3363ea59d49f |
