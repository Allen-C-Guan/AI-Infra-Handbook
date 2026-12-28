# 第 26 章参考资料与适用条件

[返回正文](README.md)

要查的是一份输入交给了谁。正文在对应论断旁保留具体函数及行号。复核日期为工作区 2026 年 12 月 16 日。文档站的路径可能随版本变化。机器上实际装入的库、源码摘要和采集结果另见 lab/first 及 lab/second，二者各自保留，不以仓库版本推断所有部署。

## 从模型取得约束

[MeshGraphNets](https://arxiv.org/abs/2010.03409) 及 DeepMind 仓库 f5de0ede 中消息传递部分用于定位发送点、接收点和更新位置。八个点、偏斜长度、两轮共享参数的小实验是教学输入。不能拿这里的时间给完整科学模型排名。[Moderngpu 的分段归约说明](https://moderngpu.github.io/segreduce.html) 对照按段与按工作量分配以及跨块合并。[GE-SpMM](https://arxiv.org/abs/2007.03179) 对照 GPU 上稀疏行内的信息复用。图神经网络里按源点取特征的乘法与本章已有逐边消息的归并输入不同。第 20、21 章供横向回查。未从论文移入任何当前设备的加速数。

## 哪项能力真的在运行

- PyTorch 449b1768 与 Ascend/pytorch 3363ea59 分别对应测试中获取的版本信息。循 [C++ 登记教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) 及 [2.10 的 library 约定](https://docs.pytorch.org/docs/2.10/library.html) 看 Schema、Fake、求导登记和验证。用两种设备的检查结果与独立差分区分工具能查什么。用 [record_stream 的原始约定](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.record_stream.html) 解释分配器与执行依赖的分工，NPU 以本机扩展、分配器实现和事件实验再核一次。
- op-plugin 79a42714 是可定位的源码参照。将入口、复合分派与实际任务按名对照，不能据相同符号证明所有安装二进制逐字同源。用本机两条 CPU 退回诊断、八次同步复制及任务空窗一同裁定这次段和。另将 ops-gnn 38967cbf 编译为 950 目标，flat 与 batched 各自核对。是否自然接回导数另查，不能由前向任务代答。
- 按 [TQue](https://asc.gitcode.com/api/SIMD-API/basic_api/resource_management/TQue/TQue_intro.html)、[非对齐搬移优化示例](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_invalid_data_transfer.html)、方向各异的 DataCopyPad 与 3510 约束查清指令单位。对照 asc-devkit 89708cdf，按已装 CANN 9.2.1 头文件实际编译。CPU 调试手册 9.1 与工具手册 8.0.RC3 只作接口和概念索引。任务字段、目标和容量以本机实验为准。没有以理论带宽或占比相加预测收益。
- TorchAir 05552ce1 对照安装包内的图转换与生成代码，关键文件指纹在 inventory.json。结合外部库声明、容量和 ge_call 中生成的程序与路径选择查两种图入口。[社区有关 Dynamo 与 record_stream 的讨论](https://gitcode.com/Ascend/torchair/pull/4088) 涉及 ACL Graph，不能作为本章 GE 回调已修复的依据。[NPUGraph 说明](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/NPUGraph/docs/en/developer_notes/npugraph.md) 对照本机捕获与重放。另用覆盖旧结果的反例验证调用者真正取得的所有权。

## 何时推翻判断

两次主试验按同轮差支持某些尺寸的前向。引入图算子库的两次独立比较反转排序。对照相同输入摘要，可以排除数据不一致，不能排除调用历史、候选集合等因素。保留原始表、失败和不支持项，不能只摘出最有利的一次。实际目标只有 Ascend950DT_9582 真机，未执行 GPU 对照，未在 dav-2201 真机验收。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [core_model.py · L35-L51](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L35-L51) | f5de0ede8430 |
| google-deepmind/deepmind-research | [core_model.py · L58-L72](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L58-L72) | f5de0ede8430 |
| pytorch/pytorch | [native_functions.yaml · L8354-L8371](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8371) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L2696-L2706](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2706) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L22-L52](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52) | 79a42714ebf7 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L4520-L4530](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L4520-L4530) | 79a42714ebf7 |
| Ascend/op-plugin | [ScatterAddKernelNpuOpApi.cpp · L23-L36](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScatterAddKernelNpuOpApi.cpp#L23-L36) | 79a42714ebf7 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| cann/ops-gnn | [api_reference.md · L248-L298](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/docs/zh/api_reference.md#L248-L298) | 38967cbf85a8 |
| cann/ops-gnn | [segment_csr.py · L36-L41](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/segment_csr.py#L36-L41) | 38967cbf85a8 |
| cann/ops-gnn | [pybind.cpp · L210-L223](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/pybind.cpp#L210-L223) | 38967cbf85a8 |
| cann/ops-gnn | [segment_csr.cpp · L1684-L1695](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/segment_csr/op_host/segment_csr.cpp#L1684-L1695) | 38967cbf85a8 |
| cann/asc-devkit | [kernel_tpipe.h · L53-L82](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_tpipe.h#L53-L82) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_tpipe_impl.h · L241-L268](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_tpipe_impl.h#L241-L268) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_struct_data_copy.h · L187-L243](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_struct_data_copy.h#L187-L243) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_intf.h · L398-L425](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_operator_data_copy_intf.h#L398-L425) | 89708cdf4b65 |
| pytorch/pytorch | [library.py · L949-L978](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L949-L978) | 449b17684101 |
| Ascend/pytorch | [NPUStream.h · L119-L129](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.h#L119-L129) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.cpp · L517-L525](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.cpp#L517-L525) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.cpp · L417-L445](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.cpp#L417-L445) | 3363ea59d49f |
| pytorch/pytorch | [library.py · L1123-L1152](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1123-L1152) | 449b17684101 |
| pytorch/pytorch | [library.py · L1609-L1663](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1609-L1663) | 449b17684101 |
| pytorch/pytorch | [autograd_registration.py · L72-L94](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/autograd_registration.py#L72-L94) | 449b17684101 |
| Ascend/pytorch | [Stream.cpp · L105-L110](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Stream.cpp#L105-L110) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.cpp · L838-L847](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.cpp#L838-L847) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L28-L69](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L69) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3587-L3608](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3587-L3608) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1637-L1644](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1637-L1644) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1551-L1563](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1551-L1563) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3195-L3215](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3195-L3215) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3241-L3288](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3241-L3288) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L2339-L2348](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L2339-L2348) | 3363ea59d49f |
| Ascend/torchair | [index_add.py · L54-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L54-L62) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L12-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L12-L15) | 05552ce174dd |
| Ascend/torchair | [custom_op_pre_scan.py · L138-L175](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_pre_scan.py#L138-L175) | 05552ce174dd |
| Ascend/torchair | [custom_op_codegen_common.py · L1654-L1686](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_common.py#L1654-L1686) | 05552ce174dd |
| Ascend/torchair | [custom_op_codegen_python.py · L328-L339](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_python.py#L328-L339) | 05552ce174dd |
| Ascend/pytorch | [streams.py · L113-L172](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L113-L172) | 3363ea59d49f |
| Ascend/torchair | [custom_op_codegen_python.py · L116-L167](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_python.py#L116-L167) | 05552ce174dd |
| Ascend/torchair | [custom_op_codegen_cpp.py · L381-L400](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_cpp.py#L381-L400) | 05552ce174dd |
| Ascend/torchair | [custom_op_codegen_cpp.py · L403-L426](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_cpp.py#L403-L426) | 05552ce174dd |
| Ascend/torchair | [custom_op_codegen_cpp.py · L73-L79](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/custom_op_codegen_cpp.py#L73-L79) | 05552ce174dd |
| Ascend/pytorch | [from_blob.cpp · L35-L53](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/from_blob.cpp#L35-L53) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.cpp · L484-L515](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.cpp#L484-L515) | 3363ea59d49f |
| Ascend/pytorch | [graphs.py · L591-L652](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L591-L652) | 3363ea59d49f |
| Ascend/pytorch | [graphs.py · L874-L930](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L874-L930) | 3363ea59d49f |
