# 第 19 章参考资料与适用条件

[返回正文](README.md)

逐条定位与摘要 记录正文与本页引用的固定源文件、行范围与散列。资料核对以本章实验环境对应版本为边界。教学图、数值和代码为本章自行构造，未以他人图示或性能数字替代实验。

## 从模型提取问题

[MeshGraphNets](https://arxiv.org/abs/2010.03409) 用于找回网格更新、逐边状态与按接收点聚合的关系。模型中还有多层神经网络、边构造和时间推进。本章有意保留读取、标量边权、消息交接、梯度和端点更新，做可证伪的局部对照。观测站例子讨论不同变量来源的索引关系，不代表完整同化实现。规则网格、循环边界和负例均为合成题。

[GNNAdvisor](https://arxiv.org/abs/2006.06608) 与 [重排对 GNN 训练的实验研究](https://arxiv.org/abs/2409.11129) 提示在图结构、特征宽度与处理代价之间联合比较。仅改变边顺序时不用搬节点表。本章不把节点重排、存储格式和执行次序混作一个变量。GPU 上的[线程束合并原子操作文章](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/) 用于说明地址相同这个条件。

## 框架与设备

- 以 PyTorch 2.10 的 [index_select](https://docs.pytorch.org/docs/2.10/generated/torch.index_select.html)、[gather](https://docs.pytorch.org/docs/2.10/generated/torch.gather.html)、[scatter_add_](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_add_.html)、[scatter_](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_.html)、[expand](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html)、[argsort](https://docs.pytorch.org/docs/2.10/generated/torch.argsort.html) 等作为语义入口。ATen 与求导规则固定在 449b1768。两条社区讨论分别针对 [CUDA 取行版本差异](https://github.com/pytorch/pytorch/issues/200939) 和 [反向路径版本差异](https://github.com/pytorch/pytorch/issues/200940)，作为检查分支和版本的线索。没有把其他版本在特定 GPU 上的速比带进测量。
- CPU 使用单线程。CUDA 只做固定提交源码跟读，未测 GPU。PyTorch 的文档、非空索引校验和实机接收的类型范围分别记录。公开举例以 int64 编号为主。真实应用精度需要单独考虑 [舍入和求和次序](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)。
- torch_npu 2.10.0.post7 报告提交 3363ea59，核对该树的 [third_party/op-plugin](https://github.com/Ascend/pytorch/tree/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/third_party) 指向 79a42714。确认各重载的直接登记、计算后表项以及实际 CPU 回退日志。任务时间以本机给定版本为准。不能按某次回退给整个系列产品定性。
- CANN 9.2.1 的 [ops-nn 索引算子](https://gitcode.com/cann/ops-nn/tree/28d19e078fd2d4144a681eb20ed3261047256d0c/index) 对照 v9.2.1 的 28d19e07，按行取数、元素取数、index_add 与 scatter_add 四个实现分别锚定。以实际任务核对公开代码能够解释的选择，未假定二进制是该提交逐字编译。对于零步幅、隔列和存储形状，记录观测到的张量与事件，没有截获 CANN 内部描述符。
- 片上原型对应 [Ascend C Gather 文档](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html)。固定 asc-devkit 89708cdf 的声明、转发与 dav_3510 实现三份头文件，分别同本机头文件做过整份字节比较。例子只测试计数型 FP32 重载，单次计数 4736。偏移以字节计，不沿用 PyTorch 元素编号。只在已分配的单张 Ascend 950DT 上测试。

## 复核结论

保持合成输入与目标相同，交叉核对双精度独立参考、手工梯度、框架求导、重排和回退。独立进程保留两组原始样本和每轮次序。没有拿任务名当成确定的内核分工，没有把 UB 局部取数当成完整消息层，也没有把只看单次的模型推算当成真实回本点。详见 实验说明。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [derivatives.yaml · L901-L904](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L901-L904) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1876-L1889](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1876-L1889) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L730-L733](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L730-L733) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L2085-L2102](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2085-L2102) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L853-L860](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1499-L1503](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1499-L1503) | 449b17684101 |
| pytorch/pytorch | [native_functions.yaml · L8354-L8373](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8373) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1556-L1587](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1556-L1587) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1611-L1649](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1611-L1649) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1497-L1534](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1497-L1534) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L2066-L2083](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2066-L2083) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cu · L612-L616](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L612-L616) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cu · L518-L545](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L518-L545) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cu · L155-L172](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L155-L172) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cu · L29-L51](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L29-L51) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1456-L1459](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1130-L1154](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1154) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1193-L1256](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1193-L1256) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L2314-L2343](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2314-L2343) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1994-L2064](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1994-L2064) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cpp · L818-L850](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ScatterGatherKernel.cpp#L818-L850) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherKernel.cpp · L963-L974](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ScatterGatherKernel.cpp#L963-L974) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L159-L180](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L159-L180) | 449b17684101 |
| pytorch/pytorch | [ScatterGatherChecks.h · L12-L29](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/ScatterGatherChecks.h#L12-L29) | 449b17684101 |
| pytorch/pytorch | [native_functions.yaml · L8505-L8525](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8505-L8525) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L2696-L2707](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2707) | 79a42714ebf7 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L22-L52](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52) | 79a42714ebf7 |
| cann/ops-nn | [aclnn_index_add.cpp · L465-L487](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/inplace_scatter_add/op_host/op_api/aclnn_index_add.cpp#L465-L487) | 28d19e078fd2 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L4520-L4531](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L4520-L4531) | 79a42714ebf7 |
| Ascend/op-plugin | [ScatterAddKernelNpuOpApi.cpp · L23-L35](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScatterAddKernelNpuOpApi.cpp#L23-L35) | 79a42714ebf7 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| Ascend/op-plugin | [IndexSelectKernelNpuOpApi.cpp · L23-L36](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexSelectKernelNpuOpApi.cpp#L23-L36) | 79a42714ebf7 |
| Ascend/op-plugin | [GatherKernelNpuOpApi.cpp · L62-L73](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/GatherKernelNpuOpApi.cpp#L62-L73) | 79a42714ebf7 |
| cann/ops-nn | [aclnn_index_select.cpp · L200-L221](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_v2/op_api/aclnn_index_select.cpp#L200-L221) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_gather.cpp · L361-L376](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L361-L376) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_gather.cpp · L461-L485](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L461-L485) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_gather.cpp · L407-L437](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L407-L437) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L972-L982](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L972-L982) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L602-L626](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L602-L626) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L559-L576](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L559-L576) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L659-L704](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L659-L704) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L86-L106](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L86-L106) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L50-L56](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L50-L56) | 28d19e078fd2 |
| cann/asc-devkit | [kernel_operator_vec_gather_intf.h · L93-L104](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_operator_vec_gather_intf.h#L93-L104) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_vec_gather_intf_impl.h · L165-L181](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_operator_vec_gather_intf_impl.h#L165-L181) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_vec_gather_impl.h · L504-L524](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_vec_gather_impl.h#L504-L524) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_vec_gather_impl.h · L327-L357](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_vec_gather_impl.h#L327-L357) | 89708cdf4b65 |
