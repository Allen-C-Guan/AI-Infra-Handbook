# 第 20 章参考资料与适用条件

[返回正文](README.md)

正文在需要判断的位置附上对应的源码行，独立程序和图表取自本章数据。资料与测试对应 2026 年 12 月工作区的安装环境。

## 负载与算法

[MeshGraphNets](https://arxiv.org/abs/2010.03409)、[MACE](https://arxiv.org/abs/2206.07697) 和 [NequIP](https://arxiv.org/abs/2101.03164) 提供模型背景。正文固定各自实现的调用点，比较接收编号、边状态、输出尺寸与两种边表约定。[MACE 社区的消息构造讨论](https://github.com/ACEsuit/mace/discussions/102) 也能帮助区分逐边计算与汇总。这里用合成消息隔离按接收点归约，没有测量三套网络或模拟器的整体加速。

[GE-SpMM](https://arxiv.org/abs/2007.03179) 涉及稀疏行的读取和特征维复用。[Modern GPU](https://moderngpu.github.io/segreduce.html) 对分段归约、局部结果、空段与预处理有具体说明。[torch-scatter CSR 文档](https://pytorch-scatter.readthedocs.io/en/latest/functions/segment_csr.html) 给出特定算子的接口与确定性说明，本章没有把它的保证套给其他实现。合并和覆盖的区别可对照 [PyTorch 社区关于重复下标的讨论](https://github.com/pytorch/pytorch/issues/31776)。

## 框架与 GPU

PyTorch 2.10.0 源码固定 449b1768。先查 [segment_reduce 的文档](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html) 再查实际入口。正文中逐位置循环和一维 CUB 的区别基于该提交的输出维数判断。内部标量检查需要结合真实设备路径判断等待。使用 [确定性设置](https://docs.pytorch.org/docs/2.10/generated/torch.use_deterministic_algorithms.html) 和 [数值说明](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html) 区分保证范围与有限次观测。

两份 CUDA 原型的设计参考了 NVIDIA 的[按键合并](https://developer.nvidia.com/blog/voting-and-shuffling-optimize-atomic-operations/)、[单计数器汇总](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/)与[掩码语义](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-match-functions)。生成 SM90 机器码用 CUDA 13.4.92。每次实际编译和链接，成员表和六个输入用 CPU 独立重放。没有 NVIDIA 实卡，不报告其耗时。

## 昇腾执行与接入

- torch_npu 2.10.0.post7 对应 3363ea59，按第 19 章核对的子模块指针选用 79a42714 的 op-plugin。后端路径和流属性读取由指定源码与现场记录相互印证。配置与分支还见 [TorchNPU 环境变量说明](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/apiref/ENV/docs/en/api/environment_variable/env_variable_list.md)。实验以默认单流与主机任务队列 1 为限。cached 有首轮错误与热身后未复现的记录，不能依照样本比例推断普遍错误概率。
- [CANN 的索引实现](https://gitcode.com/cann/ops-nn/tree/28d19e078fd2d4144a681eb20ed3261047256d0c/index) 对应 v9.2.1。实测使用相同版本安装件，不主张设备二进制等同于公开仓库的逐字编译结果。通用段和及其反向分别保留回退警告。
- 查 [DataCopyPad 搬入](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html)、[搬出](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.html)、[原子加](https://asc.gitcode.com/api/SIMD-API/basic_api/atomic_operations/SetAtomicAdd.html)、[ReduceSum](https://asc.gitcode.com/api/SIMD-API/adv_api/reduction_operations/ReduceSum_interface/ReduceSum-90.html) 和 [临时区查询](https://asc.gitcode.com/api/SIMD-API/adv_api/reduction_operations/ReduceSum_interface/GetReduceSumMaxMinTmpSize.html)。asc-devkit 89708cdf 的归约声明与 tiling、3510 的和与对齐实现、常量、原子接口头文件均与本机逐份核对。实际只有 dav-3510 的 UB 到本地设备 GM。源码中的关闭原子接口与新接口建议已在正文区分。

核验时应先由 实验手册 确认哪些工作包含在时钟里。新的图形、不同软件版本、外部流与多步科学精度仍需另行验证。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [core_model.py · L42-L55](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L42-L55) | f5de0ede8430 |
| ACEsuit/mace | [blocks.py · L917-L931](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/blocks.py#L917-L931) | dfa569adf258 |
| ACEsuit/mace | [scatter.py · L27-L48](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/tools/scatter.py#L27-L48) | dfa569adf258 |
| mir-group/nequip | [interaction_block.py · L192-L201](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/interaction_block.py#L192-L201) | 627ea6cea848 |
| mir-group/nequip | [_tp_scatter_base.py · L33-L39](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/_tp_scatter_base.py#L33-L39) | 627ea6cea848 |
| pytorch/pytorch | [Indexing.cu · L1193-L1255](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1193-L1255) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1052-L1111](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1052-L1111) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L516-L527](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L516-L527) | 449b17684101 |
| pytorch/pytorch | [Indexing.cu · L1130-L1154](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1154) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L391-L425](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L391-L425) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L432-L457](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L432-L457) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L413-L431](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L413-L431) | 449b17684101 |
| pytorch/pytorch | [native_functions.yaml · L14760-L14773](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L14760-L14773) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cu · L461-L502](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L461-L502) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cu · L544-L558](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L544-L558) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cu · L109-L146](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L109-L146) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L2998-L3001](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2998-L3001) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cu · L230-L243](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L230-L243) | 449b17684101 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| cann/asc-devkit | [reduce_tiling.h · L24-L42](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/adv_api/reduce/reduce_tiling.h#L24-L42) | 89708cdf4b65 |
| cann/asc-devkit | [reduce.h · L223-L248](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/adv_api/reduce/reduce.h#L223-L248) | 89708cdf4b65 |
| cann/asc-devkit | [reduce_sum_3510_impl.h · L86-L132](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/adv_api/detail/reduce/reduce_sum/reduce_sum_3510_impl.h#L86-L132) | 89708cdf4b65 |
| cann/asc-devkit | [reduce_common_ra_reuse_align_3510_impl.h · L596-L609](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/adv_api/detail/reduce/reduce_common_ra_reuse_align_3510_impl.h#L596-L609) | 89708cdf4b65 |
| cann/asc-devkit | [reduce_common_util_3510_impl.h · L44-L52](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/adv_api/detail/reduce/reduce_common_util_3510_impl.h#L44-L52) | 89708cdf4b65 |
| cann/asc-devkit | [reduce_common_ra_reuse_align_3510_impl.h · L439-L468](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/adv_api/detail/reduce/reduce_common_ra_reuse_align_3510_impl.h#L439-L468) | 89708cdf4b65 |
| cann/asc-devkit | [reduce_tiling.h · L72-L87](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/adv_api/reduce/reduce_tiling.h#L72-L87) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_set_atomic_intf.h · L33-L45](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_operator_set_atomic_intf.h#L33-L45) | 89708cdf4b65 |
| Ascend/pytorch | [Stream.cpp · L103-L112](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Stream.cpp#L103-L112) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.cpp · L417-L446](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.cpp#L417-L446) | 3363ea59d49f |
| Ascend/pytorch | [OptionsManager.cpp · L630-L654](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/register/OptionsManager.cpp#L630-L654) | 3363ea59d49f |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L1876-L1889](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1876-L1889) | 449b17684101 |
| Ascend/op-plugin | [IndexAddKernelNpuOpApi.cpp · L22-L52](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52) | 79a42714ebf7 |
| cann/ops-nn | [aclnn_index_add.cpp · L394-L405](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/inplace_scatter_add/op_host/op_api/aclnn_index_add.cpp#L394-L405) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_index_add.cpp · L470-L487](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/inplace_scatter_add/op_host/op_api/aclnn_index_add.cpp#L470-L487) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_index_add.cpp · L269-L315](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/inplace_scatter_add/op_host/op_api/aclnn_index_add.cpp#L269-L315) | 28d19e078fd2 |
| cann/ops-nn | [aclnn_scatter.cpp · L659-L694](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L659-L694) | 28d19e078fd2 |
