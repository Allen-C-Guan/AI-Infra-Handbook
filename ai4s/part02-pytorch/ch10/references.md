# 第 10 章参考资料与适用条件

[返回正文](README.md)

- [PyTorch 实现论文](https://arxiv.org/abs/1912.01703)、[自定义 Python 算子教程](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)、[C++ 与 CUDA 扩展](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)、[设备扩展](https://docs.pytorch.org/tutorials/advanced/extend_dispatcher.html)和[开发者讨论](https://dev-discuss.pytorch.org/t/custom-ops-under-torch-compile-autograd-function-vs-torch-library-custom-op/3338)用于定位应该在哪一层封装。教程说明思路，行为以固定的 PyTorch 2.10.0+cpu 代码和本机实验为准。
- [torch.library](https://docs.pytorch.org/docs/2.10/library.html)、[梯度检查机制](https://docs.pytorch.org/docs/2.10/notes/gradcheck.html)、[双重反向教学](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)和[扩展说明](https://docs.pytorch.org/docs/2.10/notes/extending.html)用于区分注册、数值校验、反向可追踪性和二阶路径。
- [段归约](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html)、[重复读取](https://docs.pytorch.org/docs/2.10/generated/torch.repeat_interleave.html)与源码的类型、偏移和输出规模逻辑逐项核对。所有数据均为合成输入。以 [MACE](https://arxiv.org/abs/2206.07697) 与 [NequIP](https://arxiv.org/abs/2101.03164) 的能量与力需求提出混合导数迁移题。
- [昇腾自定义接口适配](https://www.hiascend.com/document/detail/zh/canncommercial/80RC22/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0071.html)是历史版本导航。工作区 CANN 9.2.1，设备当前不可用。主机查表、图构造和真实执行证据各自记录，不沿用文档版本的性能结论。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [SegmentReduce.cpp · L394-L431](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L394-L431) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L432-L458](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L432-L458) | 449b17684101 |
| pytorch/pytorch | [custom_ops.py · L148-L174](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L148-L174) | 449b17684101 |
| pytorch/pytorch | [custom_ops.py · L607-L641](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L607-L641) | 449b17684101 |
| pytorch/pytorch | [custom_ops.py · L697-L698](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L697-L698) | 449b17684101 |
| pytorch/pytorch | [custom_ops.py · L342-L373](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L342-L373) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L408-L425](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L408-L425) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cpp · L497-L516](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L497-L516) | 449b17684101 |
| pytorch/pytorch | [fake_tensor.py · L5-L12](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/fake_tensor.py#L5-L12) | 449b17684101 |
| pytorch/pytorch | [fake_utils.py · L206-L223](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_utils.py#L206-L223) | 449b17684101 |
| pytorch/pytorch | [fake_utils.py · L281-L299](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_utils.py#L281-L299) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L183-L194](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_prims_common/__init__.py#L183-L194) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L208-L242](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_prims_common/__init__.py#L208-L242) | 449b17684101 |
| pytorch/pytorch | [fake_impl.py · L149-L170](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/fake_impl.py#L149-L170) | 449b17684101 |
| pytorch/pytorch | [fake_impl.py · L198-L219](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/fake_impl.py#L198-L219) | 449b17684101 |
| pytorch/pytorch | [custom_ops.py · L596-L605](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L596-L605) | 449b17684101 |
| pytorch/pytorch | [autograd.py · L24-L52](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L24-L52) | 449b17684101 |
| pytorch/pytorch | [autograd.py · L90-L115](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L90-L115) | 449b17684101 |
| pytorch/pytorch | [autograd.py · L52-L71](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L52-L71) | 449b17684101 |
| pytorch/pytorch | [autograd.py · L73-L88](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L73-L88) | 449b17684101 |
| pytorch/pytorch | [library.py · L1234-L1251](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1234-L1251) | 449b17684101 |
| pytorch/pytorch | [Repeat.h · L18-L45](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.h#L18-L45) | 449b17684101 |
| pytorch/pytorch | [Repeat.cpp · L18-L38](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.cpp#L18-L38) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L160-L194](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L160-L194) | 449b17684101 |
| pytorch/pytorch | [library.py · L1625-L1657](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1625-L1657) | 449b17684101 |
| pytorch/pytorch | [generate_tests.py · L149-L171](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/generate_tests.py#L149-L171) | 449b17684101 |
| pytorch/pytorch | [aot_autograd.py · L116-L160](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/aot_autograd.py#L116-L160) | 449b17684101 |
| pytorch/pytorch | [library.py · L1685-L1693](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1685-L1693) | 449b17684101 |
| pytorch/pytorch | [gradcheck.py · L2271-L2297](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/gradcheck.py#L2271-L2297) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L1013-L1047](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1013-L1047) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2930-L2951](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2951) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L3011-L3026](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3011-L3026) | 449b17684101 |
| pytorch/pytorch | [decomposition.py · L1194-L1214](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L1194-L1214) | 449b17684101 |
| ACEsuit/mace | [utils.py · L33-L49](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L49) | dfa569adf258 |
| mir-group/nequip | [grad_output.py · L214-L229](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L229) | 627ea6cea848 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L248-L268](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268) | 3363ea59d49f |
| Ascend/pytorch | [CpuFallbackUtils.h · L16-L35](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35) | 3363ea59d49f |
| Ascend/op-plugin | [op_plugin_functions.yaml · L4286-L4306](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L4286-L4306) | 79a42714ebf7 |
| Ascend/torchair | [repeat_interleave.py · L4-L9](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/repeat_interleave.py#L4-L9) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L30-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L30-L62) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [expand.py · L12-L23](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L12-L23) | 05552ce174dd |
| pytorch/pytorch | [SegmentReduce.cu · L588-L605](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L588-L605) | 449b17684101 |
| pytorch/pytorch | [SegmentReduce.cu · L473-L516](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L473-L516) | 449b17684101 |
| pytorch/pytorch | [Repeat.cu · L42-L68](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Repeat.cu#L42-L68) | 449b17684101 |
