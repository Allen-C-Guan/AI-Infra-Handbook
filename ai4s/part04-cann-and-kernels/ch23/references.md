# 第 23 章参考资料与适用条件

[返回正文](README.md)

先手算一项，再追它的最后一个使用者。下面分别列出哪些问题可以靠资料核对，哪些还要看运行时发生的工作。可更新手册的描述须在目标安装件上复查。

## 为什么从频率通道开始

[张量化的多网格傅里叶算子研究](https://arxiv.org/abs/2310.00120) 提供频域权重因子化的负载背景。[TensorLy 对 CP 恢复的定义](https://tensorly.org/dev/modules/generated/tensorly.cp_tensor.cp_to_tensor.html) 与 [NeuralOperator 的 CP 收缩程序](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L56-L74) 给出了因子按共同秩连接的依据。相邻的[稠密收缩](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L24-L47) 也解释了何时可以先恢复权重。正文三输入式把 G 固定为一，最后恢复 G 的实验只适用于同一组实因子作用在两个分量上的一维层。全模型、一般复因子和多维几何特征须重新判断。

## 同一个表达式能给出不同布局吗

- [PyTorch 2.10 einsum](https://docs.pytorch.org/docs/2.10/generated/torch.einsum.html)、[视图规则](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.view.html)、[广播矩阵乘](https://docs.pytorch.org/docs/2.10/generated/torch.matmul.html)和[显式批乘](https://docs.pytorch.org/docs/2.10/generated/torch.bmm.html)区分语义与布局条件。实现固定 PyTorch 449b1768。先看 Python 的路径分流，再读 Linear.cpp 中的轴计数、提前求和与配对，最后用 small 的开关对照验证中间结果回到列表的不同位置。
- [opt_einsum 的研究说明](https://joss.theoj.org/papers/10.21105/joss.00753)、[路径搜索](https://optimized-einsum.readthedocs.io/en/stable/path_finding.html)、[表达式再次使用](https://optimized-einsum.readthedocs.io/en/stable/reusing_paths.html)解释了规划阶段的职责。手册与安装版可能有差异，实测以 3.4.0 为准。核对标签提交 c15aec2c 的 contract.py、paths.py、helpers.py、blas.py、parser.py 与读者环境的源码完全一致。请对照[规划结果的成本与尺寸记录](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/contract.py#L353-L383)复算额外工作空间的反例。
- [PyTorch 社区的速度与内存讨论](https://discuss.pytorch.org/t/gpu-speed-and-memory-difference-between-einsum-and-matmul/164493)和[广播矩阵乘出现额外复制的报告](https://github.com/pytorch/pytorch/issues/76702)提示了一个需要验证的现象。它们没有用于替代本书的 CPU 或设备测试。复制在当前输入上是否存在，以原始步幅、父事件与设备窗口为据。
- [PyTorch 的复数计算约定](https://docs.pytorch.org/docs/2.10/complex_numbers.html)与 [gradcheck](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.gradcheck.gradcheck.html) 配合阅读。正文明确选用实值目标，分别对实部和虚部做扰动。分析的转置差异不需要推断复数设备核的可用性。

## 哪一步还欠一个批量归约

本机为 Ascend950DT_9582、CANN 9.2.1、torch_npu 2.10.0.post7，使用安装件内的 TorchAir。在 05552ce1 提交中核对了 [matmul](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/matmul.py#L10-L19)、[matmul_backward](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/matmul_backward.py#L10-L26)、[mm](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mm.py#L5-L14) 与 [bmm](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bmm.py#L5-L16)。这四个转换文件均与本机的对应文件逐字节相同。每次运行另外记录本地摘要。

先从 left 的 FX 返回形状定位预期，再对照实际转换新增的节点和 NetOutput 输入边。只在本次请求上用局部分解改写，保留原来的前向，再查新图、梯度和任务。不同算子会经过不同的转换路径。不能把两个 NetOutput 拒绝记录解释为其他提交或所有共享权重均不能训练。即时执行和成功的图程序作为独立反证。

## 保留下标到底给库什么选择

[GETT 原论文](https://arxiv.org/abs/1607.00145) 与 [NVIDIA 分步幅批量矩阵乘的工程示例](https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply/) 对照了按块准备数据与给出规则批量地址的思路。若要从 GEMM 继续向下追，可以复查 [CUTLASS 的计算层次](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。这些材料提供实现选择的背景，不能由此宣称本次厂商内核采用了特定分块。

[cuTENSOR 用户指南](https://docs.nvidia.com/cuda/cutensor/latest/user_guide.html)、[函数接口](https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html)和 [2.0 工程介绍](https://developer.nvidia.com/blog/cutensor-2-0-a-comprehensive-guide-for-accelerating-tensor-computations/)对应模式、步幅、计划、工作区和缓存的边界。以本机 2.9.0 的 cutensor.h 复查，二元入口在 678 行附近，计划创建和最终要求的查询在 819 至 878 行附近，三输入描述与执行接口在 1012 至 1144 行附近。实际链接并查询版本，明确保留设备核验入口。作者环境没有 NVIDIA GPU，不能把六组地址与宿主数值测试引用为 cuTENSOR 设备执行结果。

把这些材料带回申请时，要区分表达式允许做什么、该安装件执行了什么，以及给定形状和容量下用户究竟省了什么。任何一项发生变化，都有重新验证的理由。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| neuraloperator/neuraloperator | [spectral_convolution.py · L56-L74](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L56-L74) | a6648eeeb60f |
| pytorch/pytorch | [functional.py · L365-L383](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/functional.py#L365-L383) | 449b17684101 |
| dgasmith/opt_einsum | [helpers.py · L106-L133](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/helpers.py#L106-L133) | c15aec2c7dbb |
| dgasmith/opt_einsum | [contract.py · L353-L383](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/contract.py#L353-L383) | c15aec2c7dbb |
| dgasmith/opt_einsum | [contract.py · L48-L74](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/contract.py#L48-L74) | c15aec2c7dbb |
| pytorch/pytorch | [Linear.cpp · L287-L313](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L287-L313) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L416-L495](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L416-L495) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L498-L576](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L498-L576) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L578-L648](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L578-L648) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L163-L205](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L163-L205) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L206-L265](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L206-L265) | 449b17684101 |
| pytorch/pytorch | [Linear.cpp · L193-L223](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Linear.cpp#L193-L223) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1069](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1069) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L640-L674](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L640-L674) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1761-L1782](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1761-L1782) | 05552ce174dd |
| pytorch/pytorch | [derivatives.yaml · L383-L385](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L383-L385) | 449b17684101 |
| Ascend/torchair | [matmul.py · L10-L19](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/matmul.py#L10-L19) | 05552ce174dd |
| Ascend/torchair | [matmul_backward.py · L10-L26](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/matmul_backward.py#L10-L26) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1070](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1070) | 05552ce174dd |
| dgasmith/opt_einsum | [paths.py · L201-L236](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/paths.py#L201-L236) | c15aec2c7dbb |
| dgasmith/opt_einsum | [paths.py · L1331-L1350](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/paths.py#L1331-L1350) | c15aec2c7dbb |
| dgasmith/opt_einsum | [contract.py · L956-L1006](https://github.com/dgasmith/opt_einsum/blob/c15aec2c7dbbcaf5b9790b980f699bf295baa7d9/opt_einsum/contract.py#L956-L1006) | c15aec2c7dbb |
| neuraloperator/neuraloperator | [spectral_convolution.py · L24-L47](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L24-L47) | a6648eeeb60f |
| Ascend/torchair | [mm.py · L5-L14](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mm.py#L5-L14) | 05552ce174dd |
| Ascend/torchair | [bmm.py · L5-L16](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/bmm.py#L5-L16) | 05552ce174dd |
