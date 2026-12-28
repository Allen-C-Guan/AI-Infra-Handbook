# 第 21 章参考资料与适用条件

[返回正文](README.md)

从一个不轻易变化的事实开始。压缩后还有几份答案要交？版本、数据类型、内核入口和计时范围会变，原始任务的交付可先独立写下。查外部资料时，先核它回答了其中哪一部分。

## 真实模型允许改到哪里

- [MeshGraphNets 原论文](https://arxiv.org/abs/2010.03409) 给出了网格消息传递和自适应离散的场景。原实现 [边与节点的两次更新](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L32-L54) 和 [残差连接](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L55-L72) 解释了逐边状态为何还要保留。本章合成网格只代替其中一种可分离的局部请求，模型训练速度与滚动误差均未测量。
- [PyG 关于省下中间张量的教程](https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html) 给出了逐边取数和稀疏聚合接口。第 21.1 节补充一个接收点参与、仍能拆成稀疏乘和逐点修正的特例。与框架对接时先检查发送和接收方向。PyG 的 SparseTensor、原生 CSR 张量和普通数组不是一套调用约定。
- [PyTorch 与 Intel 的 PyG CPU 优化记录](https://pytorch.org/blog/how-to-accelerate/) 把散写归并和稀疏乘并列讨论，因此本章保留多种普通张量路径以及压缩后仍逐位置算的 pack。那里的 CPU 硬件和工作集与本机不同，不能用于替换本章时钟。

## 版本冲突怎样处置

[PyTorch 2.10 稀疏布局](https://docs.pytorch.org/docs/2.10/sparse.html)、[CSR 构造器](https://docs.pytorch.org/docs/2.10/generated/torch.sparse_csr_tensor.html) 和 [结构校验](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.check_sparse_tensor_invariants.html) 用来区分可有重复的输入表与提交给库的压缩表示。未开启校验的一次成功前向无法扩大合法输入集合。[浮点数值说明](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html) 与实验中的共同偏置案例配合阅读。

[2.10 sparse.mm 页](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.mm.html) 对 CSR 求导的文字与本机结果冲突。社区中的[旧需求](https://github.com/pytorch/pytorch/issues/86963)和[文档问题记录](https://github.com/pytorch/pytorch/issues/172550)有助于识别易混淆的时期。决定本章结论的是固定在 449b1768 的源码、显式要求的导数、返回布局和原件中的数值。[采样乘加](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.sampled_addmm.html) 只解释了已给位置的乘法一侧。沿正文第 21.5 节的求导规则追到构造器，再查 host.json 的 parents。若更换版本从而消除该分配，需要重新确定投入方向。

## 读算法名之前先核表示

[GE-SpMM 原文](https://arxiv.org/abs/2007.03179) 在 CSR 已有的条件下讨论稀疏行复用与列并行。把原始重边送到那个起点所需的排序、分组、构造与验证在本章单独量。[NVIDIA 的块稀疏工程文章](https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores/) 讨论的是有密集子块可利用的另一种表示。将这些性能结论用于任意点连接，至少还缺块占用、填充量与转换开销三项证据。

查 [cuSPARSE 的 SpMM 章节](https://docs.nvidia.com/cuda/cusparse/#cusparsespmm) 和[稠密矩阵布局](https://docs.nvidia.com/cuda/cusparse/#dense-matrix)。网页是可更新的工具包手册，本次读取页面标为 13.5，实验以实际 cuSPARSE 头文件 12.9.8.2 为准。算法适用条件、活动工作区与允许更改的参数取自手册。程序引用的符号、动态依赖及两套宿主参照来自随书编译。源码里可以调用、可被加载和在硬件上获益，分属三种证据。最后一种在 CUDA 部分仍缺。

## 同一仓库的两次检出

提纲引用了 ops-gnn 的 ade8dacb。先读[该版接口与归约约定](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/docs/zh/api_reference.md#L2316-L2354)、[图接口选择](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/python/ops_gnn/spmm.py#L350-L427) 和[验证缓存](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/python/ops_gnn/torch_sparse_spmm.py#L57-L119)。实际编译在 38967cbf。逐文件核对了[本次图接口](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L350-L427) 和[本次适配器](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L57-L119)。两次提交中，这两个 Python 文件各自的全部字节相同。对应的 SHA-256 分别以 26763aab、09304c02 开头。没有由此推断两个仓库的其余部分或二进制相同。

实测对象为 CANN 9.2.1、Ascend950DT_9582、torch_npu 2.10.0.post7（3363ea59）。[当前启动选择](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L286-L310) 的宽度判断还受索引、批量与值表示约束。Python 检查、分派登记、设备任务以及完成时钟各有独立原件。在本章的 950DT 上观察到的选择不能直接外推到其他芯片、其他扩展或全图编译。

最后回到最初的问题。如果一个结论只能靠某项库宣传页成立，把决定它的那个调用窗口补出来，才有理由交付。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [core_model.py · L32-L54](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L32-L54) | f5de0ede8430 |
| google-deepmind/deepmind-research | [core_model.py · L43-L54](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L43-L54) | f5de0ede8430 |
| google-deepmind/deepmind-research | [core_model.py · L55-L72](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L55-L72) | f5de0ede8430 |
| pytorch/pytorch | [SparseTensorMath.cpp · L1358-L1384](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/SparseTensorMath.cpp#L1358-L1384) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L262-L266](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L262-L266) | 449b17684101 |
| pytorch/pytorch | [FunctionsManual.cpp · L1517-L1543](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/FunctionsManual.cpp#L1517-L1543) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1955-L1964](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1955-L1964) | 449b17684101 |
| pytorch/pytorch | [SparseCsrTensorMath.cpp · L334-L368](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/SparseCsrTensorMath.cpp#L334-L368) | 449b17684101 |
| pytorch/pytorch | [SparseBlas.cpp · L147-L161](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/cuda/SparseBlas.cpp#L147-L161) | 449b17684101 |
| pytorch/pytorch | [SparseBlasImpl.cpp · L844-L856](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp#L844-L856) | 449b17684101 |
| pytorch/pytorch | [SparseBlasImpl.cpp · L544-L587](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp#L544-L587) | 449b17684101 |
| pytorch/pytorch | [SparseBlasImpl.cpp · L588-L634](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp#L588-L634) | 449b17684101 |
| cann/ops-gnn | [torch_sparse_spmm.py · L482-L501](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L482-L501) | 38967cbf85a8 |
| Ascend/pytorch | [VariableFallbackKernel.cpp · L270-L279](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L270-L279) | 3363ea59d49f |
| cann/ops-gnn | [api_reference.md · L2321-L2363](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/docs/zh/api_reference.md#L2321-L2363) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.py · L400-L427](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L400-L427) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.py · L374-L398](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L374-L398) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.cpp · L172-L209](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/spmm/op_host/spmm.cpp#L172-L209) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.cpp · L227-L255](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/spmm/op_host/spmm.cpp#L227-L255) | 38967cbf85a8 |
| cann/ops-gnn | [spmm_kernel.h · L95-L124](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/spmm/op_kernel/arch35/spmm_kernel.h#L95-L124) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.py · L124-L136](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L124-L136) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.py · L154-L168](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L154-L168) | 38967cbf85a8 |
| cann/ops-gnn | [spmm.py · L171-L192](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L171-L192) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm.py · L278-L308](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L278-L308) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm.py · L167-L224](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L167-L224) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm_kernel.h · L328-L357](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L328-L357) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm.py · L57-L86](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L57-L86) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm.py · L227-L275](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L227-L275) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm_kernel.h · L286-L310](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L286-L310) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm_kernel.h · L37-L84](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L37-L84) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm_kernel.h · L91-L139](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L91-L139) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm_kernel.h · L154-L193](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/csrc/npu/torch_sparse_spmm/op_kernel/arch35/torch_sparse_spmm_kernel.h#L154-L193) | 38967cbf85a8 |
| cann/ops-gnn | [api_reference.md · L2316-L2354](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/docs/zh/api_reference.md#L2316-L2354) | ade8dacb5783 |
| cann/ops-gnn | [spmm.py · L350-L427](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/python/ops_gnn/spmm.py#L350-L427) | ade8dacb5783 |
| cann/ops-gnn | [torch_sparse_spmm.py · L57-L119](https://gitcode.com/cann/ops-gnn/blob/ade8dacb5783863af117d04ec0428eca37164473/python/ops_gnn/torch_sparse_spmm.py#L57-L119) | ade8dacb5783 |
| cann/ops-gnn | [spmm.py · L350-L427](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/spmm.py#L350-L427) | 38967cbf85a8 |
| cann/ops-gnn | [torch_sparse_spmm.py · L57-L119](https://gitcode.com/cann/ops-gnn/blob/38967cbf85a8699e35ad98d11ab9613bd95297f7/python/ops_gnn/torch_sparse_spmm.py#L57-L119) | 38967cbf85a8 |
