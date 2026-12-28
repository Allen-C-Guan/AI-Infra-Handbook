# 第 5 章参考资料与适用条件

[返回正文](README.md)

本章将第一篇的同形错误集中在一份站点到网格的请求上。第 185 行在 t=1 由 186 到 193 的输入平均得到 2，沿用错位的取数清单得到 1.546875。维度不能代替对象与时间约定。第一篇的三个容量数字为 917504、1148928、886784 B，包含的持有者不同。

- [CF 元数据约定](https://cfconventions.org/cf-conventions/cf-conventions.html)核对时间点、区间界限与 cell_methods，[UGRID](https://ugrid-conventions.github.io/ugrid-conventions/)核对拓扑位置、编号起点与填充。[xarray.align](https://docs.xarray.dev/en/stable/generated/xarray.align.html)说明 exact 的索引约束。不要把索引一致当成单位与观测方法相同。
- [Aurora 论文](https://arxiv.org/abs/2405.13063)、[研究团队的说明](https://www.microsoft.com/en-us/research/blog/introducing-aurora-the-first-large-scale-foundation-model-of-the-atmosphere/)、[批接口](https://microsoft.github.io/aurora/batch.html)与固定仓库 67759102 的 Batch 和 Metadata 对照。只核数据对象与变换，不执行气象模型。[PhysicsNeMo 的网格说明](https://docs.nvidia.com/physicsnemo/26.05/user-guide/mesh/using_mesh.html)对照点、单元与图表示。
- [PyG 原始论文](https://arxiv.org/abs/1903.02428)、[2.7.0 合批指南](https://pytorch-geometric.readthedocs.io/en/2.7.0/advanced/batching.html)和[不同编号空间的社区讨论](https://github.com/pyg-team/pytorch_geometric/discussions/5911)用于设计批内错位测试。具体行为按本机 PyG 2.7.0 锁定源文件和实际输出分别核验。
- [Tensor 视图](https://docs.pytorch.org/docs/2.10/tensor_view.html)、[稀疏坐标](https://docs.pytorch.org/docs/2.10/sparse.html)、[广播](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html)、[重叠地址](https://docs.pytorch.org/docs/2.10/generated/torch.as_strided.html)、[复数视图](https://docs.pytorch.org/docs/2.10/generated/torch.view_as_complex.html)、[流上存储寿命](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.record_stream.html)按 PyTorch 2.10.0+cpu 核实。对照 [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) 的输入条件与导出边界，真实编译图记录以当前构建为准。
- 对照 [昇腾格式转换入口](https://www.hiascend.com/document/detail/en/Pytorch/2600/apiref/torchnpuCustomapi/docs/en/custom_APIs/torch_npu/%28beta%29torch_npu-npu_format_cast.md)、[aclCreateTensor 接口说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/apiref/aolapi/operatorlist_00019.html)、3363ea59 扩展源码与本地 CANN 9.2.1 头文件。文档用于定位接口，未将不同版本之间的硬件限制等同。npu-smi 查询仍报 -8020，没有 NPU 计算记录。

## 再现范围

- 复核 [irfft 的原长要求](https://docs.pytorch.org/docs/2.10/generated/torch.fft.irfft.html)、[非严格导出](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/programming_model.html)、[自定义后端](https://docs.pytorch.org/docs/stable/torch.compiler_custom_backends.html)。stable 文档只用于 API 概念，回调次数、守卫失败消息和图签名取自 CPU 2.10.0 实验。导出在同一进程重放，不主张已验证跨进程序列化。
- Aurora [归一化依赖](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/normalisation.py#L1-L18)与批模块在隔离进程内按摘要加载。仅测试一维纬度规则，未把该规则推广到二维经纬度。
- SDK 按主机 9.2.1 头文件与 libnnopbase.so 做描述符测试。日志有设备查询告警。只记录成功返回的三个字段，空数据描述符未提交计算。torch_npu 对应的已安装扩展登记与仓库分支是两条独立证据。没有为设备执行生成任何替代计时。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| microsoft/aurora | [batch.py · L72-L92](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py#L72-L92) | 67759102488d |
| microsoft/aurora | [batch.py · L24-L68](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py#L24-L68) | 67759102488d |
| microsoft/aurora | [batch.py · L313-L326](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py#L313-L326) | 67759102488d |
| microsoft/aurora | [batch.py · L148-L174](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py#L148-L174) | 67759102488d |
| microsoft/aurora | [batch.py · L329-L346](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py#L329-L346) | 67759102488d |
| microsoft/aurora | [aurora.py · L385-L388](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/model/aurora.py#L385-L388) | 67759102488d |
| pyg-team/pytorch_geometric | [data.py · L649-L670](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/data.py#L649-L670) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [batch.py · L83-L110](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/batch.py#L83-L110) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L157-L176](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L157-L176) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L323-L333](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L323-L333) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L133-L145](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L133-L145) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [separate.py · L70-L94](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/separate.py#L70-L94) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [hetero_data.py · L352-L371](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/hetero_data.py#L352-L371) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [storage.py · L452-L461](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/storage.py#L452-L461) | 76ff9c2ce18c |
| pytorch/pytorch | [TensorShape.cpp · L3836-L3847](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorShape.cpp#L3836-L3847) | 449b17684101 |
| pytorch/pytorch | [TensorShape.cpp · L1344-L1370](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorShape.cpp#L1344-L1370) | 449b17684101 |
| pytorch/pytorch | [ExpandUtils.cpp · L94-L113](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/ExpandUtils.cpp#L94-L113) | 449b17684101 |
| pytorch/pytorch | [TensorShape.cpp · L4092-L4102](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorShape.cpp#L4092-L4102) | 449b17684101 |
| pytorch/pytorch | [TensorUtils.cpp · L361-L406](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/TensorUtils.cpp#L361-L406) | 449b17684101 |
| pytorch/pytorch | [TensorShape.cpp · L2128-L2165](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorShape.cpp#L2128-L2165) | 449b17684101 |
| pytorch/pytorch | [MemoryOverlap.cpp · L11-L54](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/MemoryOverlap.cpp#L11-L54) | 449b17684101 |
| pytorch/pytorch | [ComplexHelper.h · L64-L94](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/ComplexHelper.h#L64-L94) | 449b17684101 |
| Ascend/pytorch | [npu_native_functions.yaml · L65-L90](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/npu_native_functions.yaml#L65-L90) | 3363ea59d49f |
| Ascend/pytorch | [FormatCastKernelNpu.cpp · L383-L398](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/FormatCastKernelNpu.cpp#L383-L398) | 3363ea59d49f |
| Ascend/pytorch | [StorageDescHelper.cpp · L249-L266](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/StorageDescHelper.cpp#L249-L266) | 3363ea59d49f |
| Ascend/pytorch | [StorageDescHelper.cpp · L285-L300](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/StorageDescHelper.cpp#L285-L300) | 3363ea59d49f |
| Ascend/pytorch | [FormatHelper.cpp · L126-L151](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/FormatHelper.cpp#L126-L151) | 3363ea59d49f |
| Ascend/pytorch | [FormatHelper.cpp · L55-L70](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/FormatHelper.cpp#L55-L70) | 3363ea59d49f |
| Ascend/pytorch | [FormatHelper.cpp · L13-L14](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/FormatHelper.cpp#L13-L14) | 3363ea59d49f |
| Ascend/pytorch | [FormatHelper.cpp · L282-L314](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/FormatHelper.cpp#L282-L314) | 3363ea59d49f |
| Ascend/pytorch | [FormatCastKernelNpu.cpp · L459-L485](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/FormatCastKernelNpu.cpp#L459-L485) | 3363ea59d49f |
| Ascend/pytorch | [FormatCastKernelNpu.cpp · L154-L182](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/FormatCastKernelNpu.cpp#L154-L182) | 3363ea59d49f |
| Ascend/pytorch | [FormatCastKernelNpu.cpp · L398-L414](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/FormatCastKernelNpu.cpp#L398-L414) | 3363ea59d49f |
| pytorch/pytorch | [__init__.py · L566-L603](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/export/__init__.py#L566-L603) | 449b17684101 |
| microsoft/aurora | [normalisation.py · L1-L18](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/normalisation.py#L1-L18) | 67759102488d |
