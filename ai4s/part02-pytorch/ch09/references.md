# 第 9 章参考资料与适用条件

[返回正文](README.md)

- [图神经网络导读](https://distill.pub/2021/gnn-intro/)、[MeshGraphNets 原文](https://arxiv.org/abs/2010.03409)与[GraphCast 论文](https://arxiv.org/abs/2212.12794)用于辨认更新与方向。核对 [NVIDIA PhysicsNeMo 的实现说明](https://docs.nvidia.com/physicsnemo/26.05/user-guide/model_architecture/meshgraphnet.html)，不声称本网格就是训练中的完整模型。
- [PyG 论文](https://arxiv.org/abs/1903.02428)、[2.7.0 的内存高效聚合](https://pytorch-geometric.readthedocs.io/en/2.7.0/advanced/sparse_tensor.html)、[社区关于边属性的讨论](https://github.com/pyg-team/pytorch_geometric/discussions/4737)。实验使用 PyTorch 原生稀疏表示，单独核对 [torch.sparse.mm](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.mm.html)和固定实现，不能直接套用外部 torch_sparse 的覆盖范围。
- [DGL 论文](https://arxiv.org/abs/1909.01315)、[DGL 团队的设计说明](https://www.dgl.ai/release/2020/08/26/release.html)、[1.1.3 的异构图源码文档](https://www.dgl.ai/dgl_docs/en/1.1.x/_modules/dgl/heterograph.html)、[内置函数说明](https://www.dgl.ai/dgl_docs/api/python/dgl.function.html)。当前文档是导航，具体分支按 v1.1.3 提交和本地实验核对。对照 [NVIDIA cuSPARSE](https://developer.nvidia.com/cusparse) 的职责范围，不把旧版 CPU、当前 CUDA 或昇腾扩展混用。
- [TorchAir 的图模式入口](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/TorchAir/docs/en/overview.md)定位交接层次。兼容性结论只对实测版本与请求有效。主机环境当前未取得 NPU 或 CUDA 任务。

## 固定版本和证据层次

PyG 2.7.0 在主环境中配套 PyTorch 2.10.0+cpu，DGL 1.1.3 在另一环境配套 PyTorch 2.5.1。对照 [DGL 1.1.3 的 spmm 文档源码](https://www.dgl.ai/dgl_docs/en/1.1.x/_modules/dgl/ops/spmm.html)时还跟到相应的 PyTorch 自动微分包装。实际 PyG 用的是随其生成的传播方法，读者的模块名前缀可能因启动方式不同。文中模板展示方法生成逻辑。

相同 CSR 参与乘法，在何处将梯度变成稠密，按 [PyTorch 2.10 稀疏采样乘法接口](https://docs.pytorch.org/docs/2.10/generated/torch.sparse.sampled_addmm.html)与[上游问题讨论](https://github.com/pytorch/pytorch/issues/107381)追查。以当前版本实际观察为准。CPU 计量不代表外部图库的全进程峰值。单次内存试验结构预先构造，四帧计时在各自范围重建或复用。现场 NPU 查询 −8020，离线图不代表设备性能。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [common.py · L33-L50](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/common.py#L33-L50) | f5de0ede8430 |
| google-deepmind/deepmind-research | [core_model.py · L35-L52](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L35-L52) | f5de0ede8430 |
| google-deepmind/deepmind-research | [core_model.py · L54-L72](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L54-L72) | f5de0ede8430 |
| google-deepmind/graphcast | [graphcast.py · L408-L427](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L408-L427) | f2f2c5117d2f |
| google-deepmind/graphcast | [graphcast.py · L499-L516](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L499-L516) | f2f2c5117d2f |
| pyg-team/pytorch_geometric | [message_passing.py · L133-L156](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L133-L156) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [message_passing.py · L343-L368](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L343-L368) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [message_passing.py · L926-L965](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L926-L965) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collect.jinja · L30-L68](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/collect.jinja#L30-L68) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collect.jinja · L113-L137](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/collect.jinja#L113-L137) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [message_passing.py · L263-L275](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L263-L275) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [message_passing.py · L577-L595](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L577-L595) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [base.py · L173-L185](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/aggr/base.py#L173-L185) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [_scatter.py · L60-L71](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/utils/_scatter.py#L60-L71) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [message_passing.py · L204-L225](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/message_passing.py#L204-L225) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [propagate.jinja · L44-L78](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/nn/conv/propagate.jinja#L44-L78) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [_spmm.py · L51-L83](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/utils/_spmm.py#L51-L83) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [_spmm.py · L37-L49](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/utils/_spmm.py#L37-L49) | 76ff9c2ce18c |
| dmlc/dgl | [message.py · L25-L61](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/function/message.py#L25-L61) | 6e2c0f489ba4 |
| dmlc/dgl | [heterograph.py · L5104-L5121](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/heterograph.py#L5104-L5121) | 6e2c0f489ba4 |
| dmlc/dgl | [core.py · L391-L415](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/core.py#L391-L415) | 6e2c0f489ba4 |
| dmlc/dgl | [core.py · L343-L359](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/core.py#L343-L359) | 6e2c0f489ba4 |
| dmlc/dgl | [spmm.py · L75-L85](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/ops/spmm.py#L75-L85) | 6e2c0f489ba4 |
| dmlc/dgl | [sparse.py · L1023-L1033](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/backend/pytorch/sparse.py#L1023-L1033) | 6e2c0f489ba4 |
| dmlc/dgl | [_sparse_ops.py · L226-L248](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/_sparse_ops.py#L226-L248) | 6e2c0f489ba4 |
| dmlc/dgl | [kernel.cc · L20-L41](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/src/array/kernel.cc#L20-L41) | 6e2c0f489ba4 |
| dmlc/dgl | [spmm.h · L47-L74](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/src/array/cpu/spmm.h#L47-L74) | 6e2c0f489ba4 |
| dmlc/dgl | [spmm.h · L122-L155](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/src/array/cpu/spmm.h#L122-L155) | 6e2c0f489ba4 |
| dmlc/dgl | [spmm.cu · L25-L58](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/src/array/cuda/spmm.cu#L25-L58) | 6e2c0f489ba4 |
| dmlc/dgl | [core.py · L121-L157](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/core.py#L121-L157) | 6e2c0f489ba4 |
| dmlc/dgl | [sparse.py · L162-L193](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/backend/pytorch/sparse.py#L162-L193) | 6e2c0f489ba4 |
| dmlc/dgl | [sparse.py · L77-L113](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/backend/pytorch/sparse.py#L77-L113) | 6e2c0f489ba4 |
| dmlc/dgl | [sparse.py · L195-L242](https://github.com/dmlc/dgl/blob/6e2c0f489ba4cfae4614d6f07da41e0ecd36b226/python/dgl/backend/pytorch/sparse.py#L195-L242) | 6e2c0f489ba4 |
| pytorch/pytorch | [derivatives.yaml · L262-L265](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L262-L265) | 449b17684101 |
| pytorch/pytorch | [FunctionsManual.cpp · L1516-L1526](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/FunctionsManual.cpp#L1516-L1526) | 449b17684101 |
| pytorch/pytorch | [FunctionsManual.cpp · L1526-L1533](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/FunctionsManual.cpp#L1526-L1533) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1959-L1963](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1959-L1963) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1823-L1826](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1823-L1826) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1955-L1958](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1955-L1958) | 449b17684101 |
| NVIDIA/physicsnemo | [mesh_edge_block.py · L73-L97](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L73-L97) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L419-L438](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L419-L438) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [mesh_graph_mlp.py · L462-L495](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L462-L495) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [utils.py · L245-L286](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L245-L286) | 152ce8b5c6ed |
| Ascend/torchair | [index_select.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [mul.py · L28-L50](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L28-L50) | 05552ce174dd |
| Ascend/torchair | [expand.py · L12-L23](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L12-L23) | 05552ce174dd |
| Ascend/torchair | [scatter_add.py · L19-L24](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/scatter_add.py#L19-L24) | 05552ce174dd |
| Ascend/torchair | [scatter_add_.py · L4-L9](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/scatter_add_.py#L4-L9) | 05552ce174dd |
| Ascend/torchair | [clone.py · L4-L13](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/clone.py#L4-L13) | 05552ce174dd |
