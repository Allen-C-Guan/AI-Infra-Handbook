# 第 14 章参考资料与适用条件

[返回正文](README.md)

版本与重载优先，区分算法、特定构建、应用边界和后端执行。正文使用的固定行号与以下链接另有汇总清单。章节原件记录了 PyTorch、torch_npu 的提交和当次设备返回名称。不能把解释性的历史文献当作当前默认值。

## 看谁要保存整张边表

[MeshGraphNets](https://arxiv.org/abs/2010.03409)说明边上产生消息、再汇给节点的应用结构。对照 [PhysicsNeMo 26.05 的处理器](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)，把分段、重建与卸载的决定放回模型接口。[MACE](https://arxiv.org/abs/2206.07697)与 [NequIP](https://arxiv.org/abs/2101.03164)用来核对能量、力与训练的关系。[物理约束学习](https://arxiv.org/abs/1711.10561)提供另一种高阶求导动机。数值试题是教学用小程序，未运行这些论文的完整训练。

## 看谁在作决定

- [PyTorch 2 论文](https://docs.pytorch.org/assets/pytorch2-2.pdf)、[AOTAutograd 的早期设计讨论](https://dev-discuss.pytorch.org/t/torchdynamo-update-6-training-support-with-aotautograd/570)与[早期实验教程](https://docs.pytorch.org/functorch/nightly/notebooks/aot_autograd_optimizations.html)解释联看前后向的动机。真实路径以 PyTorch 2.10 源码、回调与运行顺序核对。
- [次线性存储训练](https://arxiv.org/abs/1604.06174)、[Checkmate](https://arxiv.org/abs/1910.02653)、[最小割开发讨论](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467)、[激活重算的工程方法](https://pytorch.org/blog/activation-checkpointing-techniques/)与 [JAX 的显式残留量策略](https://docs.jax.dev/en/latest/gradient-checkpointing.html)回答不同约束下应该把哪些量留给反向。不能把一次网络切割的最小权重解释为最小峰值。
- 对[按值重复](https://docs.pytorch.org/docs/2.10/generated/torch.repeat_interleave.html)、[分段归约](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html)和[激活检查点](https://docs.pytorch.org/docs/2.10/checkpoint.html)分别看输入前提、重放要求和实现路径。非负但总数错误的样本只在指定的 CPU 对照使用。特定构建的表现不为其他系统定义非法输入的语义。

## 训练与实际运行

- 对照 [torch.autograd.grad](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad.html)、[torch.func.grad](https://docs.pytorch.org/docs/2.10/generated/torch.func.grad.html)、[扩展求导](https://docs.pytorch.org/docs/2.10/notes/extending.html)、[双重反向的中间值陷阱](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)和[二阶数值检查](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.gradcheck.gradgradcheck.html)。[社区案例](https://github.com/pytorch/pytorch/issues/183603)仅用作排查线索，不推断本机异常根因。
- [叶子钩子](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.register_hook.html)、[保存张量钩子](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html)与 [Compiled Autograd 教程](https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html)分别用于验证梯度流、存储和运行时的反向捕获。当前版本用内部入口记录单次引擎遍历。
- [TorchAir 后端接口](https://www.hiascend.com/document/detail/zh/Pytorch/720/modthirdparty/torchairuseguide/torchair_00076.html)与[昇腾内存统计说明](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/memmgmt/docs/en/developer_notes/memory_management/memory_resource_overview.md)作为跨版本概念对照。现场使用 torch_npu 2.10.0.post7、配套 TorchAir 和 CANN 9.2.1 路径，直接校对安装代码。设备核记录按微秒与同次的主机区间配对。采集日志提示部分内存记录不完整，内存比较独立使用分配器计数。

## 直接核查的实现

- [TorchAir 输入协议和编译回调](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L640-L667)、[配置和分解](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1070)及[节点转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1697-L1760)。
- [固定构建的索引读取](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L4-L17)、[常数的构造](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/ge/_ge_graph.py#L1642-L1661)、[GE 实图编译](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1304-L1318)。
- [torch_npu 的峰值复位](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L376-L393)及[分配器口径](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L481)。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [Repeat.cpp · L18-L34](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.cpp#L18-L34) | 449b17684101 |
| pytorch/pytorch | [common.py · L109-L134](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/common.py#L109-L134) | 449b17684101 |
| pytorch/pytorch | [graph_capture.py · L363-L412](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture.py#L363-L412) | 449b17684101 |
| pytorch/pytorch | [graph_capture_wrappers.py · L384-L416](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L384-L416) | 449b17684101 |
| pytorch/pytorch | [graph_capture.py · L75-L103](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture.py#L75-L103) | 449b17684101 |
| pytorch/pytorch | [graph_compile.py · L1584-L1616](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_compile.py#L1584-L1616) | 449b17684101 |
| pytorch/pytorch | [graph_capture_wrappers.py · L104-L143](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L104-L143) | 449b17684101 |
| pytorch/pytorch | [graph_capture_wrappers.py · L758-L792](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L758-L792) | 449b17684101 |
| pytorch/pytorch | [runtime_wrappers.py · L412-L443](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L412-L443) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L1013-L1044](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1013-L1044) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2930-L2956](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2956) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L1972-L2024](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1972-L2024) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2146-L2171](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2146-L2171) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L3001-L3042](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3001-L3042) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L1906-L1940](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1906-L1940) | 449b17684101 |
| pytorch/pytorch | [partitioners.py · L2468-L2506](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2468-L2506) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2626-L2643](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2626-L2643) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2658-L2668](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2658-L2668) | 449b17684101 |
| pytorch/pytorch | [compile_fx.py · L2173-L2204](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2173-L2204) | 449b17684101 |
| pytorch/pytorch | [decomposition.py · L1194-L1214](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L1194-L1214) | 449b17684101 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L417-L439](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L417-L439) | 152ce8b5c6ed |
| NVIDIA/physicsnemo | [meshgraphnet.py · L503-L517](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L503-L517) | 152ce8b5c6ed |
| pytorch/pytorch | [checkpoint.py · L1063-L1076](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1063-L1076) | 449b17684101 |
| pytorch/pytorch | [checkpoint.py · L349-L379](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L349-L379) | 449b17684101 |
| ACEsuit/mace | [utils.py · L33-L49](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L49) | dfa569adf258 |
| mir-group/nequip | [grad_output.py · L214-L225](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L225) | 627ea6cea848 |
| pytorch/pytorch | [function.py · L40-L66](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/function.py#L40-L66) | 449b17684101 |
| pytorch/pytorch | [trace_rules.py · L230-L241](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/trace_rules.py#L230-L241) | 449b17684101 |
| pytorch/pytorch | [runtime_wrappers.py · L2339-L2364](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L2339-L2364) | 449b17684101 |
| pytorch/pytorch | [eager_transforms.py · L1355-L1418](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1355-L1418) | 449b17684101 |
| pytorch/pytorch | [compiled_autograd.py · L1470-L1506](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L1470-L1506) | 449b17684101 |
| pytorch/pytorch | [compiled_autograd.py · L443-L469](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L443-L469) | 449b17684101 |
| pytorch/pytorch | [compiled_autograd.py · L1128-L1149](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L1128-L1149) | 449b17684101 |
| pytorch/pytorch | [compiled_autograd.py · L829-L842](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L829-L842) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L989-L1037](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L989-L1037) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1143-L1157](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1143-L1157) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L817-L831](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L817-L831) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L768-L793](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L768-L793) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1584-L1626](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1584-L1626) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1214-L1225](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1214-L1225) | 05552ce174dd |
| Ascend/torchair | [repeat_interleave.py · L4-L22](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/repeat_interleave.py#L4-L22) | 05552ce174dd |
| Ascend/torchair | [auto_generated_ge_raw_ops.py · L80103-L80140](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py#L80103-L80140) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L479-L506](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L479-L506) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L27-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L27-L62) | 05552ce174dd |
| pytorch/pytorch | [__init__.py · L207-L233](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L207-L233) | 449b17684101 |
| Ascend/pytorch | [memory.py · L376-L393](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L376-L393) | 3363ea59d49f |
| Ascend/torchair | [npu_fx_compiler.py · L640-L667](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L640-L667) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1070](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1070) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1697-L1760](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1697-L1760) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L4-L17](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L4-L17) | 05552ce174dd |
| Ascend/torchair | [_ge_graph.py · L1642-L1661](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/ge/_ge_graph.py#L1642-L1661) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1304-L1318](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1304-L1318) | 05552ce174dd |
| Ascend/pytorch | [memory.py · L447-L481](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L481) | 3363ea59d49f |
