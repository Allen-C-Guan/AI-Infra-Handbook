# 第 7 章参考资料与适用条件

[返回正文](README.md)

- 固定 PyTorch 2.10.0+cpu 的 Git 修订 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0。复查 Python 参数、C++ 绑定、GraphTask、Engine、InputBuffer 和 SavedVariable、导数定义及后端。源码位置见下表。
- [自动微分说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html)和[引擎文章](https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/)分别读语义和实现，细节以固定提交为准。对照社区[钩子说明](https://dev-discuss.pytorch.org/t/pytorch-hooks-part-1-all-the-available-hooks/246)、[官方保存钩子实验](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html)和[双重反向教程](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)，控制原位错误与干预次序。观察到的具体顺序只对本次 CPU 有效。
- 对照 [PhysicsNeMo 26.05](https://docs.nvidia.com/physicsnemo/26.05/physicsnemo/api/physicsnemo.sym.html) 里 PhysicsInformer、GradientCalculator 的职责，算例自己构造，不声称测了该完整框架。[JAX](https://docs.jax.dev/en/latest/jacobian-vector-products.html) 对照算子变换。
- 昇腾分成 torch_npu 2.10.0.post7 直接注册、配套 op-plugin、包内 TorchAir 转换器、独立仓库的 https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/tanh_backward.py 和 CANN 9.2.1 头文件。两个转换器文件字节不同，函数式重载均以 output 在前生成 TanhGrad，另一个 out 重载显式报不支持。离线子图使用包内版本的两个 32×768 FP32 元数据输入，无物理设备运行。CUDA 只追公开源。硬件实测不可由这些证据外推。
- 两轮分别使用独立的进程。CPU 主测试与后端探针进程隔离，计时同样隔离钩子。第 7 章的额外策略是把所需方向随层传递，另测分批即反向。所有结果均为独立小例，不外推大型 PINN。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [variable.h · L227-L265](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/variable.h#L227-L265) | 449b17684101 |
| pytorch/pytorch | [variable.cpp · L317-L331](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/variable.cpp#L317-L331) | 449b17684101 |
| pytorch/pytorch | [function.h · L113-L157](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/function.h#L113-L157) | 449b17684101 |
| pytorch/pytorch | [edge.h · L14-L39](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/edge.h#L14-L39) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L350-L373](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L350-L373) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L486-L524](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L486-L524) | 449b17684101 |
| pytorch/pytorch | [graph.py · L856-L870](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/graph.py#L856-L870) | 449b17684101 |
| pytorch/pytorch | [python_engine.cpp · L231-L363](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/python_engine.cpp#L231-L363) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1288-L1358](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1288-L1358) | 449b17684101 |
| pytorch/pytorch | [graph_task.h · L18-L72](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/graph_task.h#L18-L72) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1327-L1358](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1327-L1358) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1250-L1286](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1250-L1286) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1666-L1758](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1666-L1758) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1160-L1235](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1160-L1235) | 449b17684101 |
| pytorch/pytorch | [input_buffer.cpp · L192-L244](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/input_buffer.cpp#L192-L244) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1064-L1091](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1064-L1091) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1092-L1135](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1092-L1135) | 449b17684101 |
| pytorch/pytorch | [engine.h · L86-L109](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.h#L86-L109) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1130-L1136](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1130-L1136) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L130-L139](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L130-L139) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L486-L523](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L486-L523) | 449b17684101 |
| pytorch/pytorch | [engine.cpp · L1331-L1339](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/engine.cpp#L1331-L1339) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L201-L231](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L201-L231) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L165-L200](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L165-L200) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L244-L257](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L244-L257) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L1755-L1757](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1755-L1757) | 449b17684101 |
| pytorch/pytorch | [derivatives.yaml · L2707-L2710](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2707-L2710) | 449b17684101 |
| pytorch/pytorch | [native_functions.yaml · L13257-L13269](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L13257-L13269) | 449b17684101 |
| pytorch/pytorch | [BinaryOps.cpp · L526-L528](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/BinaryOps.cpp#L526-L528) | 449b17684101 |
| pytorch/pytorch | [BinaryOpsKernel.cpp · L1007-L1019](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp#L1007-L1019) | 449b17684101 |
| pytorch/pytorch | [BinaryMiscBackwardOpsKernels.cu · L117-L129](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/BinaryMiscBackwardOpsKernels.cu#L117-L129) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L5098-L5113](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L5098-L5113) | 79a42714ebf7 |
| Ascend/op-plugin | [TanhBackwardKernelNpu.cpp · L24-L49](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/TanhBackwardKernelNpu.cpp#L24-L49) | 79a42714ebf7 |
| Ascend/torchair | [tanh_backward.py · L9-L25](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/tanh_backward.py#L9-L25) | e1118e8b0fc1 |
