# 第 36 章参考资料与适用条件

[返回正文](README.md)

原理用于预测错误先发生在哪里。框架源码用于寻找能控制这条路径的层。设备实验只覆盖本机和所列输入。

## 表示、求和与位置误差

[Goldberg 的浮点说明](https://docs.oracle.com/cd/E19059-01/stud.10/819-0499/ncg_goldberg.html)、[Higham 的求和研究](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf)、[Google 的 BF16 取舍](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus) 与 [CUDA 浮点指南](https://docs.nvidia.com/cuda/floating-point/index.html)分别用于解释中点、求和次序、指数范围和不同的乘加选择。普通求和实验保留真实返回值，不反推出特定内部归约树。成对贡献、周期环和坐标导数均为本章自建的可验证输入。单频使用 CPU 双精度 RFFT 和显式双投影交叉核对，参阅[混合精度神经算子的研究](https://arxiv.org/abs/2307.15034)。未测完整 FNO 的精度与速度。

## 精度策略和执行证据

[混合精度训练论文](https://arxiv.org/abs/1710.03740)、[NVIDIA 训练指南](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)、[PyTorch AMP](https://docs.pytorch.org/docs/2.10/amp.html) 和[社区的显式转换讨论](https://discuss.pytorch.org/t/bfloat16-training-explicit-cast-vs-autocast/202618)用于选择对照。按[数值精度说明](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)核对设备数学模式，按[类型规则](https://docs.pytorch.org/docs/2.10/tensor_attributes.html)与 [result_type](https://docs.pytorch.org/docs/2.10/generated/torch.result_type.html)检查标量和有维偏置。手工输入转换和自动精度的测试用相同原始数据，但实际中转数与有效类型可能不同。

PyTorch 固定 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0，ATen 的 autocast_mode.h 从对应 2.10.0 实装头文件核取。torch_npu 固定 3363ea59d49f3e08cfd8d4a1f532b756ccda0682，按该提交的子模块定位 Ascend/op-plugin 79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3。Python 许可、注册表、包装函数、数学模式与参数传递分别追踪，真实采集仅记录设备可观察量。没有把 dtype 标签或相似数值当成矩阵累加寄存器宽度的保证。CPU 对照也没有被当作 NVIDIA 或昇腾设备实现。

## 两处可以复查的反例

[make_fx](https://docs.pytorch.org/docs/2.10/generated/torch.fx.experimental.proxy_tensor.make_fx.html) 与 [FX 图](https://docs.pytorch.org/docs/2.10/fx.html) 用来理解属性、函数节点和边的差别。固定小图中首次追踪的概率作为属性进入反向，已用不同输入和单边替换复查。这是本实验路径的观测，不能推广到所有版本或推理图。[AMP 示例](https://docs.pytorch.org/docs/2.10/notes/amp_examples.html)与正文 GradScaler 源码解释何时还原梯度。分派记录另核本机设备上请求 Double 的处理及主机转换顺序。

判断一个精度策略时回到失败输入、调用位置与交付范围。局部改变有助于定位，只有完整的合格更新能支持训练收益判断。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [autocast_mode.py · L316-L360](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/autocast_mode.py#L316-L360) | 449b17684101 |
| Ascend/pytorch | [autocast_mode.py · L20-L39](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/amp/autocast_mode.py#L20-L39) | 3363ea59d49f |
| Ascend/pytorch | [AutoCastOps.cpp · L20-L49](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/AutoCastOps.cpp#L20-L49) | 3363ea59d49f |
| Ascend/pytorch | [AutoCastOps.cpp · L76-L85](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/AutoCastOps.cpp#L76-L85) | 3363ea59d49f |
| pytorch/pytorch | [autocast_mode.h · L462-L508](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/autocast_mode.h#L462-L508) | 449b17684101 |
| Ascend/pytorch | [AutoCastOps.cpp · L110-L128](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/AutoCastOps.cpp#L110-L128) | 3363ea59d49f |
| pytorch/pytorch | [autocast_mode.h · L509-L536](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/autocast_mode.h#L509-L536) | 449b17684101 |
| pytorch/pytorch | [autocast_mode.h · L386-L404](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/autocast_mode.h#L386-L404) | 449b17684101 |
| Ascend/op-plugin | [MatmulKernelNpuOpApi.cpp · L87-L115](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/MatmulKernelNpuOpApi.cpp#L87-L115) | 79a42714ebf7 |
| Ascend/op-plugin | [MmKernelNpuOpApi.cpp · L39-L57](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/MmKernelNpuOpApi.cpp#L39-L57) | 79a42714ebf7 |
| Ascend/op-plugin | [OpUtils.cpp · L576-L584](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/OpUtils.cpp#L576-L584) | 79a42714ebf7 |
| Ascend/pytorch | [OpPreparation.cpp · L387-L388](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/OpPreparation.cpp#L387-L388) | 3363ea59d49f |
| Ascend/pytorch | [CalcuOpUtil.cpp · L341-L383](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CalcuOpUtil.cpp#L341-L383) | 3363ea59d49f |
| Ascend/pytorch | [npu_config.py · L158-L187](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/npu_config.py#L158-L187) | 3363ea59d49f |
| Ascend/op-plugin | [LayerNormKernelNpuOpApi.cpp · L70-L101](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/LayerNormKernelNpuOpApi.cpp#L70-L101) | 79a42714ebf7 |
| pytorch/pytorch | [grad_scaler.py · L190-L217](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L190-L217) | 449b17684101 |
| pytorch/pytorch | [grad_scaler.py · L235-L286](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L235-L286) | 449b17684101 |
| pytorch/pytorch | [grad_scaler.py · L315-L358](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L315-L358) | 449b17684101 |
| pytorch/pytorch | [grad_scaler.py · L455-L468](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L455-L468) | 449b17684101 |
| pytorch/pytorch | [grad_scaler.py · L513-L540](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L513-L540) | 449b17684101 |
| pytorch/pytorch | [grad_scaler.py · L331-L347](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/amp/grad_scaler.py#L331-L347) | 449b17684101 |
| Ascend/pytorch | [ToKernelNpu.cpp · L27-L46](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/ToKernelNpu.cpp#L27-L46) | 3363ea59d49f |
