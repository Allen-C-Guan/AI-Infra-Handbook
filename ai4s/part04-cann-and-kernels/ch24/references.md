# 第 24 章参考资料与适用条件

[返回正文](README.md)

用下表决定可以引用到哪一层。滚动文档提供术语、使用范围和复查入口，遇到不一致时取本章实际版本的源码和复现实验。

## 几何约束为什么值得带进系统

[NequIP](https://arxiv.org/abs/2101.03164)、[MACE](https://arxiv.org/abs/2206.07697) 与 [e3nn 的介绍](https://arxiv.org/abs/2207.09453) 用于确定为什么有多种几何类型、方向量以及共享参数。对照 [e3nn 的变换测试](https://docs.e3nn.org/en/stable/guide/equivar_testing.html) 和[张量积手册](https://docs.e3nn.org/en/stable/api/o3/o3_tp.html)，本章另加范数相同的错误、重新编号、仅重排边、镜像与混合导数差分。七点例的径向函数和能量读出专为教学构造。

e3nn 0.5.8 使用提交 `d7661462f07773b78e9dd1141520d41ab33aed1c`。沿表示维数、全连接指令生成、路径权重、角系数与生成代码核对。`lesson.py` 的计数受段、副本、张量积连接、归一化和基底选择共同约束。实测比对地址求值、公开 NumPy 接口与 PyTorch 的前后向。其他规范不能直接沿用六行和 86 项。

## 领域库做了哪些承诺

[分段张量积教程](https://docs.nvidia.com/cuda/cuequivariance/tutorials/stp.html)、[布局](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance.IrrepsLayout.html) 与[多项式接口](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance.SegmentedPolynomial.html) 解释段号、指标、组合和方向导数。查阅 [NVIDIA 工程博客](https://developer.nvidia.com/blog/accelerate-drug-and-material-discovery-with-new-math-library-nvidia-cuequivariance/) 了解该库希望优化的工作量。本章没有将博客数字当作跨平台预测。

cuEquivariance 和 PyTorch 前端为 0.14.0，提交 `321bedc9bf66b9b8a8258dd220602a817d36c959`。从描述符、固定表、求值与反向映射走到 PyTorch 封装和实际选择。CPU 运行 `public.py`，向前端请求 fused_tp 后实际选择 naive。CUDA 入口独立，未获 GPU 运行证据。

[软件包](https://pypi.org/project/mace-torch/0.3.17/)、[项目说明](https://mace-docs.readthedocs.io/en/latest/guide/cuda_acceleration.html) 与[库方接入教程](https://docs.nvidia.com/cuda/cuequivariance/tutorials/pytorch/MACE.html) 帮助区分开关和目标对象。MACE 0.3.17 源码提交 `e37c8583a8b1b586e5888fa6dca86e8f591e2606`。以 0.4.4 版 e3nn 单独装载，对照封装、两层实参、力和参数梯度。跳连与边卷积接入的对象不同。对拒绝的融合请求没有推断执行时间。

## 生成实现能支持到哪里

[OpenEquivariance 研究](https://arxiv.org/abs/2501.13986) 及[公开工程](https://github.com/PASSIONLab/OpenEquivariance) 提供将结构信息交给生成器的另一条路线。考察调度和合并邻居读取的前提。随书实现独立从公开描述符生成，不能代表该工程的性能。

[Ascend C 混合编程说明](https://asc.gitcode.com/api/SIMT-API/SIMD_SIMT_hybrid_programming_intro/extended_syntax/kernel_function_config.html) 用于分清设备入口和 SIMT 函数。工具包与本机头文件为 CANN 9.2.1。实际源码在 `generate.py` 和 `combine.py`，构建哈希分别在 kernel 与 fusion 中。950DT FP32、固定布局、合成小层，求导仅到两层。真实模型只在 CPU 检查。更大的副本、更换基底、不同布局、在线建图与完整训练集都要另验。

最后重读两个反例。错误基底藏在不变的范数后，错误回传藏在正确的能量与力后。任何只证明接口可调用的资料，都没有单独排除这两类错误。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| e3nn/e3nn | [_irreps.py · L220-L241](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_irreps.py#L220-L241) | d7661462f077 |
| e3nn/e3nn | [_irreps.py · L173-L201](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_irreps.py#L173-L201) | d7661462f077 |
| e3nn/e3nn | [_irreps.py · L429-L452](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_irreps.py#L429-L452) | d7661462f077 |
| e3nn/e3nn | [_irreps.py · L229-L241](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_irreps.py#L229-L241) | d7661462f077 |
| NVIDIA/cuEquivariance | [irrep_o3.py · L62-L83](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/group_theory/representations/irrep_o3.py#L62-L83) | 321bedc9bf66 |
| e3nn/e3nn | [_sub.py · L49-L64](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_sub.py#L49-L64) | d7661462f077 |
| e3nn/e3nn | [_tensor_product.py · L431-L439](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_tensor_product.py#L431-L439) | d7661462f077 |
| e3nn/e3nn | [_tensor_product.py · L397-L407](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_tensor_product.py#L397-L407) | d7661462f077 |
| e3nn/e3nn | [_wigner.py · L102-L151](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_wigner.py#L102-L151) | d7661462f077 |
| e3nn/e3nn | [_codegen.py · L145-L169](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_codegen.py#L145-L169) | d7661462f077 |
| NVIDIA/cuEquivariance | [irreps_tp.py · L22-L47](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/group_theory/descriptors/irreps_tp.py#L22-L47) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [irreps_tp.py · L82-L91](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/group_theory/descriptors/irreps_tp.py#L82-L91) | 321bedc9bf66 |
| e3nn/e3nn | [_tensor_product.py · L220-L230](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_tensor_product.py#L220-L230) | d7661462f077 |
| e3nn/e3nn | [_tensor_product.py · L277-L324](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_tensor_product.py#L277-L324) | d7661462f077 |
| e3nn/e3nn | [_codegen.py · L160-L166](https://github.com/e3nn/e3nn/blob/d7661462f07773b78e9dd1141520d41ab33aed1c/e3nn/o3/_tensor_product/_codegen.py#L160-L166) | d7661462f077 |
| NVIDIA/cuEquivariance | [segmented_tensor_product.py · L1243-L1282](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/segmented_polynomials/segmented_tensor_product.py#L1243-L1282) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial.py · L1102-L1133](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/segmented_polynomials/segmented_polynomial.py#L1102-L1133) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial.py · L383-L410](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/segmented_polynomials/segmented_polynomial.py#L383-L410) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [evaluate.py · L87-L138](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/segmented_polynomials/evaluate.py#L87-L138) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [tp_fully_connected.py · L95-L157](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/operations/tp_fully_connected.py#L95-L157) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [irreps_layout.py · L26-L73](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/group_theory/irreps_array/irreps_layout.py#L26-L73) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [tp_fully_connected.py · L192-L207](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/operations/tp_fully_connected.py#L192-L207) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial.py · L153-L213](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial.py#L153-L213) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial.py · L348-L371](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial.py#L348-L371) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial_fused_tp.py · L76-L126](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_fused_tp.py#L76-L126) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [segmented_polynomial_fused_tp.py · L185-L228](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_fused_tp.py#L185-L228) | 321bedc9bf66 |
| ACEsuit/mace | [models.py · L277-L327](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/models.py#L277-L327) | e37c8583a8b1 |
| ACEsuit/mace | [blocks.py · L938-L996](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/blocks.py#L938-L996) | e37c8583a8b1 |
| ACEsuit/mace | [blocks.py · L996-L1037](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/blocks.py#L996-L1037) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L33-L64](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L33-L64) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L378-L413](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L378-L413) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L270-L321](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L270-L321) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L134-L177](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L134-L177) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L177-L215](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L177-L215) | e37c8583a8b1 |
| ACEsuit/mace | [utils.py · L33-L55](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/utils.py#L33-L55) | e37c8583a8b1 |
| ACEsuit/mace | [wrapper_ops.py · L321-L374](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/wrapper_ops.py#L321-L374) | e37c8583a8b1 |
