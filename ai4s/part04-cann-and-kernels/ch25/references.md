# 第 25 章参考资料与适用条件

[返回正文](README.md)

本章只用合成传感器和通用张量研究系统行为。读者可在每个判断旁边查原始说明和源码。下列资料说明查阅目的与不能外推的范围。

## 数值与硬件

[在线归一化](https://arxiv.org/abs/1805.02867)、[FlashAttention](https://arxiv.org/abs/2205.14135)、[FlashAttention-2](https://arxiv.org/abs/2307.08691)用于区分行状态、片上分块、反向重算及分查询与分键的工作分配。对照 [Triton 的融合 softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) 检查补齐、整行归约和带宽条件。随书普通 Python 的键块在张量级可见，没有据此断言驻留或复刻某个成品核。数据通路使用正文所引 Ascend C 指南和第 18 章的目标机检查方法。逻辑预算、后端工作区、分配器增量分别记录。

## 框架

[PyTorch 2.10 的 expand](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html)、[SDPA](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html)、[安全 softmax 示例](https://docs.pytorch.org/maskedtensor/main/notebooks/safe_softmax.html)用于确定零步幅、浮点与布尔掩码差异、无有效项时的数值缺口。实测 CPU 和 NPU 的 PyTorch 提交都是 `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`。沿 TensorShape、TensorAdvancedIndexing、transformers/attention.cpp 与实际 CPU 分配事件核对。章节明确选择整行零与零反馈。

[FlexAttention 初篇](https://pytorch.org/blog/flexattention/)、[后续工程说明](https://pytorch.org/blog/flexattention-for-inference/)、[对应版本接口](https://docs.pytorch.org/docs/2.10/nn.attention.flex_attention.html)和[社区的 CPU 问题](https://github.com/pytorch/pytorch/issues/169224) 提供检查模板的切口。实测本机 aarch64 普通入口，独立记录捕获、编译和训练。CPU 编译生成的文件存放于实验详情目录。正文报告的是当前生成文本中的行与尺寸。GPU 的模板只用于源码分析，不能由普通入口的数值通过认定设备专用核已运行。

## 领域接口

DeepSpeed 提交 `85c9a83c7440638c1f2613fa1fff78a5abee09d0` 的通用注意力包装器、CUDA 前向和反向用于读出偏置轴、连续化、倍率、对齐、反向分配。没有对该工程做设备性能或质量结论。NVIDIA cuEquivariance 0.14.0 提交 `321bedc9bf66b9b8a8258dd220602a817d36c959`，以 [前端说明](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.triangle_attention.html) 与 [长度转换](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.mask_to_kv_lengths.html) 核对公开文件和安装件。CPU 只验证前缀检查、互斥参数、导入失败三个环节。扩展内部选择、CUDA 的全空行与四份反馈还须另验。

## 昇腾实测

实际单卡环境 Ascend950DT_9582、CANN 9.2.1、torch_npu 2.10.0.post7，安装件报告 torch_npu 提交 `3363ea59d49f3e08cfd8d4a1f532b756ccda0682`。op-plugin 源码对照 `79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3` 中注册表、V2 入口、公共设备分支与普通 SDPA 分派。型号分支的实际选择以带有 aclnn 名字的同步窗口为证。[V4 前向](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/aclnnFlashAttentionScoreV4.md) 与 [V4 反向](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/aclnnFlashAttentionScoreGradV4.md) 约束本次 C++ 实验。对照 [GradV2](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/aclnnFlashAttentionScoreGradV2.md) 可见不同入口也有未用输出，不能以这个相似点推断本机走了 V2。两种已知预填、两个同步点与独立 dB 参照共同排除只有尺寸正确的情况。

TorchAir 在 `05552ce174ddf3888135885d8f95474eda349308` 对照已安装的转换器。重点核 _softmax、gt、any、isneginf、all、amax 和 max 的具体分支。核对 [后端局部分解入口](https://www.hiascend.com/document/detail/zh/Pytorch/720/modthirdparty/torchairuseguide/torchair_00076.html)。图内空行以单归约、整层复现、单键变化和分解后复测为证据。局部规则只限本次输入、类型和求导要求，未修改全局安装或声称已经修复上游。

最终对照从输入到反馈。每个计时结论均限其形状、窗口与设备状态，第一次与第二次独立运行都保留。没有把设备上任务数减少直接解释成稳定加速。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [TensorShape.cpp · L1344-L1372](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorShape.cpp#L1344-L1372) | 449b17684101 |
| pytorch/pytorch | [TensorAdvancedIndexing.cpp · L2484-L2499](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2484-L2499) | 449b17684101 |
| pytorch/pytorch | [flex_attention.py.jinja · L99-L124](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/templates/flex_attention.py.jinja#L99-L124) | 449b17684101 |
| deepspeedai/DeepSpeed | [evoformer_attn.py · L88-L106](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/deepspeed/ops/deepspeed4science/evoformer_attn.py#L88-L106) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [attention_cu.cu · L112-L146](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/csrc/deepspeed4science/evoformer_attn/attention_cu.cu#L112-L146) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [evoformer_attn.py · L62-L85](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/deepspeed/ops/deepspeed4science/evoformer_attn.py#L62-L85) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [attention_cu.cu · L64-L109](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/csrc/deepspeed4science/evoformer_attn/attention_cu.cu#L64-L109) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [attention_back.cu · L109-L137](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/csrc/deepspeed4science/evoformer_attn/attention_back.cu#L109-L137) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [evoformer_attn.py · L14-L30](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/deepspeed/ops/deepspeed4science/evoformer_attn.py#L14-L30) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [evoformer_attn.py · L33-L56](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/deepspeed/ops/deepspeed4science/evoformer_attn.py#L33-L56) | 85c9a83c7440 |
| deepspeedai/DeepSpeed | [attention_back.cu · L154-L164](https://github.com/deepspeedai/DeepSpeed/blob/85c9a83c7440638c1f2613fa1fff78a5abee09d0/csrc/deepspeed4science/evoformer_attn/attention_back.cu#L154-L164) | 85c9a83c7440 |
| NVIDIA/cuEquivariance | [triangle.py · L89-L118](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py#L89-L118) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [triangle.py · L128-L137](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py#L128-L137) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [triangle.py · L34-L72](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py#L34-L72) | 321bedc9bf66 |
| NVIDIA/cuEquivariance | [triangle.py · L191-L205](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py#L191-L205) | 321bedc9bf66 |
| pytorch/pytorch | [functional.py · L5932-L5975](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/functional.py#L5932-L5975) | 449b17684101 |
| pytorch/pytorch | [attention.cpp · L915-L925](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/attention.cpp#L915-L925) | 449b17684101 |
| pytorch/pytorch | [attention.cpp · L678-L687](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/transformers/attention.cpp#L678-L687) | 449b17684101 |
| pytorch/pytorch | [flex_attention.py · L159-L198](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/flex_attention.py#L159-L198) | 449b17684101 |
| pytorch/pytorch | [flex_attention.py · L228-L267](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/flex_attention.py#L228-L267) | 449b17684101 |
| pytorch/pytorch | [common.py.jinja · L82-L109](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/templates/common.py.jinja#L82-L109) | 449b17684101 |
| pytorch/pytorch | [flex_attention.py · L179-L196](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/attention/flex_attention.py#L179-L196) | 449b17684101 |
| pytorch/pytorch | [flex_backwards.py.jinja · L409-L440](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/templates/flex_backwards.py.jinja#L409-L440) | 449b17684101 |
| pytorch/pytorch | [flex_backwards.py.jinja · L578-L617](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/templates/flex_backwards.py.jinja#L578-L617) | 449b17684101 |
| pytorch/pytorch | [flex_attention.py · L115-L132](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/flex_attention.py#L115-L132) | 449b17684101 |
| pytorch/pytorch | [flex_cpu.py · L30-L80](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/kernel/flex/flex_cpu.py#L30-L80) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L6311-L6343](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L6311-L6343) | 79a42714ebf7 |
| Ascend/op-plugin | [torch_npu-npu_fused_floyd_attention.md · L12-L39](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fused_floyd_attention.md#L12-L39) | 79a42714ebf7 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L6304-L6309](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L6304-L6309) | 79a42714ebf7 |
| Ascend/op-plugin | [torch_npu-npu_fusion_attention_v2.md · L62-L87](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fusion_attention_v2.md#L62-L87) | 79a42714ebf7 |
| Ascend/op-plugin | [torch_npu-npu_fusion_attention_v2.md · L96-L104](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fusion_attention_v2.md#L96-L104) | 79a42714ebf7 |
| Ascend/op-plugin | [torch_npu-npu_fusion_attention_v2.md · L120-L136](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fusion_attention_v2.md#L120-L136) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L961-L986](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L961-L986) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L861-L873](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L861-L873) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L922-L946](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L922-L946) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L293-L301](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L293-L301) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L353-L383](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L353-L383) | 79a42714ebf7 |
| Ascend/op-plugin | [torch_npu-npu_fusion_attention_v2.md · L149-L174](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fusion_attention_v2.md#L149-L174) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L271-L279](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L271-L279) | 79a42714ebf7 |
| Ascend/op-plugin | [FlashAttentionV2KernelNpuOpApi.cpp · L385-L401](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FlashAttentionV2KernelNpuOpApi.cpp#L385-L401) | 79a42714ebf7 |
| Ascend/torchair | [_softmax.py · L30-L51](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_softmax.py#L30-L51) | 05552ce174dd |
| Ascend/torchair | [_softmax.py · L4-L17](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_softmax.py#L4-L17) | 05552ce174dd |
| Ascend/torchair | [isneginf.py · L4-L7](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/isneginf.py#L4-L7) | 05552ce174dd |
| Ascend/torchair | [all.py · L13-L16](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/all.py#L13-L16) | 05552ce174dd |
| Ascend/torchair | [gt.py · L36-L42](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/gt.py#L36-L42) | 05552ce174dd |
| Ascend/torchair | [any.py · L35-L46](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/any.py#L35-L46) | 05552ce174dd |
| Ascend/torchair | [amax.py · L4-L9](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/amax.py#L4-L9) | 05552ce174dd |
| Ascend/torchair | [max.py · L20-L31](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/max.py#L20-L31) | 05552ce174dd |
| Ascend/op-plugin | [ScaledDotProductAttentionKernelNpuOpApi.cpp · L270-L302](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScaledDotProductAttentionKernelNpuOpApi.cpp#L270-L302) | 79a42714ebf7 |
| Ascend/op-plugin | [ScaledDotProductAttentionKernelNpuOpApi.cpp · L331-L341](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScaledDotProductAttentionKernelNpuOpApi.cpp#L331-L341) | 79a42714ebf7 |
| Ascend/op-plugin | [ScaledDotProductAttentionKernelNpuOpApi.cpp · L376-L382](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScaledDotProductAttentionKernelNpuOpApi.cpp#L376-L382) | 79a42714ebf7 |
