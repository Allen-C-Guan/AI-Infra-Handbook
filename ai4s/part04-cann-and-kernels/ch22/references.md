# 第 22 章参考资料与适用条件

[返回正文](README.md)

材料按要回答的问题排列。正文推理、固定版本源码、两份采集和独立计算互相校对。网页手册可能更新，版本相关判断以实际构建与运行条件为界。

## 哪一段随模式数变小

[FNO 原论文](https://arxiv.org/abs/2010.08895) 提供频域参数化的出发点，[FourCastNet](https://arxiv.org/abs/2202.11214) 给出天气预报中的相关负载。正文只用一维的可微层检查模式截断、局部支路与执行成本。它没有模拟大气演化，也没有把这两篇研究中各自的算子、误差或端到端速度混在一起。阅读 NeuralOperator 的固定提交 a6648eee 时，建议把[正变换与移轴](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L449-L472)、[选取和混合](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L514-L546)、[逆变换的两种组织](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L552-L588) 对齐成一条执行路径。仅看配置字段无法知道这次送入收缩的维度。

## 正确的形状与正确的梯度

- [PyTorch 的工程介绍](https://pytorch.org/blog/the-torch-fft-module-accelerated-fast-fourier-transforms-with-autograd-in-pytorch/) 用于理解接口、加速库和自动微分的关系。作者环境固定 PyTorch 2.10.0+cpu、提交 449b1768。CPU 安装头文件给出的编译条件是 AT_POCKETFFT_ENABLED()=1、AT_MKL_ENABLED()=0，不能根据通用文章给这台机器指定库。
- [RFFT](https://docs.pytorch.org/docs/2.10/generated/torch.fft.rfft.html)、[IRFFT](https://docs.pytorch.org/docs/2.10/generated/torch.fft.irfft.html)、[多维实变换](https://docs.pytorch.org/docs/2.10/generated/torch.fft.rfftn.html) 和[复数视图](https://docs.pytorch.org/docs/2.10/generated/torch.view_as_complex.html) 用于检查缩放、奇偶长度、单边轴和步幅。第 22.2 节的 5×5 反例故意让两轴长度相同。保留一维最后槽的检查仍不足以验证二维实现。
- [自动微分说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html) 配合 [derivatives.yaml](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2915-L2925) 阅读。手算按实值目标与两份实数反馈定义，程序用同样的外来梯度核验。社区的[逆变换求导问题](https://github.com/pytorch/pytorch/issues/109448)与[编译时步幅问题](https://github.com/pytorch/pytorch/issues/182200) 用于挑选容易漏测的边界，不能据此认定问题在当前版本仍在，或宣称本章已测图编译与 CUDA 反向。

## 计划与存储的三套责任

- [FFTW 的实数组物理布局](https://www.fftw.org/fftw3_doc/Real_002ddata-DFT-Array-Format.html)、[实变换](https://www.fftw.org/fftw3_doc/Real_002ddata-DFTs.html)、[批量高级接口](https://www.fftw.org/fftw3_doc/Advanced-Real_002ddata-DFTs.html)、[规划标志](https://www.fftw.org/fftw3_doc/Planner-Flags.html) 与[更换数组](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html) 分别约束填充、尺度、步幅、规划时的输入和执行时的地址。作者编译 3.3.11 单精度与 NEON，另核[线程安全边界](https://www.fftw.org/fftw3_doc/Thread-safety.html)及 [Linux 的 CPU 拓扑](https://docs.kernel.org/admin-guide/cputopology.html)。锁等待由独立 C++ 对照生成。它只能解释这个受控实验。
- [cuFFT 手册](https://docs.nvidia.com/cuda/cufft/index.html) 尤其是[高级布局](https://docs.nvidia.com/cuda/cufft/index.html#advanced-data-layout)与流、工作区约定，配合 [PyTorch 的 CUDA 说明](https://docs.pytorch.org/docs/2.10/notes/cuda.html)及正文标注的固定 CUDA 源码。随书用实际 cuFFT 12.5.0 头文件及 libcufft.so.12 编译链接。地址覆盖、两套嵌入参数及符号依赖可以在宿主核查。设备查询的工作区值、变换输出、CUDA 时间均无作者实测。
- Ascend950DT_9582、CANN 9.2.1、torch_npu 2.10.0.post7。核对了 [Ascend/pytorch 的固定树](https://github.com/Ascend/pytorch/tree/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/third_party) 下 op-plugin 的提交指针是 79a42714。已安装的缓存 Python 文件与[相同提交中的接口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/_fft_plan_cache.py#L7-L23) 摘要一致。正文沿登记、R2C 和 C2R 的实际实现、两份反向、混合缓存和两类创建入口做了区分。[C2C 文件里的 R2C 入口](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L539-L567) 与 [make_plan](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L217-L238) 给出的矩阵形状要由实际任务核验。不同变换、芯片和扩展版本仍需各自检查。分配器的[请求与统计](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1470-L1491) 给出 I 的 832 字节差额的复查入口。

## 为什么不只按乘积数选路

[剪枝 FFT 讨论](https://www.fftw.org/pruned.html) 解释了删除运算后可能失去的原有优化。直接的部分投影另用方向矩阵，代价和剪枝算法不同。把投影与完整 FFT 放进同一请求时，采用相同的频带、局部支路和交付要求。每种实现都要在改变原长、模式数、权重寿命和梯度要求后重新比较。可以迁移的是测量的边界和反例，实际交点需在目标环境复测。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| neuraloperator/neuraloperator | [spectral_convolution.py · L449-L472](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L449-L472) | a6648eeeb60f |
| neuraloperator/neuraloperator | [spectral_convolution.py · L477-L491](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L477-L491) | a6648eeeb60f |
| neuraloperator/neuraloperator | [spectral_convolution.py · L514-L546](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L514-L546) | a6648eeeb60f |
| neuraloperator/neuraloperator | [spectral_convolution.py · L552-L588](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L552-L588) | a6648eeeb60f |
| pytorch/pytorch | [SpectralOps.cpp · L392-L410](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L392-L410) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L222-L246](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L222-L246) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L113-L130](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L113-L130) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L198-L219](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L198-L219) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L132-L157](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L132-L157) | 449b17684101 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L275-L303](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L275-L303) | 79a42714ebf7 |
| pytorch/pytorch | [SpectralOps.cpp · L205-L220](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/mkl/SpectralOps.cpp#L205-L220) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L278-L306](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/mkl/SpectralOps.cpp#L278-L306) | 449b17684101 |
| Ascend/op-plugin | [op_plugin_functions.yaml · L195-L211](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L195-L211) | 79a42714ebf7 |
| Ascend/op-plugin | [FftRfftKernelNpuOpApi.cpp · L40-L81](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FftRfftKernelNpuOpApi.cpp#L40-L81) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L539-L567](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L539-L567) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.h · L73-L88](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L73-L88) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L443-L486](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L443-L486) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L162-L229](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L162-L229) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L261-L314](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L261-L314) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTPlanNpuOpApi.cpp · L217-L238](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L217-L238) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTPlanNpuOpApi.cpp · L141-L215](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L141-L215) | 79a42714ebf7 |
| Ascend/op-plugin | [fft_plan_op_api.h · L23-L29](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L23-L29) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTPlanNpuOpApi.cpp · L85-L105](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L85-L105) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L315-L344](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L315-L344) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L357-L395](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L357-L395) | 79a42714ebf7 |
| pytorch/pytorch | [derivatives.yaml · L2915-L2925](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2915-L2925) | 449b17684101 |
| Ascend/op-plugin | [FFTc2rKernelNpuOpApi.cpp · L24-L34](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2rKernelNpuOpApi.cpp#L24-L34) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTr2cKernelNpuOpApi.cpp · L26-L54](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTr2cKernelNpuOpApi.cpp#L26-L54) | 79a42714ebf7 |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1470-L1491](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1470-L1491) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L93-L102](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L93-L102) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L2172-L2185](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L2172-L2185) | 3363ea59d49f |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L217-L229](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L217-L229) | 79a42714ebf7 |
| pytorch/pytorch | [SpectralOps.cpp · L158-L221](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L158-L221) | 449b17684101 |
| pytorch/pytorch | [CuFFTPlanCache.h · L30-L60](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L30-L60) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L86-L106](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L86-L106) | 449b17684101 |
| pytorch/pytorch | [CuFFTPlanCache.h · L157-L205](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L157-L205) | 449b17684101 |
| pytorch/pytorch | [CuFFTPlanCache.h · L314-L345](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L314-L345) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L215-L267](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L215-L267) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L409-L434](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L409-L434) | 449b17684101 |
| Ascend/op-plugin | [FFTCommonOpApi.h · L36-L68](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L36-L68) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L106-L114](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L106-L114) | 79a42714ebf7 |
| Ascend/op-plugin | [fft_plan_op_api.h · L50-L60](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L50-L60) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L116-L121](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L116-L121) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L20-L51](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L20-L51) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTPlanNpuOpApi.cpp · L227-L237](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L227-L237) | 79a42714ebf7 |
| Ascend/pytorch | [_fft_plan_cache.py · L7-L23](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/_fft_plan_cache.py#L7-L23) | 3363ea59d49f |
| Ascend/pytorch | [Module.cpp · L2264-L2309](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Module.cpp#L2264-L2309) | 3363ea59d49f |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L86-L104](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L86-L104) | 79a42714ebf7 |
| Ascend/op-plugin | [BmmKernelNpuOpApi.cpp · L264-L277](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/BmmKernelNpuOpApi.cpp#L264-L277) | 79a42714ebf7 |
