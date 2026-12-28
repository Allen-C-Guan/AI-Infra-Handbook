# 第 48 章参考资料与适用条件

[返回正文](README.md)

## 研究定义

[Lanzieri 等人的论文](https://arxiv.org/pdf/2207.05509)取第二页的更新与修正定义、随时间与半径求值的理由以及作者写明的 16 节点。不能把这个数字和 [0.1.6 的默认构造](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/nn.py#L27-L60)合并。课堂使用 576 个随机初始化参数，终态目标、两步积分和额外时间题均为自主设计。替代方案见 [FlowPM](https://arxiv.org/abs/2010.11847)和 [DISCO-DJ II](https://arxiv.org/abs/2510.05206)。两者影响整套方法如何比较，未移用其速度数据。

## 发行包与模型组件

取 [JaxPM 0.1.6](https://pypi.org/project/jaxpm/0.1.6/) 和 v0.1.6 对应提交 7d765737。正文所引 painting.py、pm.py、nn.py、distributed.py、kernels.py 与安装内容逐字核对。原始函数、注解隔离与独立组合记录于首份结果。[不可变数组的说明](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)用于解释一个实际失败。函数的注解行为以本章所列 Python 版本为限。没有修改安装包，没有重现原论文训练。

[jaxDecomp 0.3.5](https://pypi.org/project/jaxdecomp/0.3.5/) 以 [频率坐标](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fftfreq.py#L32-L55)、[正向](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fft.py#L94-L134)和[逆向](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fft.py#L240-L255)为准。[分布式说明](https://jaxdecomp.readthedocs.io/en/stable/03-distributed_ffts.html)标为 0.2.7，只作机制参考。[自动微分注意事项](https://jaxdecomp.readthedocs.io/en/stable/06-caveats.html)与 [JAX 社区讨论](https://github.com/jax-ml/jax/discussions/34553)帮助分清转置和逆。课堂完整求导程序用普通单端 JAX FFT，逻辑设备单独验证 jaxDecomp 的前向、分片、频率乘法与恢复。

## 编译与设备

[JAX 的计时说明](https://docs.jax.dev/en/latest/benchmarking.html)、[提前编译](https://docs.jax.dev/en/latest/201/aot.html)、[内存分析](https://docs.jax.dev/en/latest/201/memory-spaces.html)与[重算语义](https://docs.jax.dev/en/latest/gradient-checkpointing.html)对应本章的四个观测位置。另以 [XLA 社区一项循环缓冲区讨论](https://github.com/openxla/xla/issues/45912)作为不要只看逻辑大小的线索。实际分配见本次转储。没有将该讨论中的版本现象套到本机。

[PyTorch 2.10 的 FFT 约定](https://docs.pytorch.org/docs/2.10/generated/torch.fft.fftn.html)与[复数存储](https://docs.pytorch.org/docs/2.10/complex_numbers.html)用于适配。按固定 op-plugin 的 [C2C 入口](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L511-L523)、[临时搬运](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L178-L229)与[矩阵乘调用](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L267-L313)定位，结合实测任务名与主机事件。仅说明本机 950DT 上的这套小签名。

## 平台边界

[NVIDIA cuFFTMp 的能力表](https://docs.nvidia.com/cuda/cufftmp/usage/supported_functionalities.html)、[API](https://docs.nvidia.com/cuda/cufftmp/usage/api_usage.html)、[内存开销说明](https://docs.nvidia.com/cuda/cufftmp/12.6.0/usage/memory.html)及 [NVIDIA 的多机 FFT 工程文章](https://developer.nvidia.com/blog/?p=43439)用于对照布局、工作区和通信条件。未在 NVIDIA 多机上运行本章实验。4×4 为同一进程的逻辑 CPU 设备。容量和发布线为教学工单，不能当成 512³ 模型的实测结论。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| DifferentiableUniverseInitiative/JaxPM | [pm.py · L12-L58](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/pm.py#L12-L58) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [pm.py · L232-L265](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/pm.py#L232-L265) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [painting.py · L15-L45](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/painting.py#L15-L45) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [painting.py · L48-L74](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/painting.py#L48-L74) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [painting.py · L109-L128](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/painting.py#L109-L128) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [kernels.py · L68-L96](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/kernels.py#L68-L96) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [kernels.py · L41-L66](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/kernels.py#L41-L66) | 7d7657370172 |
| DifferentiableUniverseInitiative/jaxDecomp | [fft.py · L142-L183](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/fft.py#L142-L183) | 320cc3912c30 |
| DifferentiableUniverseInitiative/jaxDecomp | [fftfreq.py · L32-L55](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fftfreq.py#L32-L55) | 320cc3912c30 |
| DifferentiableUniverseInitiative/JaxPM | [nn.py · L27-L60](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/nn.py#L27-L60) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [nn.py · L6-L24](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/nn.py#L6-L24) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [distributed.py · L32-L37](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/distributed.py#L32-L37) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [pm.py · L41-L58](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/pm.py#L41-L58) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [pm.py · L204-L229](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/pm.py#L204-L229) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [pm.py · L232-L268](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/pm.py#L232-L268) | 7d7657370172 |
| DifferentiableUniverseInitiative/JaxPM | [kernels.py · L157-L165](https://github.com/DifferentiableUniverseInitiative/JaxPM/blob/7d7657370172f1496352938f84fe6db7a9b71b40/jaxpm/kernels.py#L157-L165) | 7d7657370172 |
| DifferentiableUniverseInitiative/jaxDecomp | [fft.py · L94-L134](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fft.py#L94-L134) | 320cc3912c30 |
| DifferentiableUniverseInitiative/jaxDecomp | [fft.py · L240-L255](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fft.py#L240-L255) | 320cc3912c30 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L511-L523](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L511-L523) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L178-L229](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L178-L229) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L267-L313](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L267-L313) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L314-L341](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L314-L341) | 79a42714ebf7 |
