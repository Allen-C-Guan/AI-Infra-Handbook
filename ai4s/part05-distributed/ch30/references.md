# 第 30 章参考资料与适用条件

[返回正文](README.md)

本章把三种问题分开核查。模型的下一层需要哪组频率，库如何定义归属与工作区，选定运行时实际提交了什么。实验从本次重新生成的输入和两套进程原件取数。

## 科学负载与对照条件

- [FNO 原文](https://arxiv.org/abs/2010.08895)、[模型并行 FNO](https://arxiv.org/abs/2204.01205)、[FourCastNet](https://arxiv.org/abs/2202.11214)和[高分辨率训练的系统实现](https://arxiv.org/abs/2208.05419)用于辨认一层谱变换在大模型中的位置。NeuralOperator 固定 a6648ee，实数路径的变换、调整频率顺序和[逆变换前的端点处理](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L556-L588)与我们的对照层分开。课堂程序使用三场、实增益、共享实矩阵和局部残差，训练只到输入与共享参数的一阶导数。
- [从全场交换到少量模式直接投影的研究](https://arxiv.org/abs/2607.14394)提供相反路线。这里另做一个不需要复现其完整系统的受控对照。末轴保留本地 FFT，横向显式实矩阵，每端复制选中系数，实际只用一次 AllReduce，按各自原位置求逆。与文献报告的分布式权重策略、算法和性能不能等同。CPU 和四卡都保留变换后真实消费者，单列一次性建表，额外运行不同长度的请求序列。
- [JAX 社区讨论反向与逆变换的区别](https://github.com/jax-ml/jax/discussions/34553)是核查线索。我们在四卡上测真实输入反馈和完整权重反馈，未尝试以简单反转三次 FFT 代替自动微分。

## 分布与库实现

- [2DECOMP&FFT 项目](https://2decomp.org/)提供规则网格的分区背景。[MPI 4.1 全交换](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node128.htm)与 mpi4py 4.1.2 提交 1c40e596 结合核查。MPI.INT64_T 唯一标记与 MPI.C_DOUBLE_COMPLEX 的频域实验独立。载荷按发送侧排除自发，另记本端逻辑缓冲与补齐，不能用模型字节代表链路实际字节。
- [FFTW MPI 实数布局](https://www.fftw.org/fftw3_doc/Multi_002ddimensional-MPI-DFTs-of-Real-Data.html)、[尺寸查询](https://www.fftw.org/fftw3_doc/MPI-Data-Distribution-Functions.html)、[转置分布说明](https://www.fftw.org/fftw3_doc/Transposed-distributions.html)。取[官网源包](https://www.fftw.org/download.html) 3.3.11，另编单精度 MPI 共享库。源码包及构建参数在实验手册，所查 api.c、rdft2-rank-geq2-transposed.c、transpose-pairwise.c、transpose-alltoall.c 等六个 MPI 文件与 d69d34f0 相同。应用只拦截选中计划用到的三种 MPI 入口，同一窗口不跨方向累计。不同平台的算法选择可能不同。
- NVIDIA 以 cuFFTMp 12.6.0 的[使用约定](https://docs.nvidia.com/cuda/cufftmp/12.6.0/usage/api_usage.html)、[工作区](https://docs.nvidia.com/cuda/cufftmp/12.6.0/usage/memory.html)、[性能说明](https://docs.nvidia.com/cuda/cufftmp/12.6.0/usage/performances.html)及 CUDALibrarySamples 固定 a94482eb 为准。额外查[旧式分开设置分布的写法](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_pencils/cufftmp_r2c_c2r_pencils.cu#L33-L63)与[工程团队的多节点讨论](https://developer.nvidia.com/blog/?p=43439)。同一套工作区的最大值示范限该 NVSHMEM 样例。图 25 根据真实盒子公式复算，图 26 数值为讲解用假设。未实测 NVIDIA GPU 或 NVSHMEM。
- [jaxDecomp 分布式 FFT 文档](https://jaxdecomp.readthedocs.io/en/stable/03-distributed_ffts.html)检索时标注 0.2.7。本次装的是 [0.3.5](https://pypi.org/project/jaxdecomp/0.3.5/)，固定 320cc391。按位置对照轴名。配合 [JAX 分片说明](https://docs.jax.dev/en/latest/jax.sharding.html)和[全交换接口](https://docs.jax.dev/en/latest/_autosummary/jax.lax.all_to_all.html)查优化后的指令，保留完整复谱，用户接口边界独立交付。每次是一个进程、四个逻辑 CPU 设备。看到一项 XLA 集合指令不等于物理连接上只有一个传输包。

## 通信后端和真实执行

- PyTorch 2.10.0 固定 449b1768。除 [rfftn](https://docs.pytorch.org/docs/2.10/generated/torch.fft.rfftn.html) 与 [irfftn](https://docs.pytorch.org/docs/2.10/generated/torch.fft.irfftn.html) 的长度约定，另查 [view_as_complex](https://docs.pytorch.org/docs/2.10/generated/torch.view_as_complex.html) 需要的表示。对照 [NVIDIA torch-harmonics 在不齐分布下的列表收发](https://github.com/NVIDIA/torch-harmonics/blob/4a1c0165b8ea47bf6249306df32ff4cdfbd5e254/torch_harmonics/distributed/primitives.py#L504-L524)，区分库针对特定列表路径的补齐和本章一维缓冲实验。不能把一种入口的限制外推到整个 Gloo。
- Ascend/pytorch 固定 3363ea59，实装扩展 2.10.0.post7，CANN 9.2.1。Ascend/op-plugin 固定 79a42714 作为适配源码对照，结合[底层接口配置](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L195-L211)与运行时实际分派。没有将整个安装二进制假定为所引源码逐行编译。长度 32、512 和 513 均记录了警告、逻辑数量与真实存储。
- [HcclAlltoAllV 9.1.X 参数说明](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclAlltoAllV.md)配合实际通信组与[定长调用](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7536-L7556)取证。事件字段的含义按本次提交量标定。没有拿采集时间代替无采集交付时钟，所有速度限同机四卡或主机实测，未给跨机结论。

若更换库版本，先复查盒子的全局范围和本地步幅，再看分派与执行记录。以真实用户如何读取这份频谱决定还须补做哪些换轴。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| neuraloperator/neuraloperator | [spectral_convolution.py · L442-L480](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L442-L480) | a6648eeeb60f |
| neuraloperator/neuraloperator | [spectral_convolution.py · L481-L561](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L481-L561) | a6648eeeb60f |
| mpi4py/mpi4py | [Comm.pyx · L1049-L1066](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Comm.pyx#L1049-L1066) | 1c40e59629fc |
| FFTW/fftw3 | [api.c · L494-L508](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/api.c#L494-L508) | d69d34f078ba |
| FFTW/fftw3 | [api.c · L276-L305](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/api.c#L276-L305) | d69d34f078ba |
| FFTW/fftw3 | [api.c · L344-L352](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/api.c#L344-L352) | d69d34f078ba |
| FFTW/fftw3 | [rdft2-rank-geq2-transposed.c · L48-L96](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/rdft2-rank-geq2-transposed.c#L48-L96) | d69d34f078ba |
| FFTW/fftw3 | [transpose-pairwise.c · L62-L99](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/transpose-pairwise.c#L62-L99) | d69d34f078ba |
| FFTW/fftw3 | [transpose-alltoall.c · L54-L84](https://github.com/FFTW/fftw3/blob/d69d34f078baee4fa38a035634017404cce3e09a/mpi/transpose-alltoall.c#L54-L84) | d69d34f078ba |
| NVIDIA/CUDALibrarySamples | [cufftmp_r2c_c2r_pencils_cufftMpMakePlan.cu · L98-L151](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_pencils_cufftMpMakePlan/cufftmp_r2c_c2r_pencils_cufftMpMakePlan.cu#L98-L151) | a94482ebecf8 |
| NVIDIA/CUDALibrarySamples | [cufftmp_r2c_c2r_pencils_cufftMpMakePlan.cu · L26-L80](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_pencils_cufftMpMakePlan/cufftmp_r2c_c2r_pencils_cufftMpMakePlan.cu#L26-L80) | a94482ebecf8 |
| NVIDIA/CUDALibrarySamples | [cufftmp_r2c_c2r_shared_scratch.cu · L64-L94](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_shared_scratch/cufftmp_r2c_c2r_shared_scratch.cu#L64-L94) | a94482ebecf8 |
| NVIDIA/CUDALibrarySamples | [cufftmp_r2c_c2r_shared_scratch.cu · L115-L129](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_shared_scratch/cufftmp_r2c_c2r_shared_scratch.cu#L115-L129) | a94482ebecf8 |
| DifferentiableUniverseInitiative/jaxDecomp | [fft.py · L119-L141](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/fft.py#L119-L141) | 320cc3912c30 |
| DifferentiableUniverseInitiative/jaxDecomp | [fft.py · L94-L136](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/jax/fft.py#L94-L136) | 320cc3912c30 |
| DifferentiableUniverseInitiative/jaxDecomp | [pencil_utils.py · L262-L289](https://github.com/DifferentiableUniverseInitiative/jaxDecomp/blob/320cc3912c30edbfaf3a269d24a3a4c4d1d5e924/src/jaxdecomp/_src/pencil_utils.py#L262-L289) | 320cc3912c30 |
| pytorch/pytorch | [SpectralOps.cpp · L393-L397](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L393-L397) | 449b17684101 |
| pytorch/pytorch | [SpectralOps.cpp · L222-L249](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L222-L249) | 449b17684101 |
| Ascend/op-plugin | [FftRfftKernelNpuOpApi.cpp · L40-L82](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FftRfftKernelNpuOpApi.cpp#L40-L82) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L539-L567](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L539-L567) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTc2cKernelNpuOpApi.cpp · L275-L322](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L275-L322) | 79a42714ebf7 |
| pytorch/pytorch | [distributed_c10d.py · L4633-L4665](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L4633-L4665) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7590-L7615](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7590-L7615) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7645-L7661](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7645-L7661) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7493-L7513](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7493-L7513) | 3363ea59d49f |
| neuraloperator/neuraloperator | [spectral_convolution.py · L556-L588](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L556-L588) | a6648eeeb60f |
| NVIDIA/CUDALibrarySamples | [cufftmp_r2c_c2r_pencils.cu · L33-L63](https://github.com/NVIDIA/CUDALibrarySamples/blob/a94482ebecf8b16d5b83ab276b7db3a84979f0e5/cuFFTMp/samples/r2c_c2r_pencils/cufftmp_r2c_c2r_pencils.cu#L33-L63) | a94482ebecf8 |
| NVIDIA/torch-harmonics | [primitives.py · L504-L524](https://github.com/NVIDIA/torch-harmonics/blob/4a1c0165b8ea47bf6249306df32ff4cdfbd5e254/torch_harmonics/distributed/primitives.py#L504-L524) | 4a1c0165b8ea |
| Ascend/op-plugin | [op_plugin_functions.yaml · L195-L211](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L195-L211) | 79a42714ebf7 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7536-L7556](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7536-L7556) | 3363ea59d49f |
