# 第 3 章参考资料与适用条件

[返回正文](README.md)

- [Williams、Waterman、Patterson 原文](https://aiichironakano.github.io/cs653/Williams-Roofline-CACM09.pdf)讨论与内存层对应的运行强度。[NERSC 教程](https://docs.nersc.gov/tools/performance/roofline/)帮助逐层解读上界。教学算术必须明确数据流经哪层，按算子输入输出计算的逻辑量不能直接宣称是 HBM 流量。
- [CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)、[Event 运行库](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)、[PyTorch CUDA 语义](https://docs.pytorch.org/docs/2.10/notes/cuda.html)用于核对计时边界和流间等待。[Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)与[导出结构](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)追主机活动和设备关联，另读 [NVIDIA 关于可视化开销的工程文章](https://developer.nvidia.com/blog/?p=20916)和 [Nsight Compute 的重放说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。
- 对照[MindStudio 26.2 昇腾 PyTorch 采集说明](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/ascend_pytorch_profiler/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md)、[msProf 文件参考](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/msProf/docs/en/user_guide/profile_data_file_references.md)，分开说明记录层次、精度和关联。所查 torch_npu 发布提交为 3363ea59，文档版本不充当当前安装包实际数据。
- [PyTorch 2.10 Profiler](https://docs.pytorch.org/docs/2.10/profiler.html)与[计时教程](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)说明诊断与无采集计时。[社区标量等待讨论](https://discuss.pytorch.org/t/tensor-item-takes-a-lot-of-running-time/16683)用于提出同步假设，随后查 ATen 与两个后端的源文件。[SciPy 统计说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)对照配对重采样约定。
- 选用 [MeshGraphNets](https://arxiv.org/abs/2010.03409)、[PyG 物化说明](https://pytorch-geometric.readthedocs.io/en/2.7.0/advanced/sparse_tensor.html)、[FNO](https://arxiv.org/abs/2010.08895)、[PINN](https://arxiv.org/abs/1711.10561)作负载背景。实验收入人工消息层、复数矩阵计算与坐标局部反向，不代替完整模型。
- 当前 npu-smi 初始化返回 -8020，没有取得 NPU 或 CUDA 的活动数据。真实 CPU 运行、受控异步次序、纸上时间线与目标设备验证分开。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [profiler.py · L800-L821](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler.py#L800-L821) | 449b17684101 |
| pytorch/pytorch | [profiler_util.py · L139-L204](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler_util.py#L139-L204) | 449b17684101 |
| pytorch/pytorch | [profiler_util.py · L745-L757](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler_util.py#L745-L757) | 449b17684101 |
| pytorch/pytorch | [profiler_util.py · L717-L736](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler_util.py#L717-L736) | 449b17684101 |
| pytorch/pytorch | [module.py · L1829-L1849](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/modules/module.py#L1829-L1849) | 449b17684101 |
| pytorch/pytorch | [Scalar.cpp · L15-L31](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Scalar.cpp#L15-L31) | 449b17684101 |
| pytorch/pytorch | [CUDAScalar.cu · L16-L35](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CUDAScalar.cu#L16-L35) | 449b17684101 |
| Ascend/pytorch | [LocalScalarDenseNpu.cpp · L14-L34](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp#L14-L34) | 3363ea59d49f |
| pytorch/pytorch | [streams.py · L46-L71](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/cuda/streams.py#L46-L71) | 449b17684101 |
| pytorch/pytorch | [streams.py · L197-L245](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/cuda/streams.py#L197-L245) | 449b17684101 |
| Ascend/pytorch | [streams.py · L28-L54](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L54) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L179-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L179-L258) | 3363ea59d49f |
| Ascend/pytorch | [_trace_view_parser.py · L71-L105](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/analysis/prof_view/_trace_view_parser.py#L71-L105) | 3363ea59d49f |
| Ascend/pytorch | [_fwk_file_parser.py · L100-L140](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/analysis/prof_parse/_fwk_file_parser.py#L100-L140) | 3363ea59d49f |
