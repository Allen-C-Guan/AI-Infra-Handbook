# 第 18 章参考资料与适用条件

[返回正文](README.md)

本章依据 2026 年 12 月工作区的安装件与公开文档核对。正文按判断就近给出出处。在线文档会更新，优先以明确目标和本机实际编译为准。文中的教学算例、插图、程序和时延均为本章另行构造或测量。

## 从模型选片段

[MeshGraphNets](https://arxiv.org/abs/2010.03409) 解释网格中的消息与状态更新。本章保留编号、逐边权重和按目标求和，便于在不更改边数时改变热点。把单层的设备时延当成完整模拟速度会越过材料范围。[GE-SpMM](https://arxiv.org/abs/2007.03179) 与 [FeatGraph](https://arxiv.org/abs/2008.11359) 分别提供行内协作读取和稀疏、稠密维度联合安排的设计背景。这里只复现本书的两种分工。

## 分别核对两种架构

- 以 [CUDA 13.4.3 编程指南](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/writing-cuda-kernels.html)、[访存最佳实践](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)、[NVIDIA 的全局访问分析实例](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/) 和 [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) 交叉检查指令、请求和扇区。社区中[关于占用率测量的讨论](https://forums.developer.nvidia.com/t/how-is-occupancy-calculated-in-the-profiler/333558) 提醒把理论限制、实际活跃程度与吞吐拆开。数字以 [Hopper 指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) 及 [12.3 存档中的保留空间说明](https://docs.nvidia.com/cuda/archive/12.3.0/hopper-tuning-guide/index.html#unified-shared-memory-l1-texture-cache) 和随书两份编译输出为准。
- CUTLASS 固定 da5e086d 的高效 GEMM 说明、经典双缓冲循环和 SM90 TMA/GMMA 集体操作，按章节中的五处行号对照。GPU 程序为自写 CUDA，未调用 CUTLASS。13.4.92 工具链只编译链接，CUDA 端所有事件和时间仍需实测。
- [3510 架构](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.html) 用于查向量寄存器、UB 容量及预留、矩阵输入路径和同步。以 [DataCopyPad 搬入](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html)、[搬出](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_UBToGM.html)、[InitBuffer](https://asc.gitcode.com/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.html) 和 [流水双缓冲](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.html) 定位接口。正文引用的 asc-devkit 89708cdf 六份头文件与安装 CANN 9.2.1 对应文件逐字节一致。Compact 的适用范围与真实测试范围分开，本章仅执行 950DT。
- torch_npu 2.10.0.post7 的 graphs.py、experimental_config.py 和 Ascend/pytorch 3363ea59 的对应文件散列一致。Profiler 记录对应本机任务。Ascend/msprof cc4e07fc 的公开计算代码与安装件存在差异，只作为对读分支，不作二进制来源保证。硬件事件的字节权重、芯片总量与精确归因未由本次数据库对照确认。导出和数据库来自同一采集。PMU 仅用于分层诊断。

## 可复核的停止条件

只在纸上算出并发上限不给吞吐排序。仅加一的内核即使更快也不能作为聚合替代。实测未支持“长行导致现成实现同等放慢”的预测。没有把 repeated-index 输入上的一次观察泛化成完全无冲突。普通提交测得的内部补宽收益也因重放条件改变而反转。保留两份运行中的相反样本与构建说明，详见 实验手册。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/cutlass | [efficient_gemm.md · L16-L45](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/media/docs/cpp/efficient_gemm.md#L16-L45) | da5e086dab31 |
| NVIDIA/cutlass | [mma_pipelined.h · L243-L279](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/threadblock/mma_pipelined.h#L243-L279) | da5e086dab31 |
| NVIDIA/cutlass | [mma_pipelined.h · L316-L375](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/threadblock/mma_pipelined.h#L316-L375) | da5e086dab31 |
| NVIDIA/cutlass | [sm90_mma_tma_gmma_ss_warpspecialized.hpp · L370-L390](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L370-L390) | da5e086dab31 |
| NVIDIA/cutlass | [sm90_mma_tma_gmma_ss_warpspecialized.hpp · L482-L506](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L482-L506) | da5e086dab31 |
| NVIDIA/cutlass | [sm90_mma_tma_gmma_ss_warpspecialized.hpp · L539-L555](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp#L539-L555) | da5e086dab31 |
| cann/asc-devkit | [kernel_struct_data_copy.h · L187-L231](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_struct_data_copy.h#L187-L231) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_intf.h · L399-L428](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_operator_data_copy_intf.h#L399-L428) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_intf_impl.h · L1518-L1536](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_operator_data_copy_intf_impl.h#L1518-L1536) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_intf_impl.h · L1628-L1645](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_operator_data_copy_intf_impl.h#L1628-L1645) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_impl.h · L1144-L1169](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_data_copy_impl.h#L1144-L1169) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_operator_data_copy_impl.h · L1236-L1260](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_data_copy_impl.h#L1236-L1260) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_tpipe.h · L183-L200](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_tpipe.h#L183-L200) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_tpipe.h · L53-L82](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_tpipe.h#L53-L82) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_tpipe.h · L448-L461](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_tpipe.h#L448-L461) | 89708cdf4b65 |
| cann/asc-devkit | [kernel_tpipe_impl.h · L241-L279](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_tpipe_impl.h#L241-L279) | 89708cdf4b65 |
| Ascend/pytorch | [experimental_config.py · L54-L102](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/experimental_config.py#L54-L102) | 3363ea59d49f |
| Ascend/msprof | [profile_data_file_references.md · L469-L477](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/docs/zh/user_guide/profile_data_file_references.md#L469-L477) | cc4e07fc7235 |
| Ascend/msprof | [utils.py · L173-L180](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/analysis/common_func/utils.py#L173-L180) | cc4e07fc7235 |
| Ascend/msprof | [profile_data_file_references.md · L530-L540](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/docs/zh/user_guide/profile_data_file_references.md#L530-L540) | cc4e07fc7235 |
| Ascend/msprof | [calculate_ai_core_data.py · L334-L344](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/analysis/mscalculate/calculate_ai_core_data.py#L334-L344) | cc4e07fc7235 |
| Ascend/msprof | [constant.py · L31-L44](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/analysis/common_func/constant.py#L31-L44) | cc4e07fc7235 |
| Ascend/msprof | [profile_data_file_references.md · L613-L632](https://github.com/Ascend/msprof/blob/cc4e07fc723502bd7f5cc85b19cdfbedf637fcc5/docs/zh/user_guide/profile_data_file_references.md#L613-L632) | cc4e07fc7235 |
| Ascend/pytorch | [graphs.py · L591-L651](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L591-L651) | 3363ea59d49f |
| Ascend/pytorch | [graphs.py · L878-L927](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L878-L927) | 3363ea59d49f |
