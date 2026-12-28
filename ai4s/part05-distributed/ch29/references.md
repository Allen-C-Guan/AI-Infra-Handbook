# 第 29 章参考资料与适用条件

[返回正文](README.md)

判断一条邻域通信优化，需要分别查上层模型请求、谁生成坐标表、运行时发出了什么，以及对端最终的值。下面按问题记检索与核查处。

## 哪些数据要过缝

- [MeshGraphNets 论文](https://arxiv.org/abs/2010.03409)、[一致的分布式网格 GNN](https://arxiv.org/abs/2410.01657)、[带局部核的神经算子](https://arxiv.org/abs/2402.16845)用于定位有限邻域、图分区前后的等价要求。两层权重模型为本章合成原型，十点图不求力或材料性质。用 [MACE](https://arxiv.org/abs/2206.07697)说明带方向和几何输入时需要重审依赖。全域频率分量的迁移参考 [FNO](https://arxiv.org/abs/2010.08895)。
- 以 NVIDIA-NeMo/Automodel 的 c8c77e17 对照文档边界、左右依赖和同一源的多份贡献。更远的读者存在时可参见[变长回传的 index_add_](https://github.com/NVIDIA-NeMo/Automodel/blob/c8c77e17b52b8c02840272f7e61d6bdb4c866b19/nemo_automodel/components/distributed/blockdiag_cp/exchange.py#L317-L335)。这里只取源码作比较，没有训练语言模型。
- 关于单位，[热容与温差](https://openstax.org/books/university-physics-volume-2/pages/1-4-heat-transfer-specific-heat-and-calorimetry)解释同一热容量下的收支关系。八分之一、均匀容量、无外部通量、两个方向的补值是教学问题的输入。题中的温度不承担真实设备的热分析。

## 什么时候可以读写

- MPI 4.1 的[非阻塞语义](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node71.htm)、[标准正文](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf#page=86)、MPI 5.0 的[进度模型](https://www.mpi-forum.org/docs/mpi-5.0/mpi50-report.pdf#page=80)。[弗吉尼亚大学的相邻交换课堂](https://learning.rc.virginia.edu/courses/parallel-computing-introduction/distributed_mpi_halo_exchange/)用于比对实际边界和内部切片。[MPI 性能实践中的反例](https://mpi-performance-guidelines.github.io/unintended-sync.html)涵盖挂起风险与无意串行化。本章通过独占标记让错误请求失败，未故意让真实通信死锁或读写在途缓冲。
- [mpi4py 数组路径](https://mpi4py.readthedocs.io/en/stable/tutorial.html)结合 4.1.2 提交 1c40e596，MPICH 5.0.2 实际双进程和四进程。[PaRSEC 研究](https://netlib.org/utk/people/JackDongarra/PAPERS/icl-utk-1357-2020.pdf#page=3)是重复计算换延迟的背景。[NVIDIA 的 CUDA-aware MPI 工程示例](https://developer.nvidia.com/blog/benchmarking-cuda-aware-mpi/)作为不同存储与通信层的参照，不迁移其中的硬件时间。
- PETSc 3.26.2 的 [DMDACreate2d](https://petsc.org/release/manualpages/DMDA/DMDACreate2d/)、[数组访问的坐标次序](https://petsc.org/release/manualpages/DMDA/DMDAVecGetArray/)、[十字形约束](https://petsc.org/release/manualpages/DMDA/DMDA_STENCIL_STAR/)、[开始填充](https://petsc.org/release/manualpages/DM/DMGlobalToLocalBegin/)与[输入保护期](https://petsc.org/release/manualpages/Vec/VecScatterBegin/)。按[官方构建说明](https://petsc.org/release/install/install/)在工作区安装共享库。PyPI 源包 SHA-256 为 991dfb273ffa2c31d0730c5066ef1a733ffb6bd8c865474ca8bf107caf1d34ca，用 f2cblaslapack 3.8.0.q2。dagtol.c、da2.c、dm.c、vscat.c 与 4320f2ab 逐字节一致。库自检与本章四进程探针分别执行。映射覆盖与反向位置计数由实际程序给出。

## 框架入口与设备证据

- 对照 [PhysicsNeMo 的分片层说明](https://docs.nvidia.com/physicsnemo/latest/user-guide/domain_parallelism/implementing_new_layers_in_shard_tensor.html)以及[图捕获的社区问题](https://github.com/NVIDIA/physicsnemo/issues/1796)。后者提示了分派和编译环境的区别，不能据此概括所有版本。实际核对 2.2.2 源文件 halo.py 和 072465a1，Gloo 两进程只测 eager。a2a 被测的是等宽对称邻域，未让 p2p 绕过设备检查。编译分支仅查代码。
- [PyTorch 2.10 分布式接口](https://docs.pytorch.org/docs/2.10/distributed.html)对应 449b1768。Ascend/pytorch 对应 3363ea59，实装 torch_npu 2.10.0.post7。对两份 batch_isend_irecv 入口核对 SHA-256，再沿原始绑定和进程组源码查等待、分派和内存记录。引用 [HCCL 9.1.X 批量收发](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclBatchSendRecv.md)与 [NCCL 2.25.1 收发语义](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2251/user-guide/docs/usage/p2p.html)比较调用条件。实测使用本机 CANN 9.2.1，两或四张 Ascend950DT_9582。没有用一份软件文档推断另一设备的性能。未测 NVIDIA GPU 和多机。
- [自定义函数保存张量](https://docs.pytorch.org/docs/2.10/notes/extending.html)与[循环引用排查案例](https://pytorch.org/blog/understanding-gpu-memory-2/)用于定位初版诊断器反向持有输出。原数据保存在完整包 notes/before，正式计时关闭观察列表。新实验的内存读数为当前进程分配器报告的字节变化。
- 两次常规采集中有 hcom 区间，未取得可核的跨端子任务。显式周期的两份补采都有相应字节数，不能从中隔离采集周期和绑核各自的作用。补采的时间不替代无采集主表。`Ub_Write_Or_Read` 只作所见记录名，未推导物理链路内部的传输算法。

合上这些资料，仍应能按一条具体记录回答谁提供了这行、哪一代、谁读、谁把反馈送回。若证据只到接口声明，不能为后面的交付速度背书。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA-NeMo/Automodel | [exchange.py · L57-L87](https://github.com/NVIDIA-NeMo/Automodel/blob/c8c77e17b52b8c02840272f7e61d6bdb4c866b19/nemo_automodel/components/distributed/blockdiag_cp/exchange.py#L57-L87) | c8c77e17b52b |
| NVIDIA-NeMo/Automodel | [exchange.py · L109-L155](https://github.com/NVIDIA-NeMo/Automodel/blob/c8c77e17b52b8c02840272f7e61d6bdb4c866b19/nemo_automodel/components/distributed/blockdiag_cp/exchange.py#L109-L155) | c8c77e17b52b |
| mpi4py/mpi4py | [Comm.pyx · L447-L475](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Comm.pyx#L447-L475) | 1c40e59629fc |
| mpi4py/mpi4py | [Comm.pyx · L507-L540](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Comm.pyx#L507-L540) | 1c40e59629fc |
| mpi4py/mpi4py | [Request.pyx · L146-L161](https://github.com/mpi4py/mpi4py/blob/1c40e59629fc918d2c52f6f8d2cbcd4fa5cefb08/src/mpi4py/MPI.src/Request.pyx#L146-L161) | 1c40e59629fc |
| petsc/petsc | [da2.c · L518-L536](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/dm/impls/da/da2.c#L518-L536) | 4320f2abd212 |
| petsc/petsc | [da2.c · L598-L616](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/dm/impls/da/da2.c#L598-L616) | 4320f2abd212 |
| petsc/petsc | [dm.c · L2939-L2965](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/dm/interface/dm.c#L2939-L2965) | 4320f2abd212 |
| petsc/petsc | [dagtol.c · L7-L29](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/dm/impls/da/dagtol.c#L7-L29) | 4320f2abd212 |
| petsc/petsc | [vscat.c · L41-L75](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/vec/vec/utils/vscat.c#L41-L75) | 4320f2abd212 |
| petsc/petsc | [vscat.c · L90-L105](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/vec/vec/utils/vscat.c#L90-L105) | 4320f2abd212 |
| petsc/petsc | [dagtol.c · L31-L64](https://github.com/petsc/petsc/blob/4320f2abd212174302d14483d9ae302f92f2846d/src/dm/impls/da/dagtol.c#L31-L64) | 4320f2abd212 |
| NVIDIA/physicsnemo | [halo.py · L104-L133](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L104-L133) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L385-L417](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L385-L417) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L663-L718](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L663-L718) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L194-L228](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L194-L228) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L455-L475](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L455-L475) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L504-L535](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L504-L535) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L823-L847](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L823-L847) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L69-L101](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L69-L101) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L694-L716](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L694-L716) | 072465a1a568 |
| pytorch/pytorch | [_functional_collectives.py · L507-L548](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/_functional_collectives.py#L507-L548) | 449b17684101 |
| NVIDIA/physicsnemo | [halo.py · L93-L102](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L93-L102) | 072465a1a568 |
| NVIDIA/physicsnemo | [halo.py · L594-L616](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/domain_parallel/shard_utils/halo.py#L594-L616) | 072465a1a568 |
| pytorch/pytorch | [distributed_c10d.py · L504-L521](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L504-L521) | 449b17684101 |
| pytorch/pytorch | [distributed_c10d.py · L2815-L2857](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L2815-L2857) | 449b17684101 |
| Ascend/pytorch | [__init__.py · L44-L59](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/__init__.py#L44-L59) | 3363ea59d49f |
| Ascend/pytorch | [patch_manager.py · L210-L216](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/_init/patches/patch_manager.py#L210-L216) | 3363ea59d49f |
| Ascend/pytorch | [distributed_patches.py · L25-L34](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/_init/patches/distributed_patches.py#L25-L34) | 3363ea59d49f |
| Ascend/pytorch | [distributed_c10d.py · L87-L148](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/distributed/distributed_c10d.py#L87-L148) | 3363ea59d49f |
| Ascend/pytorch | [Init.cpp · L441-L448](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/Init.cpp#L441-L448) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5458-L5480](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5458-L5480) | 3363ea59d49f |
| Ascend/pytorch | [HcclOps.cpp · L70-L90](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/HcclOps.cpp#L70-L90) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5350-L5417](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5350-L5417) | 3363ea59d49f |
| Ascend/pytorch | [HcclCompile.h · L310-L320](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/HcclCompile.h#L310-L320) | 3363ea59d49f |
| pytorch/pytorch | [distributed_c10d.py · L2786-L2826](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L2786-L2826) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L4550-L4579](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4550-L4579) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L318-L331](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L318-L331) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L4719-L4748](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4719-L4748) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1216-L1227](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1216-L1227) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1127-L1143](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1127-L1143) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L1168-L1190](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L1168-L1190) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5350-L5375](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5350-L5375) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L5418-L5455](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5418-L5455) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L4614-L4623](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L4614-L4623) | 3363ea59d49f |
| NVIDIA-NeMo/Automodel | [exchange.py · L317-L335](https://github.com/NVIDIA-NeMo/Automodel/blob/c8c77e17b52b8c02840272f7e61d6bdb4c866b19/nemo_automodel/components/distributed/blockdiag_cp/exchange.py#L317-L335) | c8c77e17b52b |
