# 第 28 章参考资料与适用条件

[返回正文](README.md)

本章要分清三个问题。原始程序在什么图上运算，一个候选切口会让每端持有什么，在当前硬件上哪一个请求先交付。论文、结构程序、双进程实测分别提供证据。

## 一轮预报的三段工作

- [原始研究](https://arxiv.org/abs/2212.12794) 和 [Google DeepMind 工程介绍](https://deepmind.google/blog/graphcast-ai-model-for-faster-and-more-accurate-global-weather-forecasting/)帮助定位网格尺度、模型数据流。原论文连同补充材料的第 52、54、56 页分别核对三类有向边规模、十六层处理器、隐藏宽度及解码特例。正文单独保留 1,618,746，不用新版本构图覆盖文献。
- 在 google-deepmind/weathernext 固定提交 f2f2c511 的 legacy 模块复建关系，格点坐标按模型入口转 FP32。查询取 [SciPy 的直线距离邻域](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html)与[Trimesh 的曲面最近点](https://trimesh.org/trimesh.proximity.html)。cKDTree 的第二次计数检查列表展开，没有换另一套空间搜索算法。半径差与改变坐标精度分开。相差 75 条的确切历史成因未知。
- [MACE](https://arxiv.org/abs/2206.07697)、[NequIP](https://arxiv.org/abs/2101.03164)用于讨论位置、邻接与方向相关的边计算能否共享。本章六个移动位置仅作框架数据与索引示例，不承担材料模拟任务。

## 分区器与执行接口

- PyG 2.7.0 的 [分布式使用说明](https://pytorch-geometric.readthedocs.io/en/2.7.0/tutorial/distributed_pyg.html) 与 [ClusterData](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.loader.ClusterData.html) 对照 76ff9c2c。ClusterData 与 Partitioner 的实际文件与此提交字节相同。在独立目录载入 [PyG 公开二进制](https://data.pyg.org/whl/torch-2.10.0+cpu.html)，前后端口各自实测。关于只在子图学习的区别可参照 [Cluster-GCN](https://arxiv.org/abs/1905.07953)。
- [METIS 手册](https://raw.githubusercontent.com/KarypisLab/METIS/master/manual/manual.pdf#page=24)给出切边与通信量的不同目标。[PyMetis 对多列的社区讨论](https://github.com/inducer/pymetis/issues/45)是调查线索，实际用的是 [2025.2.2](https://pypi.org/project/pymetis/2025.2.2/) 的源包。PyPI 源包 SHA-256 为 `79c6d56c30c6f3df7cc755617cbadcfc252a175ce4e5a59982edad0f1ab71c99`。本机编译，核对封装 C++ 与 b983c3bc 标签对应提交，正文见固定行号。适配器只针对已核 ABI，先做单列等价，再试三列。没有把三个阶段的和当作唯一评价依据。
- [Zoltan 里关于 ParMETIS 的方法比较](https://ftp.mcs.anl.gov/pub/pdetools/nightlylogs/xsdk/xsdk-configuration-tester/packages/trilinos/packages/zoltan/doc/Zoltan_html/ug_html/ug_alg_parmetis.html)提示重分区时要给搬迁代价单独计价。正文实际运行的动态对照是本章自己的两端状态交换。没有声称执行了 ParMETIS。
- [NVIDIA 的图分区示例](https://docs.nvidia.com/physicsnemo/26.11/physicsnemo/examples/cfd/swe_distributed_gnn/README.html)描述按目标分配入边和远端源去重。[领域并行接口](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/physicsnemo.domain_parallel.html)描述的是分片。另在 2.2.2 的 GraphCastNet 真实探针中核对 PyG 构造限制，模型文件与 072465a1 相同。三条证据不能相互替代。第 27 章已经实际测试底层交换与求导，不能推演成完整模型已经支持分布式执行。

## 明确完成时刻

[PyTorch 通信说明](https://docs.pytorch.org/docs/2.10/distributed.html)对照 449b1768 的 all_to_all_single。Ascend/pytorch 固定 3363ea59，HCCL 转换由首维长度到元素数再到前缀偏移。真实记录为 CPU Gloo 与同机两张 950DT。主机调用、设备事件、无采集时钟、分段插入等待分别保留。相同编号的反向参考由全局公式独立构造。比较跨界一致性的研究背景可参见[分布式网格图学习](https://arxiv.org/abs/2410.01657)。

两套运行只支持当前合成任务、环境与交付条件下的结论。没有以 CPU 速度估算 GPU/NPU 性能，没有把 16 层结构访问数当作 16 次等价的通信。真实迁移以上游原分区提供输入、最后交还同一分区为边界，换掉这项条件就需要重跑。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/weathernext | [graphcast.py · L304-L326](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L304-L326) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L550-L603](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L550-L603) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L200-L235](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L200-L235) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L243-L262](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L243-L262) | f2f2c5117d2f |
| google-deepmind/weathernext | [deep_typed_graph_net.py · L290-L306](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/deep_typed_graph_net.py#L290-L306) | f2f2c5117d2f |
| google-deepmind/weathernext | [deep_typed_graph_net.py · L273-L288](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/deep_typed_graph_net.py#L273-L288) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L396-L406](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L396-L406) | f2f2c5117d2f |
| google-deepmind/weathernext | [icosahedral_mesh.py · L98-L134](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/icosahedral_mesh.py#L98-L134) | f2f2c5117d2f |
| google-deepmind/weathernext | [icosahedral_mesh.py · L324-L361](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/icosahedral_mesh.py#L324-L361) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L460-L466](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L460-L466) | f2f2c5117d2f |
| google-deepmind/weathernext | [icosahedral_mesh.py · L366-L389](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/icosahedral_mesh.py#L366-L389) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L264-L267](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L264-L267) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L733-L737](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L733-L737) | f2f2c5117d2f |
| google-deepmind/weathernext | [grid_mesh_connectivity.py · L40-L86](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/grid_mesh_connectivity.py#L40-L86) | f2f2c5117d2f |
| google-deepmind/weathernext | [grid_mesh_connectivity.py · L89-L134](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/grid_mesh_connectivity.py#L89-L134) | f2f2c5117d2f |
| google-deepmind/weathernext | [graphcast.py · L499-L512](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_graph/graphcast.py#L499-L512) | f2f2c5117d2f |
| pyg-team/pytorch_geometric | [partition.py · L121-L149](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/distributed/partition.py#L121-L149) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [cluster.py · L98-L135](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/cluster.py#L98-L135) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [cluster.py · L137-L165](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/cluster.py#L137-L165) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [cluster.py · L187-L227](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/cluster.py#L187-L227) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [partition.py · L273-L321](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/distributed/partition.py#L273-L321) | 76ff9c2ce18c |
| NVIDIA/physicsnemo | [README.md · L147-L165](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/examples/cfd/swe_distributed_gnn/README.md#L147-L165) | 072465a1a568 |
| NVIDIA/physicsnemo | [graph_cast_net.py · L266-L301](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/graphcast/graph_cast_net.py#L266-L301) | 072465a1a568 |
| NVIDIA/physicsnemo | [graph_cast_processor.py · L99-L108](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/graphcast/graph_cast_processor.py#L99-L108) | 072465a1a568 |
| inducer/pymetis | [wrapper.cpp · L364-L399](https://github.com/inducer/pymetis/blob/b983c3bc0a9427a8ad9d296aee06b5b89f4705fc/src/wrapper/wrapper.cpp#L364-L399) | b983c3bc0a94 |
| inducer/pymetis | [metis.h · L185-L195](https://github.com/inducer/pymetis/blob/b983c3bc0a9427a8ad9d296aee06b5b89f4705fc/src/metis/include/metis.h#L185-L195) | b983c3bc0a94 |
| inducer/pymetis | [kmetis.c · L37-L54](https://github.com/inducer/pymetis/blob/b983c3bc0a9427a8ad9d296aee06b5b89f4705fc/src/metis/libmetis/kmetis.c#L37-L54) | b983c3bc0a94 |
| inducer/pymetis | [options.c · L107-L119](https://github.com/inducer/pymetis/blob/b983c3bc0a9427a8ad9d296aee06b5b89f4705fc/src/metis/libmetis/options.c#L107-L119) | b983c3bc0a94 |
| inducer/pymetis | [macros.h · L32-L38](https://github.com/inducer/pymetis/blob/b983c3bc0a9427a8ad9d296aee06b5b89f4705fc/src/metis/libmetis/macros.h#L32-L38) | b983c3bc0a94 |
| pytorch/pytorch | [distributed_c10d.py · L4633-L4662](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L4633-L4662) | 449b17684101 |
| pytorch/pytorch | [distributed_c10d.py · L4757-L4777](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/distributed_c10d.py#L4757-L4777) | 449b17684101 |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7472-L7512](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7472-L7512) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7577-L7619](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7577-L7619) | 3363ea59d49f |
| Ascend/pytorch | [ProcessGroupHCCL.cpp · L7621-L7661](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L7621-L7661) | 3363ea59d49f |
