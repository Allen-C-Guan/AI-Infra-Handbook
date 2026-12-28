# 第 2 章参考资料与适用条件

[返回正文](README.md)

## 从两类系统分别查到哪里

- 用 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)核对分块保存和共享的动机，[vLLM V1 团队博客](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)、[前缀缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)和[调度配置](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)建立语义。稳定版网页与本地环境不能代替固定代码，具体预算、命中和预留读提交 07f8c676。没有运行 vLLM 服务。对照 [Triton 的批处理器说明](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)，将等待组批的上限与端到端要求分开。
- 读取 [MeshGraphNets 论文](https://arxiv.org/abs/2010.03409)、[PyG 2.7.0 合批说明](https://pytorch-geometric.readthedocs.io/en/2.7.0/advanced/batching.html)、[内存展开说明](https://pytorch-geometric.readthedocs.io/en/latest/advanced/sparse_tensor.html)、[动态采样器 API](https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/loader.html)。[社区的动态组批讨论](https://github.com/pyg-team/pytorch_geometric/discussions/10466)只作改进线索。2.7.0 标签提交为 76ff9c2c，读者环境的 batch.py、collate.py、data.py、dynamic_batch_sampler.py 与该提交四份原件逐字节相同。本章实跑该版本的批编号与采样器。
- [LAMMPS 邻域说明](https://docs.lammps.org/Developer_par_neigh.html)用于辨认候选表与实际有效边。[FourCastNet](https://arxiv.org/abs/2202.11214)与[GenCast](https://arxiv.org/abs/2312.15796)帮助区分推进与生成。[DPM-Solver++ 论文](https://arxiv.org/abs/2211.01095)和 [JAX 循环接口](https://docs.jax.dev/en/latest/_autosummary/jax.lax.fori_loop.html)仅作背景，最后一步的返回分支按所查 GenCast 实现定位。使用教学去噪器对照路径，不预测实际设备任务数。
- [广播视图](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html)与上章的两张表相接。当前 npu-smi 返回 -8020。发布中保留主机准入与张量证据，设备容量指标仅给采集位置。图模型只用人工信号、通用张量和合成边表。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| vllm-project/vllm | [scheduler.py · L44-L73](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/config/scheduler.py#L44-L73) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L149-L165](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L149-L165) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L802-L837](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L802-L837) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L907-L925](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L907-L925) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L983-L1014](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L983-L1014) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1092-L1098](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1092-L1098) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1199-L1214](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1199-L1214) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_utils.py · L746-L776](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_utils.py#L746-L776) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_manager.py · L317-L356](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L317-L356) | 07f8c676b254 |
| google-deepmind/deepmind-research | [core_model.py · L35-L72](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L35-L72) | f5de0ede8430 |
| pyg-team/pytorch_geometric | [batch.py · L83-L110](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/batch.py#L83-L110) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L157-L176](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L157-L176) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [collate.py · L323-L333](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/collate.py#L323-L333) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [data.py · L649-L671](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/data.py#L649-L671) | 76ff9c2ce18c |
| pyg-team/pytorch_geometric | [batch.py · L118-L133](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/data/batch.py#L118-L133) | 76ff9c2ce18c |
| google-deepmind/graphcast | [grid_mesh_connectivity.py · L40-L87](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/grid_mesh_connectivity.py#L40-L87) | f2f2c5117d2f |
| google-deepmind/graphcast | [grid_mesh_connectivity.py · L89-L121](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/legacy/grid_mesh_connectivity.py#L89-L121) | f2f2c5117d2f |
| google-deepmind/graphcast | [dpm_solver_plus_plus_2s.py · L146-L187](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L146-L187) | f2f2c5117d2f |
| pyg-team/pytorch_geometric | [dynamic_batch_sampler.py · L66-L98](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/loader/dynamic_batch_sampler.py#L66-L98) | 76ff9c2ce18c |
| Ascend/pytorch | [memory.py · L376-L395](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L376-L395) | 3363ea59d49f |
| Ascend/pytorch | [memory.py · L447-L524](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L524) | 3363ea59d49f |
