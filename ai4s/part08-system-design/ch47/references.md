# 第 47 章参考资料与适用条件

[返回正文](README.md)

## 输入、签名与交付

从 [Earth2Studio 的工作项种子](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L216)、[Runner](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L102) 与 [Pipeline](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L109-L133) 分清成员身份、输出结构与跨项处理。另见 [NVIDIA 对执行层的介绍](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)。本题自己定义 PCG64 定位法和升降步规则，未宣称生成相同的业务预报。

[MACE 的局部求力](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/utils.py#L33-L52)、[PyTorch 的推理与求导模式](https://docs.pytorch.org/docs/2.10/notes/autograd.html)和 [torchdiffeq 的接受判定](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L322-L358)各影响一处实现。F 必须启用局部求导，G 可以拒绝，不能让调度器根据调用返回直接更新。这里的十六点网络、两对坐标与标量求解器均为本章独立的小程序。

## 运行时与图

第 47.6 节沿 [vLLM 的块分配](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L983-L1002)、[SGLang 的合批前检查](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L5032-L5074)与 [Triton 的关联标识](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L689-L743)对读。[Triton 组批手册](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)可帮助判断哪些已有能力值得先试。第 47.10 节沿 [vLLM Ascend 的图重放](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L255-L282)看运行模式、输入地址和更新次序。[社区对重放参数更新的提案](https://github.com/vllm-project/vllm-ascend/issues/13058)是问题线索，不能用提案推定本机已具备某种能力。

[torch.compile](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html)与[图重放入口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L634-L650)在本章是两条独立路径。[CUDA Graphs 的启动测量](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)只帮助拆分成本。[DLPack 关于流的约定](https://dmlc.github.io/dlpack/latest/python_spec.html)供迁移到跨框架消费时查阅。它主要说明 CUDA 和 ROCm 等流语义，本题在 torch_npu 内真实使用[事件记录与等待](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L260)，没有做 DLPack 跨框架传输。设备分配器数字沿[三个查询函数](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L503)读。

## 跨边界的故障

[工作线程和 Future](https://docs.python.org/3.12/library/concurrent.futures.html)、[Python sqlite3](https://docs.python.org/3.12/library/sqlite3.html)、[SQLite 的事务](https://www.sqlite.org/lang_transaction.html)和[提交点](https://www.sqlite.org/atomiccommit.html)分别用于检查取消、单写者和恢复。另读[事务发件箱](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html)与[重试的幂等语义](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)，区分重发与重复生效。外部求值是可复算纯函数和本机的独立接收表。没有把题里的两个本地线程包装为网络容灾试验。

[Prefect 的缓存](https://docs.prefect.io/v3/concepts/caching)与[失败重试](https://docs.prefect.io/v3/how-to-guides/workflows/retries)、[MLflow 运行追踪](https://www.mlflow.org/docs/latest/ml/tracking/)仅为上层工作流对接参考。本章所有时间来自本章程序，含主机 PyTorch 2.10.0 和 950DT 单卡。七轮是进程内重复，主判线看 471 和 472 两次重启，473 为独立副本。重新启动的额外策略研究各自复用一个进程，口径分开。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/earth2studio | [work.py · L189-L216](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L216) | afcd58c7bfc7 |
| ACEsuit/mace | [utils.py · L33-L52](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/utils.py#L33-L52) | e37c8583a8b1 |
| rtqichen/torchdiffeq | [rk_common.py · L322-L358](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L322-L358) | a88aac53cae7 |
| vllm-project/vllm | [scheduler.py · L802-L836](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L802-L836) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L877-L920](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L877-L920) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L983-L1002](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L983-L1002) | 07f8c676b254 |
| sgl-project/sglang | [scheduler.py · L4991-L5018](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L4991-L5018) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L5032-L5074](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L5032-L5074) | 4852556f65cd |
| triton-inference-server/core | [sequence_batch_scheduler.cc · L160-L173](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L160-L173) | 70b908ca74b2 |
| triton-inference-server/core | [sequence_batch_scheduler.cc · L298-L316](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L298-L316) | 70b908ca74b2 |
| triton-inference-server/core | [sequence_batch_scheduler.cc · L689-L743](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L689-L743) | 70b908ca74b2 |
| NVIDIA/earth2studio | [runner.py · L79-L102](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L102) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L109-L133](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L109-L133) | afcd58c7bfc7 |
| vllm-project/vllm-ascend | [ACL_Graph.md · L20-L42](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/docs/source/developer_guide/Design_Documents/ACL_Graph.md#L20-L42) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L149-L170](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L149-L170) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L255-L282](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L255-L282) | 5e3aa19c4f1e |
| Ascend/pytorch | [graphs.py · L634-L650](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L634-L650) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L240](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L240) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L28-L43](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L43) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L244-L260](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L244-L260) | 3363ea59d49f |
| Ascend/pytorch | [memory.py · L447-L503](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L447-L503) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L260](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L260) | 3363ea59d49f |
