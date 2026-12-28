# 第 43 章参考资料与适用条件

[返回正文](README.md)

固定源码保留提交、文件摘要和行段摘要。主机和单卡实验只执行本章的合成负载，框架源码另作范围有限的分支测试。正文给读者的接口基于本章原型，不能视作现有系统对外提供的统一协议。

## 批次身份与取消

从 [Orca 的迭代调度](https://www.usenix.org/conference/osdi22/presentation/yu)、[vLLM 引擎组成](https://docs.vllm.ai/en/latest/design/arch_overview/)、[Triton 组批](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)和[解耦响应](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html)了解可用的工作单位与响应边界。vLLM 固定 07f8c676，SGLang 固定 4852556f。对照正文的 token 预算、KV 命中与释放、选批和 Radix 锁，重点追 [vLLM 返回旧调度描述](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L822-L860) 与 [SGLang 结果和名单一起入队](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2525-L2553)。

方法探针只提取完整性锁定的两个 Python 文件里三个指定函数的语法树，省去装饰器，提供替身。vLLM 限为非池化、无候选延迟的双深度队列，采样调用返回批标签。SGLang 固定分支条件，返回可浅复制的列表，屏障只记录调用。可从记录推出控制先后，不能由此推论线上并发性能、请求是否真的被送达或设备等待耗时。

## 科学成员承诺

[NVIDIA Earth2Studio 执行说明](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)和[执行规范草案](https://nvidia.github.io/earth2studio/1.0.0/specs/E2S-11_EXECUTION_CONTRACT_SPEC/)提供术语。代码按 afcd58c7 查证，尤其注意[分组条件](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L583)与[工作项进度](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L389-L454)。第 39 章的种子回忆取当章 lab/upstream.json 的 spy，使用相同固定源码、最小模型与扰动替身。它独立于本章的 PCG64 程序。两种方法的种子值不应直接相互比较。本章不评定预报质量与真实模型的可拆分程度。

## 图与事件

参阅 [NVIDIA 图更新与发起](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)、[动态参数技术文章](https://developer.nvidia.com/blog/constructing-cuda-graphs-with-dynamic-parameters/)、[PyTorch 2.10 CUDA 语义](https://docs.pytorch.org/docs/2.10/notes/cuda.html)、[vLLM Ascend 的配置说明](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html)，以固定 5e3aa19c 的[平台包装器](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L149-L181)和 3363ea59 的[事件接口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L258)限定实现。另查[异步调度和旁流的一则社区报告](https://github.com/vllm-project/vllm-ascend/issues/18754)，只作为设计交错时序试验的线索，没有复现该报告或判断当前版本是否仍有该现象。

图后端仅执行 torch_npu 的双字段 FP32 图，未运行完整 vLLM 调用栈，也没有 CUDA 对比设备数据。Profiler 与主时钟分离。复核 [PyTorch 求导调用](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad.html)和[推理模式范围](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad_mode.inference_mode.html)，真实执行的导数限于当前位置。

## 提交和恢复

查 [SQLite 原子性](https://sqlite.org/atomiccommit.html)、[事务](https://www.sqlite.org/lang_transaction.html)、[Python 上下文管理器](https://docs.python.org/3.12/library/sqlite3.html#how-to-use-the-connection-context-manager)、[事务发件箱的动机](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html)和[重发的后果](https://microservices.io/patterns/data/transactional-outbox.html)。运行库版本见配置。只检验同机两个数据库、同一时刻一个协调者和已退出旧进程后的恢复。进程退出、断电和分布式接管的证据不能通用。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| vllm-project/vllm | [scheduler.py · L802-L834](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L802-L834) | 07f8c676b254 |
| vllm-project/vllm | [core.py · L761-L831](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L761-L831) | 07f8c676b254 |
| vllm-project/vllm | [core.py · L838-L860](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L838-L860) | 07f8c676b254 |
| vllm-project/vllm | [core.py · L892-L900](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L892-L900) | 07f8c676b254 |
| sgl-project/sglang | [scheduler.py · L4991-L5018](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L4991-L5018) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L2489-L2554](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2489-L2554) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L2555-L2579](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2555-L2579) | 4852556f65cd |
| sgl-project/sglang | [schedule_batch.py · L1999-L2021](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/schedule_batch.py#L1999-L2021) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L2429-L2446](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2429-L2446) | 4852556f65cd |
| NVIDIA/earth2studio | [runner.py · L79-L141](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L141) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L189-L216](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L216) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L327-L352](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L327-L352) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L586-L618](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L618) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L297-L309](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L297-L309) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L561-L603](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L603) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L270-L305](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L270-L305) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L389-L454](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L389-L454) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L368-L418](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L368-L418) | afcd58c7bfc7 |
| vllm-project/vllm | [kv_cache_manager.py · L317-L357](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L317-L357) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_manager.py · L712-L721](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L712-L721) | 07f8c676b254 |
| sgl-project/sglang | [radix_cache.py · L672-L706](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L672-L706) | 4852556f65cd |
| vllm-project/vllm-ascend | [ACL_Graph.md · L1-L30](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/docs/source/developer_guide/Design_Documents/ACL_Graph.md#L1-L30) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L149-L181](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L149-L181) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L256-L283](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L256-L283) | 5e3aa19c4f1e |
| Ascend/pytorch | [graphs.py · L899-L930](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L899-L930) | 3363ea59d49f |
| Ascend/pytorch | [graphs.py · L627-L654](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L627-L654) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L28-L55](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L55) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L236](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L236) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L249-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L249-L258) | 3363ea59d49f |
| vllm-project/vllm | [core.py · L822-L860](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L822-L860) | 07f8c676b254 |
| sgl-project/sglang | [scheduler.py · L2525-L2553](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2525-L2553) | 4852556f65cd |
| NVIDIA/earth2studio | [pipeline.py · L561-L583](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L583) | afcd58c7bfc7 |
| Ascend/pytorch | [streams.py · L209-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L258) | 3363ea59d49f |
