# 第 39 章参考资料与适用条件

[返回正文](README.md)

行段与原始摘要锁定正文使用的实现。随书 upstream.json 还保留实际参与定点执行的三个文件摘要，版本为 NVIDIA Earth2Studio afcd58c7bfc7cd7397d16874af9c9b5464c61dc8。

## 轨迹与随机

从 WeatherNext [输入窗口的回填](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L114-L125)、[内部采样循环](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L146-L187)区分跨帧状态与内部进度。模拟量用两个分量和两项整数，未运行实际天气模型。对照[执行指南](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)与[执行约定草案](https://nvidia.github.io/earth2studio/1.0.0/specs/E2S-11_EXECUTION_CONTRACT_SPEC/)。[work.py](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L216) 整个单文件执行。[runner.py](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L327-L365) 取原函数配记录调用的替身，组首索引按源码提供。[pipeline.py](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L584) 使用实际分组函数和空的字段声明。进度文件按原程序写入和重开。能够重开工作项与能够复原任意中间帧是两个要求。

[NumPy 独立流](https://numpy.org/doc/1.26/reference/random/parallel.html)、[版本与兼容条件](https://numpy.org/doc/1.26/reference/random/compatibility.html)、[JAX 显式随机键](https://docs.jax.dev/en/latest/_autosummary/jax.random.fold_in.html)与 [PyTorch 生成器](https://docs.pytorch.org/docs/2.10/generated/torch.Generator.html)提供对照。实际执行 NumPy 1.26.4 和 CPU PyTorch 2.10，主机产生确定输入再交给设备。批次与数值路径另查 [Thinking Machines 工程分析](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)和 [vLLM 批次不变性文档](https://docs.vllm.ai/en/latest/features/batch_invariance/)。不能将这些工作与[调度参数](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)调小批量混成同一个保证。

## 跨流与内存

参考 [CUDA 异步执行指南](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)、[record_stream](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.record_stream.html) 和[使用事件自管跨流生存期的讨论](https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/)。实际设备只用昇腾。按 [torch_npu 的事件入口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L179-L236)、[头文件](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.h#L15-L61)、[实际记录与查询](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.cpp#L84-L149)和[分配器延后处理](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3241-L3270)查证。应用层在同一个活张量内改写，自行安排流依赖，未把观察归因于回收器。vLLM 释放路径只查源代码，没有实测在线吞吐。

## 退出与重启

本地事务见 [SQLite 事务](https://sqlite.org/lang_transaction.html)、[原子提交](https://sqlite.org/atomiccommit.html) 与 [Python 3.12 sqlite3](https://docs.python.org/3.12/library/sqlite3.html)，接收端问题参照[事务发件箱模式](https://microservices.io/patterns/data/transactional-outbox.html)。本地单机、两个独立 SQLite 文件，进程内仅一个写协调者，模拟接收端没有网络。注入用户进程退出，未验证断电、存储损坏、脑裂或跨站点确认。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/weathernext | [autoregressive.py · L114-L127](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L114-L127) | f2f2c5117d2f |
| google-deepmind/weathernext | [autoregressive.py · L175-L201](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L175-L201) | f2f2c5117d2f |
| pytorch/pytorch | [random.py · L10-L31](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/random.py#L10-L31) | 449b17684101 |
| NVIDIA/earth2studio | [work.py · L189-L215](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L215) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L327-L364](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L327-L364) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L586-L603](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L603) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L297-L309](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L297-L309) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L431-L454](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L431-L454) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L415-L430](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L415-L430) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L270-L285](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L270-L285) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L592-L607](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L592-L607) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L561-L584](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L584) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L484-L515](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L484-L515) | afcd58c7bfc7 |
| Ascend/pytorch | [streams.py · L179-L236](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L179-L236) | 3363ea59d49f |
| Ascend/pytorch | [NPUEvent.cpp · L84-L101](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.cpp#L84-L101) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L28-L41](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L41) | 3363ea59d49f |
| Ascend/pytorch | [NPUEvent.cpp · L115-L149](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.cpp#L115-L149) | 3363ea59d49f |
| Ascend/pytorch | [NPUEvent.cpp · L206-L222](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.cpp#L206-L222) | 3363ea59d49f |
| vllm-project/vllm | [kv_cache_manager.py · L712-L721](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L712-L721) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_coordinator.py · L385-L395](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_coordinator.py#L385-L395) | 07f8c676b254 |
| vllm-project/vllm | [single_type_kv_cache_manager.py · L743-L751](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/single_type_kv_cache_manager.py#L743-L751) | 07f8c676b254 |
| vllm-project/vllm | [block_pool.py · L833-L875](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/block_pool.py#L833-L875) | 07f8c676b254 |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1637-L1645](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1637-L1645) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L1551-L1565](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1551-L1565) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3195-L3217](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3195-L3217) | 3363ea59d49f |
| Ascend/pytorch | [NPUCachingAllocator.cpp · L3241-L3270](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L3241-L3270) | 3363ea59d49f |
| google-deepmind/weathernext | [autoregressive.py · L114-L125](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L114-L125) | f2f2c5117d2f |
| google-deepmind/weathernext | [dpm_solver_plus_plus_2s.py · L146-L187](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L146-L187) | f2f2c5117d2f |
| NVIDIA/earth2studio | [work.py · L189-L216](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L216) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L327-L365](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L327-L365) | afcd58c7bfc7 |
| Ascend/pytorch | [NPUEvent.h · L15-L61](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.h#L15-L61) | 3363ea59d49f |
| Ascend/pytorch | [NPUEvent.cpp · L84-L149](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUEvent.cpp#L84-L149) | 3363ea59d49f |
