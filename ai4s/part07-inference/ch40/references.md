# 第 40 章参考资料与适用条件

[返回正文](README.md)

固定行段及摘要对应正文逐段引用。模型和用户均为合成工作。公开源码帮助定位责任，未用任一上游服务的产品名称给课堂时延背书。

## 可重选的边界

[Orca 论文](https://www.usenix.org/conference/osdi22/presentation/yu)讨论迭代调度与选择性组批。[VTC 论文](https://www.usenix.org/conference/osdi24/presentation/sheng)讨论客户、服务成本与公平。[DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671)提供另一种动态拆分和调度视角。课堂按等待阈值和剩余工作排序，不能沿用这些系统的理论界限或速度。

[vLLM 参数页](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)和 [V1 逐轮实现](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L914-L926)用于追两个入口预算。SGLang 按 [filter_batch](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/schedule_batch.py#L1839-L1896) 与 [merge_batch](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/schedule_batch.py#L1932-L1955)检查保留索引、主机副本和可失效的派生字段。未把两者内部条件等同于教学策略。

## 服务端入口与科学应用

[NVIDIA 部署工程文章](https://developer.nvidia.com/blog/fast-and-scalable-ai-model-deployment-with-nvidia-triton-inference-server)、[动态与序列批处理](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)、[非等长输入](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/ragged_batching.html)与 Triton Inference Server core 的 r25.08 固定提交对照。直接核对[重排迭代请求的函数](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_utils.cc#L32-L56)与[序列调度器注册入口](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L710-L725)。后端能否交回未完工作需要额外确认。

[Earth2Studio 执行指南](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)、[成员种子](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L215)、[Runner 协议](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L134)与流水线清单说明为什么不能默认重排任一工作项。真实采样循环仅说明一个时效内部还可能有多次求值，课堂选择一和三作为实验变量。

## 编译器与本机观察

[PyTorch 动态形状说明](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html)与 [Dynamo 核心概念](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html)只用来查机制。计数使用 PyTorch 2.10.0 的[后端交接](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/output_graph.py#L2366-L2418)。设备实测为即时张量执行、指定矩形与两档到达表。没有统计生产模型的实际编译费用。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| vllm-project/vllm | [scheduler.py · L48-L77](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/config/scheduler.py#L48-L77) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L802-L841](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L802-L841) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1854-L1865](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1854-L1865) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L2048-L2077](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L2048-L2077) | 07f8c676b254 |
| sgl-project/sglang | [scheduler.py · L5032-L5079](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L5032-L5079) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L5080-L5119](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L5080-L5119) | 4852556f65cd |
| sgl-project/sglang | [schedule_batch.py · L1839-L1896](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/schedule_batch.py#L1839-L1896) | 4852556f65cd |
| triton-inference-server/core | [dynamic_batch_scheduler.cc · L536-L576](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/dynamic_batch_scheduler.cc#L536-L576) | 70b908ca74b2 |
| triton-inference-server/core | [dynamic_batch_scheduler.cc · L585-L623](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/dynamic_batch_scheduler.cc#L585-L623) | 70b908ca74b2 |
| triton-inference-server/core | [sequence_batch_scheduler.cc · L118-L133](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L118-L133) | 70b908ca74b2 |
| triton-inference-server/core | [sequence_utils.cc · L32-L56](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_utils.cc#L32-L56) | 70b908ca74b2 |
| NVIDIA/earth2studio | [pipeline.py · L526-L541](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L526-L541) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L586-L620](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L620) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L561-L583](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L561-L583) | afcd58c7bfc7 |
| triton-inference-server/core | [scheduler_utils.cc · L75-L130](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/scheduler_utils.cc#L75-L130) | 70b908ca74b2 |
| google-deepmind/weathernext | [gencast.py · L84-L118](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/gencast.py#L84-L118) | f2f2c5117d2f |
| google-deepmind/weathernext | [dpm_solver_plus_plus_2s.py · L146-L187](https://github.com/google-deepmind/weathernext/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L146-L187) | f2f2c5117d2f |
| pytorch/pytorch | [output_graph.py · L2366-L2418](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/output_graph.py#L2366-L2418) | 449b17684101 |
| vllm-project/vllm | [scheduler.py · L914-L926](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L914-L926) | 07f8c676b254 |
| sgl-project/sglang | [schedule_batch.py · L1932-L1955](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/schedule_batch.py#L1932-L1955) | 4852556f65cd |
| triton-inference-server/core | [sequence_batch_scheduler.cc · L710-L725](https://github.com/triton-inference-server/core/blob/70b908ca74b27407ae7c33b26ef26401d50aa871/src/sequence_batch_scheduler/sequence_batch_scheduler.cc#L710-L725) | 70b908ca74b2 |
| NVIDIA/earth2studio | [work.py · L189-L215](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L215) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L79-L134](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L134) | afcd58c7bfc7 |
