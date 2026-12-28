# 第 38 章参考资料与适用条件

[返回正文](README.md)

文档、工程文章和讨论用来定位问题，编写时另查固定源码，实际执行的七个上游文件及摘要见 source.json。本章的图与小请求均为教学构造。

## 从语言服务借什么

[PagedAttention 论文](https://arxiv.org/abs/2309.06180)与 [vLLM 工程解读](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)帮助区分分页与调度。另读[前缀缓存说明](https://docs.vllm.ai/en/v0.15.1/design/prefix_caching/)和[调度参数](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)。提交 07f8c676 的 [Request](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/request.py#L360-L364)、[块标识](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_utils.py#L746-L776)、[返回裁剪](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L3279-L3305)与[停止判定](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/utils.py#L98-L139)参与定点试验。没有直接启动完整调度器，边界后的四位置对齐为简化算例。

[SGLang 论文](https://arxiv.org/abs/2312.07104)与[团队对多类缓存的讨论](https://www.sglang.io/blog/unified-radix-cache)提示不同实现管理的状态未必相同。[暂停后的释放问题报告](https://github.com/sgl-project/sglang/issues/33783)用来提出区分引用、可逐出和物理释放的问题，未在课堂重现该报告。这里固定 4852556f 的[普通 RadixCache](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L361-L385)，方法级实验覆盖键、命名空间、路径和引用，未运行替换策略和异步释放。

## 从科学运行时借什么

[Earth2Studio 指南](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)用以定位 afcd58c7 的[分组与单元](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L270-L285)、[执行与进度](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L358-L419)和[预报 Runner](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L620)。前两个文件参与试验。另查 [ProgressStore 对跨版本跳过的提醒](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L389-L412)，成员和时效相同不能单独证明模型版本相同。

[GenCast 论文](https://arxiv.org/abs/2312.15796)、[MeshGraphNet 教程](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html)、[MACE 求导拆分的社区提案](https://github.com/ACEsuit/mace/issues/1563)作为背景。实际判断分别取自正文所引采样循环、处理器和求导函数。提案不等于当前代码。torchdiffeq 的条件与测试回放分开，后者只演示拒步后保留什么。

## 昇腾调试边界

[PyTorch 2.10 推理模式](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad_mode.inference_mode.html)与[自动微分说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html)对照 Python 与 c10 守卫。再以 [vLLM-Ascend 图模式说明](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html)定位固定 [ACL Graph 约束](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/docs/source/developer_guide/Design_Documents/ACL_Graph.md#L67-L102)及[执行分支](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L264-L299)。概括性的同步说明须和代码中的模式、设备开关、草稿路径合读。实测使用 torch_npu 3363ea59 的 NPUGraph，未把完整注意力后端的行为或速度归给小例。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| vllm-project/vllm | [core.py · L699-L729](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/engine/core.py#L699-L729) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L802-L844](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L802-L844) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1355-L1377](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1355-L1377) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1638-L1657](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1638-L1657) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_manager.py · L430-L478](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L430-L478) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L1778-L1791](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L1778-L1791) | 07f8c676b254 |
| vllm-project/vllm | [request.py · L360-L385](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/request.py#L360-L385) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_manager.py · L317-L360](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L317-L360) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L2093-L2118](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L2093-L2118) | 07f8c676b254 |
| vllm-project/vllm | [scheduler.py · L3279-L3305](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/scheduler.py#L3279-L3305) | 07f8c676b254 |
| vllm-project/vllm | [utils.py · L98-L119](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/utils.py#L98-L119) | 07f8c676b254 |
| sgl-project/sglang | [scheduler.py · L2458-L2482](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L2458-L2482) | 4852556f65cd |
| sgl-project/sglang | [scheduler.py · L5080-L5124](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/managers/scheduler.py#L5080-L5124) | 4852556f65cd |
| vllm-project/vllm | [kv_cache_utils.py · L746-L776](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_utils.py#L746-L776) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_utils.py · L692-L714](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_utils.py#L692-L714) | 07f8c676b254 |
| sgl-project/sglang | [radix_cache.py · L223-L279](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L223-L279) | 4852556f65cd |
| sgl-project/sglang | [radix_cache.py · L285-L313](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L285-L313) | 4852556f65cd |
| sgl-project/sglang | [radix_cache.py · L672-L707](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L672-L707) | 4852556f65cd |
| sgl-project/sglang | [radix_cache.py · L880-L893](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L880-L893) | 4852556f65cd |
| google-deepmind/graphcast | [dpm_solver_plus_plus_2s.py · L157-L187](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/weathernext1_gen/dpm_solver_plus_plus_2s.py#L157-L187) | f2f2c5117d2f |
| NVIDIA/physicsnemo | [meshgraphnet.py · L250-L272](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/meshgraphnet/meshgraphnet.py#L250-L272) | 072465a1a568 |
| NVIDIA/physicsnemo | [meshgraphnet.py · L461-L486](https://github.com/NVIDIA/physicsnemo/blob/072465a1a56817f180f64dee8a4069a1612b2d9e/physicsnemo/models/meshgraphnet/meshgraphnet.py#L461-L486) | 072465a1a568 |
| ACEsuit/mace | [utils.py · L33-L49](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/utils.py#L33-L49) | e37c8583a8b1 |
| pytorch/pytorch | [grad_mode.py · L135-L142](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/grad_mode.py#L135-L142) | 449b17684101 |
| pytorch/pytorch | [grad_mode.py · L289-L296](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/grad_mode.py#L289-L296) | 449b17684101 |
| pytorch/pytorch | [InferenceMode.h · L54-L84](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/c10/core/InferenceMode.h#L54-L84) | 449b17684101 |
| NVIDIA/earth2studio | [work.py · L60-L141](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L60-L141) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L79-L134](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L79-L134) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [runner.py · L586-L620](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L620) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L365-L392](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L365-L392) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L420-L462](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L420-L462) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L358-L363](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L358-L363) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L393-L419](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L393-L419) | afcd58c7bfc7 |
| rtqichen/torchdiffeq | [rk_common.py · L320-L359](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L320-L359) | a88aac53cae7 |
| vllm-project/vllm-ascend | [ACL_Graph.md · L20-L49](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/docs/source/developer_guide/Design_Documents/ACL_Graph.md#L20-L49) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L149-L181](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L149-L181) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L255-L283](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L255-L283) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L285-L299](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L285-L299) | 5e3aa19c4f1e |
| Ascend/pytorch | [graphs.py · L899-L916](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L899-L916) | 3363ea59d49f |
| Ascend/pytorch | [graphs.py · L638-L641](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/graphs.py#L638-L641) | 3363ea59d49f |
| vllm-project/vllm | [request.py · L360-L364](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/request.py#L360-L364) | 07f8c676b254 |
| vllm-project/vllm | [utils.py · L98-L139](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/sched/utils.py#L98-L139) | 07f8c676b254 |
| sgl-project/sglang | [radix_cache.py · L361-L385](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L361-L385) | 4852556f65cd |
| NVIDIA/earth2studio | [work.py · L270-L285](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L270-L285) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [pipeline.py · L358-L419](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L358-L419) | afcd58c7bfc7 |
| NVIDIA/earth2studio | [work.py · L389-L412](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L389-L412) | afcd58c7bfc7 |
| vllm-project/vllm-ascend | [ACL_Graph.md · L67-L102](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/docs/source/developer_guide/Design_Documents/ACL_Graph.md#L67-L102) | 5e3aa19c4f1e |
| vllm-project/vllm-ascend | [acl_graph.py · L264-L299](https://github.com/vllm-project/vllm-ascend/blob/5e3aa19c4f1e22aed3fb06e0d6243988d7a33d1b/vllm_ascend/compilation/acl_graph.py#L264-L299) | 5e3aa19c4f1e |
