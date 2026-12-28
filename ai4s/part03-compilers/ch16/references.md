# 第 16 章参考资料与适用条件

[返回正文](README.md)

本章把软件版本、接口的承诺、观察到的实现和采用建议分开。逐行链接在正文中，版本索引 保存公开仓库、提交、行范围、文件 SHA-256 和按 LF 拼接的选段摘要。所有随书数据均为本章的确定性小张量试验，无需下载模型权重。以下资料按读者要解决的问题编排。

## 哪种负载值得拿来测

[MeshGraphNets 原文](https://arxiv.org/abs/2010.03409) 及正文所链的处理器源码给出按接收者聚合的实例。实际模型有编码、边更新、节点更新和多步预测。旧表旁路、各行条数与四槽对照是为检查编译路径另设的条件。[FNO 论文](https://arxiv.org/abs/2010.08895) 提供频域层的迁移背景。频谱长度歧义只依赖实变换接口，练习只检查往返。

## 要查哪个框架阶段

- [PyTorch FX 文档](https://docs.pytorch.org/docs/2.10/fx.html) 对照解释器怎样访问节点。本文在运行中同时截取原始 GraphModule 和进入不同后端转换的节点。两个编译器都能消费 FX，并不意味着都收到了同一套 ATen 重载。
- [Inductor CPU 调试实录](https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html) 给出查阅生成图、调度与代码的顺序。正文 PT7、PT16 等使用提交 449b1768，函数执行另查路径事件。`paths` 的行号取自代码对象起始行，定位时注意装饰器。名为 cpp_fused 的入口与调度组分开计。
- [PyTorch 工程团队的生成推理案例](https://pytorch.org/blog/accelerating-generative-ai-2/) 讨论主机侧开销。这里只借用先定位等待的方法，案例的 GPU 吞吐和优化幅度没有作为项目目标。

## 怎样看待一次 JAX 调用

- [scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)、[分片接口](https://docs.jax.dev/en/latest/jax.sharding.html)、[阶段化接口](https://docs.jax.dev/en/latest/aot.html) 和 [StableHLO 规范](https://openxla.org/stablehlo/spec) 分别核对循环的携带量、轴、观察位置与操作语义。网页随发行而变，实机使用 jax 和 jaxlib 0.5.3。正文对照 c8032a99 的 loops.py、stages.py、named_sharding.py 等。
- [GSPMD 研究](https://arxiv.org/abs/2105.04663) 说明全局表示交给分区器的基本思路，不能由论文推算当前可执行程序 的通信次数。用 [XLA 操作语义](https://openxla.org/xla/operation_semantics) 对照真实的源与目标对。[scan 与 shard_map 的讨论](https://github.com/jax-ml/jax/discussions/20831) 适合思考手动划分边界和自动插入通信的区别。本文用 NamedSharding，没有手写通信。
- [scan 执行成本讨论](https://github.com/jax-ml/jax/discussions/15222) 和 [GPU 发射问题](https://github.com/jax-ml/jax/discussions/22611) 帮助提出几个竞争解释。单 CPU、逻辑 CPU、真实 GPU 的执行粒度各异。阅读 [GPU 后端](https://openxla.org/xla/gpu_architecture) 和 [执行动作的形成](https://openxla.org/xla/hlo_to_thunks) 只用于制定复查步骤。
- [基准方法](https://docs.jax.dev/en/latest/benchmarking.html)、[异步分派](https://docs.jax.dev/en/latest/async_dispatch.html)、[分析窗口](https://docs.jax.dev/en/latest/profiling.html) 解释为何要区分入队与就绪。事件采集和单独计时用不同进程。读 [内存报告](https://docs.jax.dev/en/latest/201/memory-spaces.html) 与 [XLA 别名](https://openxla.org/xla/aliasing) 时要保留 argument、output、temp 和 alias 四栏。不可从估算表恢复实际峰值时间。

## 哪一份代码真正进了昇腾进程

[独立 TorchAir 仓库](https://github.com/Ascend/torchair) 的 e1118e8b 用作历史定位。torch_npu 2.10.0.post7 报告扩展提交 3363ea59。正文安装匹配版本是 GitCode 05552ce1，由 第一份直接采集 中的文件哈希逐项核对。范围为 npu_fx_compiler、fx2ge_converter 以及 aten 下的 index_add、index_select 和 roll。GE 的 Roll 描述见同一提交的生成文件，能否构建与执行另用实卡验证。

[图导出开关](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0011.html) 与 [阶段过滤](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0012.html) 引用 8.5.0 文档，安装元数据为 Ascend-cann-toolkit 9.2.1，内版本 V100R001C12SPC002B201，Linux aarch64。阶段名、图边和任务均由安装环境实际获取。每组图使用独立进程内相同用例核对阶段。性能结论只针对单卡同步的小程序。没有测 CUDA、跨卡链路或科学模型端到端吞吐。

读完若只能记住一个复查顺序，先找声明如何约束结果，再找当前安装版本如何实现，最后到同一次工作对应的执行与数值记录里验证。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/deepmind-research | [core_model.py · L39-L56](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L39-L56) | f5de0ede8430 |
| pytorch/pytorch | [decompositions.py · L2812-L2863](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_decomp/decompositions.py#L2812-L2863) | 449b17684101 |
| pytorch/pytorch | [graph.py · L1635-L1677](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/graph.py#L1635-L1677) | 449b17684101 |
| pytorch/pytorch | [graph.py · L1259-L1312](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/graph.py#L1259-L1312) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L3903-L3913](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3903-L3913) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L3949-L4007](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3949-L4007) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L4195-L4242](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4195-L4242) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L4144-L4194](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4144-L4194) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L1772-L1805](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L1772-L1805) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L3830-L3893](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3830-L3893) | 449b17684101 |
| pytorch/pytorch | [lowering.py · L6629-L6645](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L6629-L6645) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L2757-L2790](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2757-L2790) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L3051-L3105](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3051-L3105) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L3552-L3592](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3552-L3592) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L4085-L4121](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L4085-L4121) | 449b17684101 |
| pytorch/pytorch | [scheduler.py · L4942-L5000](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L4942-L5000) | 449b17684101 |
| pytorch/pytorch | [choices.py · L519-L548](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/choices.py#L519-L548) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5281-L5314](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5281-L5314) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5451-L5477](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5451-L5477) | 449b17684101 |
| pytorch/pytorch | [cpp.py · L5495-L5538](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5495-L5538) | 449b17684101 |
| jax-ml/jax | [stages.py · L635-L669](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/stages.py#L635-L669) | c8032a9904ee |
| jax-ml/jax | [scatter.py · L45-L138](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/ops/scatter.py#L45-L138) | c8032a9904ee |
| jax-ml/jax | [loops.py · L1294-L1299](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L1294-L1299) | c8032a9904ee |
| jax-ml/jax | [loops.py · L440-L505](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L440-L505) | c8032a9904ee |
| jax-ml/jax | [stages.py · L451-L479](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/stages.py#L451-L479) | c8032a9904ee |
| jax-ml/jax | [named_sharding.py · L77-L138](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/named_sharding.py#L77-L138) | c8032a9904ee |
| jax-ml/jax | [partition_spec.py · L46-L77](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/partition_spec.py#L46-L77) | c8032a9904ee |
| jax-ml/jax | [loops.py · L753-L813](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L753-L813) | c8032a9904ee |
| Ascend/torchair | [npu_fx_compiler.py · L896-L908](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/npu_fx_compiler.py#L896-L908) | e1118e8b0fc1 |
| Ascend/torchair | [index_add.py · L31-L61](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L31-L61) | e1118e8b0fc1 |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1058](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1058) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L667-L728](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L667-L728) | 05552ce174dd |
| pytorch/pytorch | [interpreter.py · L277-L306](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/interpreter.py#L277-L306) | 449b17684101 |
| pytorch/pytorch | [interpreter.py · L469-L494](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/interpreter.py#L469-L494) | 449b17684101 |
| Ascend/torchair | [npu_fx_compiler.py · L139-L178](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L139-L178) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L180-L269](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L180-L269) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1697-L1771](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1697-L1771) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L478-L549](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L478-L549) | 05552ce174dd |
| Ascend/torchair | [index_add.py · L13-L62](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L13-L62) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1227-L1266](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1227-L1266) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1140-L1196](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1140-L1196) | 05552ce174dd |
| Ascend/torchair | [fx2ge_converter.py · L1304-L1355](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1304-L1355) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L4-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L4-L15) | 05552ce174dd |
| Ascend/torchair | [roll.py · L4-L12](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12) | 05552ce174dd |
| Ascend/torchair | [auto_generated_ge_raw_ops.py · L52444-L52476](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py#L52444-L52476) | 05552ce174dd |
