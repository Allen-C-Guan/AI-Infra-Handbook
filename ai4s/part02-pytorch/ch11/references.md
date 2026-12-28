# 第 11 章参考资料与适用条件

[返回正文](README.md)

## 谁负责每次迭代

- [GraphCast 的预报任务](https://arxiv.org/abs/2212.12794)用于理解多步交付。本文使用四格合成循环，不复现气象训练。固定代码树的自回归包装与按块交付在 weathernext/utils/ 下，正文按实际路径引用。
- [JAX 的 scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)、[动态 while](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html)、[即时编译](https://docs.jax.dev/en/latest/jit-compilation.html)、[提前编译](https://docs.jax.dev/en/latest/aot.html)、[StableHLO 规范](https://openxla.org/stablehlo/spec)说明状态类型、追踪与降低。对照 0.5.3 的 JAXPR、StableHLO 与编译文本。三层中的操作计数分别解释。
- [向量化](https://docs.jax.dev/en/latest/automatic-vectorization.html)、[自动微分](https://docs.jax.dev/en/latest/automatic-differentiation.html)、[显式随机键](https://docs.jax.dev/en/latest/random-numbers.html)、[重计算](https://docs.jax.dev/en/latest/gradient-checkpointing.html)与 [PyTorch 函数变换](https://docs.pytorch.org/docs/2.10/func.api.html)是交换循环顺序、分片重启和导数比较的入口。
- [PyTorch 的捕获排查](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)提供诊断方法，接口能力以本地版本验证。[PyTorch #184528](https://github.com/pytorch/pytorch/issues/184528)提到闭包参数梯度异常。将它作为反例线索，再试完全显式的逐步输入、没有闭包的变体。区分原型声明、实际图与用户可依赖的支持范围。

## 求解、导数和交付

- [Neural ODE](https://arxiv.org/abs/1806.07366)、[ANODE](https://arxiv.org/abs/1902.10298)、[自适应检查点与伴随](https://arxiv.org/abs/2006.02493)与 [Diffrax 求导方法](https://docs.kidger.site/diffrax/api/adjoints/)给出不同的训练取舍。反向解另一个系统与沿离散程序求导要分别验证，不把论文的存储分析换成实测峰值。
- [torchode 论文](https://arxiv.org/abs/2210.12375)与[求解示例](https://torchode.readthedocs.io/en/latest/solving/)展示每条轨迹独立维护进度的选择。正文实验限定 torchdiffeq 0.2.5，不把其他库的性能结果移植过来。
- [JAX 计时](https://docs.jax.dev/en/latest/benchmarking.html)、[异步分派](https://docs.jax.dev/en/latest/async_dispatch.html)、[维护者对循环开销的讨论](https://github.com/jax-ml/jax/discussions/16106)、[NVIDIA 条件图节点](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/)、[CUDA Graphs 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)帮助提出可证伪的假设。GPU 发射行为须另采真实设备活动。
- [昇腾社区的图模式工程案例](https://www.hiascend.com/developer/techArticles/20260227-1?envFlag=1)与 [TorchAir 导读](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/TorchAir/docs/en/overview.md)用来划分分层责任。以安装的 torch_npu 2.10.0.post7 与实测转换器为准。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| google-deepmind/graphcast | [autoregressive.py · L181-L199](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L181-L199) | f2f2c5117d2f |
| google-deepmind/graphcast | [autoregressive.py · L114-L125](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L114-L125) | f2f2c5117d2f |
| google-deepmind/graphcast | [autoregressive.py · L279-L309](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/autoregressive.py#L279-L309) | f2f2c5117d2f |
| pytorch/pytorch | [graph.py · L259-L290](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/graph.py#L259-L290) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L347-L371](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L347-L371) | 449b17684101 |
| pytorch/pytorch | [scan.py · L186-L221](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L186-L221) | 449b17684101 |
| pytorch/pytorch | [higher_order_ops.py · L2693-L2723](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/higher_order_ops.py#L2693-L2723) | 449b17684101 |
| pytorch/pytorch | [scan.py · L77-L110](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L77-L110) | 449b17684101 |
| pytorch/pytorch | [scan.py · L451-L478](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L451-L478) | 449b17684101 |
| pytorch/pytorch | [scan.py · L729-L753](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L729-L753) | 449b17684101 |
| pytorch/pytorch | [scan.py · L789-L808](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L789-L808) | 449b17684101 |
| pytorch/pytorch | [partitioner.py · L304-L330](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/partitioner.py#L304-L330) | 449b17684101 |
| pytorch/pytorch | [partitioner.py · L358-L365](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/partitioner.py#L358-L365) | 449b17684101 |
| pytorch/pytorch | [graph_capture_wrappers.py · L314-L325](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L314-L325) | 449b17684101 |
| pytorch/pytorch | [graph_capture_wrappers.py · L398-L416](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L398-L416) | 449b17684101 |
| pytorch/pytorch | [utils.py · L511-L534](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/utils.py#L511-L534) | 449b17684101 |
| pytorch/pytorch | [utils.py · L815-L837](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/utils.py#L815-L837) | 449b17684101 |
| pytorch/pytorch | [scan.py · L759-L785](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/scan.py#L759-L785) | 449b17684101 |
| jax-ml/jax | [api.py · L2143-L2180](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/api.py#L2143-L2180) | c8032a9904ee |
| jax-ml/jax | [loops.py · L307-L338](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L307-L338) | c8032a9904ee |
| jax-ml/jax | [loops.py · L1285-L1299](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L1285-L1299) | c8032a9904ee |
| jax-ml/jax | [loops.py · L440-L454](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L440-L454) | c8032a9904ee |
| jax-ml/jax | [loops.py · L481-L498](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L481-L498) | c8032a9904ee |
| jax-ml/jax | [stages.py · L644-L683](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/stages.py#L644-L683) | c8032a9904ee |
| jax-ml/jax | [loops.py · L753-L778](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L753-L778) | c8032a9904ee |
| jax-ml/jax | [loops.py · L792-L799](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L792-L799) | c8032a9904ee |
| jax-ml/jax | [api.py · L830-L863](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/api.py#L830-L863) | c8032a9904ee |
| jax-ml/jax | [loops.py · L939-L970](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L939-L970) | c8032a9904ee |
| jax-ml/jax | [random.py · L279-L292](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/random.py#L279-L292) | c8032a9904ee |
| jax-ml/jax | [random.py · L312-L336](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/random.py#L312-L336) | c8032a9904ee |
| google-deepmind/graphcast | [rollout.py · L529-L565](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/rollout.py#L529-L565) | f2f2c5117d2f |
| google-deepmind/graphcast | [rollout.py · L568-L578](https://github.com/google-deepmind/graphcast/blob/f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3/weathernext/utils/rollout.py#L568-L578) | f2f2c5117d2f |
| pytorch/pytorch | [symbolic_convert.py · L578-L595](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L578-L595) | 449b17684101 |
| pytorch/pytorch | [while_loop.py · L129-L147](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/while_loop.py#L129-L147) | 449b17684101 |
| pytorch/pytorch | [while_loop.py · L326-L336](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/while_loop.py#L326-L336) | 449b17684101 |
| pytorch/pytorch | [while_loop.py · L791-L801](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_higher_order_ops/while_loop.py#L791-L801) | 449b17684101 |
| jax-ml/jax | [loops.py · L1971-L1978](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L1971-L1978) | c8032a9904ee |
| jax-ml/jax | [loops.py · L1722-L1726](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L1722-L1726) | c8032a9904ee |
| rtqichen/torchdiffeq | [odeint.py · L75-L82](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/odeint.py#L75-L82) | a88aac53cae7 |
| rtqichen/torchdiffeq | [misc.py · L80-L97](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/misc.py#L80-L97) | a88aac53cae7 |
| rtqichen/torchdiffeq | [misc.py · L21-L24](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/misc.py#L21-L24) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L316-L358](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L316-L358) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L241-L248](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L241-L248) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L211-L221](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L211-L221) | a88aac53cae7 |
| rtqichen/torchdiffeq | [dopri5.py · L5-L23](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/dopri5.py#L5-L23) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L65-L88](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L65-L88) | a88aac53cae7 |
| rtqichen/torchdiffeq | [misc.py · L256-L266](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/misc.py#L256-L266) | a88aac53cae7 |
| rtqichen/torchdiffeq | [fixed_grid.py · L6-L12](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/fixed_grid.py#L6-L12) | a88aac53cae7 |
| rtqichen/torchdiffeq | [solvers.py · L102-L125](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/solvers.py#L102-L125) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L23-L33](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L23-L33) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L60-L76](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L60-L76) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L76-L105](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L76-L105) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L291-L298](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L291-L298) | a88aac53cae7 |
| rtqichen/torchdiffeq | [misc.py · L85-L97](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/misc.py#L85-L97) | a88aac53cae7 |
| rtqichen/torchdiffeq | [dopri5.py · L5-L24](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/dopri5.py#L5-L24) | a88aac53cae7 |
| rtqichen/torchdiffeq | [adjoint.py · L120-L146](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/adjoint.py#L120-L146) | a88aac53cae7 |
| Ascend/torchair | [roll.py · L4-L12](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12) | 05552ce174dd |
| Ascend/torchair | [npu_fx_compiler.py · L1039-L1072](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1072) | 05552ce174dd |
| Ascend/torchair | [slice.py · L16-L43](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/slice.py#L16-L43) | 05552ce174dd |
| Ascend/torchair | [cat.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/cat.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [index_select.py · L11-L15](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15) | 05552ce174dd |
| Ascend/torchair | [sub.py · L13-L22](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/sub.py#L13-L22) | 05552ce174dd |
| Ascend/torchair | [mul.py · L28-L44](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L28-L44) | 05552ce174dd |
| Ascend/torchair | [add.py · L15-L26](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/add.py#L15-L26) | 05552ce174dd |
