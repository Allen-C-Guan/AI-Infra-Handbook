# 第 42 章参考资料与适用条件

[返回正文](README.md)

固定引用记录保存路径、提交、行段和摘要。教学的两点更新和衰减控制器只做数值路径验证。除专门的设备窗口外，外部库与跨框架求导都在 CPU 运行。

## 局部与跨步

参照 [PyTorch 2.10 自动微分](https://docs.pytorch.org/docs/2.10/notes/autograd.html)、[grad](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.grad.html) 与[评估时缺少梯度的讨论](https://discuss.pytorch.org/t/no-gradient-in-simple-function/193792)。原始实现使用正文中的 Module、c10 守卫、引擎入口和保存钩子。另对照 [SchNetPack 力模型示例](https://schnetpack.readthedocs.io/en/latest/tutorials/tutorial_03_force_models.html)、[NequIP 评价口径](https://nequip.readthedocs.io/en/latest/guide/configuration/metrics.html)与[ASE 中的一种外部推进方式](https://docs.ase-lib.org/_modules/ase/md/verlet.html)，本章的八分之一步长既非该推进实现，也未作实际物理预测。

## 接受与重做

torchdiffeq 0.2.5 固定 a88aac53，Diffrax 0.7.0 固定 743bbb09，受测安装中的 rk_common.py、Diffrax _integrate.py、_adjoint.py 和 pid.py 与对应源码比对。参考 [Diffrax 控制器](https://docs.kidger.site/diffrax/api/stepsize_controller/)、[求导选择](https://docs.kidger.site/diffrax/api/adjoints/)、[torchode 批求解](https://torchode.readthedocs.io/en/latest/solving/)与 [SciPy 对求值计数的说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)。课堂未调用 SciPy 求解器或 torchode。真实求值计数只取 torchdiffeq 运行列表。另查 Diffrax [按接受标记保存](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_integrate.py#L464-L491) 与 [控制器更新下一起点](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_step_size_controller/pid.py#L564-L579)，不将一种求解器的步数和容差当作别的实现的条件。

## 交接

[DLPack 协议](https://dmlc.github.io/dlpack/latest/python_spec.html)、[torch.from_dlpack](https://docs.pytorch.org/docs/2.10/generated/torch.from_dlpack.html)、[JAX 的数组导入约定](https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html)、[jax.vjp](https://docs.jax.dev/en/latest/_autosummary/jax.vjp.html) 和 [自定义反向](https://docs.pytorch.org/docs/2.10/notes/extending.html)分别核对。PyTorch 的 torch/utils/dlpack.py 在线原文件获取受限，按运行时报告的提交 449b1768 与两个独立安装相同的本地模块取行和摘要。torch/_tensor.py 与固定上游源码逐字节对照。torch_npu 3363ea59 的[包装方法](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/utils/dlpack.py#L39-L69)也与设备安装文件比对。接口差异以保存的调用探针为准。未向第三方运行时传递 NPU 物理指针，不声称已支持远程 Autograd。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| pytorch/pytorch | [module.py · L2878-L2916](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/modules/module.py#L2878-L2916) | 449b17684101 |
| pytorch/pytorch | [module.py · L2918-L2939](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/nn/modules/module.py#L2918-L2939) | 449b17684101 |
| pytorch/pytorch | [grad_mode.py · L289-L296](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/grad_mode.py#L289-L296) | 449b17684101 |
| pytorch/pytorch | [grad_mode.py · L135-L142](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/grad_mode.py#L135-L142) | 449b17684101 |
| pytorch/pytorch | [InferenceMode.h · L54-L84](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/c10/core/InferenceMode.h#L54-L84) | 449b17684101 |
| ACEsuit/mace | [utils.py · L33-L49](https://github.com/ACEsuit/mace/blob/e37c8583a8b1b586e5888fa6dca86e8f591e2606/mace/modules/utils.py#L33-L49) | e37c8583a8b1 |
| pytorch/pytorch | [__init__.py · L375-L415](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L375-L415) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L488-L523](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L488-L523) | 449b17684101 |
| pytorch/pytorch | [__init__.py · L488-L522](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L488-L522) | 449b17684101 |
| pytorch/pytorch | [graph.py · L259-L307](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/graph.py#L259-L307) | 449b17684101 |
| rtqichen/torchdiffeq | [odeint.py · L74-L83](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/odeint.py#L74-L83) | a88aac53cae7 |
| rtqichen/torchdiffeq | [solvers.py · L27-L36](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/solvers.py#L27-L36) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L241-L249](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L241-L249) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L211-L221](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L211-L221) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L41-L88](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L41-L88) | a88aac53cae7 |
| rtqichen/torchdiffeq | [rk_common.py · L319-L359](https://github.com/rtqichen/torchdiffeq/blob/a88aac53cae738addee44251288ce5be9a018af3/torchdiffeq/_impl/rk_common.py#L319-L359) | a88aac53cae7 |
| patrick-kidger/diffrax | [_integrate.py · L362-L419](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_integrate.py#L362-L419) | 743bbb096531 |
| patrick-kidger/diffrax | [pid.py · L501-L520](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_step_size_controller/pid.py#L501-L520) | 743bbb096531 |
| patrick-kidger/diffrax | [pid.py · L568-L579](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_step_size_controller/pid.py#L568-L579) | 743bbb096531 |
| patrick-kidger/diffrax | [_adjoint.py · L179-L218](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_adjoint.py#L179-L218) | 743bbb096531 |
| pytorch/pytorch | [dlpack.py · L137-L195](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/dlpack.py#L137-L195) | 449b17684101 |
| pytorch/pytorch | [_tensor.py · L1838-L1876](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_tensor.py#L1838-L1876) | 449b17684101 |
| Ascend/pytorch | [api_patches.py · L4-L21](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/_init/patches/api_patches.py#L4-L21) | 3363ea59d49f |
| Ascend/pytorch | [dlpack.py · L12-L23](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/utils/dlpack.py#L12-L23) | 3363ea59d49f |
| Ascend/pytorch | [dlpack.py · L39-L68](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/utils/dlpack.py#L39-L68) | 3363ea59d49f |
| Ascend/pytorch | [Module.cpp · L2409-L2468](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Module.cpp#L2409-L2468) | 3363ea59d49f |
| Ascend/pytorch | [NPUStream.h · L121-L132](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUStream.h#L121-L132) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L209-L235](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L235) | 3363ea59d49f |
| pytorch/pytorch | [_tensor.py · L1758-L1774](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_tensor.py#L1758-L1774) | 449b17684101 |
| patrick-kidger/diffrax | [_integrate.py · L464-L491](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_integrate.py#L464-L491) | 743bbb096531 |
| patrick-kidger/diffrax | [pid.py · L564-L579](https://github.com/patrick-kidger/diffrax/blob/743bbb0965316df63f649914a0eee69e566119fc/diffrax/_step_size_controller/pid.py#L564-L579) | 743bbb096531 |
| Ascend/pytorch | [dlpack.py · L39-L69](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/utils/dlpack.py#L39-L69) | 3363ea59d49f |
