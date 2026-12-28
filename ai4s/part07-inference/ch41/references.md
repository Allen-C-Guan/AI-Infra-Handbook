# 第 41 章参考资料与适用条件

[返回正文](README.md)

所有点、边与时间序列均为通用数值题。讨论的是缓存有效期、执行可见性和资源复用。

## 键由保存对象决定

[LAMMPS 邻居表管理](https://docs.lammps.org/Developer_par_neigh.html)给出带余量的邻居候选与典型重建条件。课堂在定长非周期的一维数组上逐项全量核对，保守地在边界重建。另查[等变计算布局](https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance.IrrepsLayout.html)、[MACE 加速说明](https://mace-docs.readthedocs.io/en/latest/guide/cuda_acceleration.html)、[cuTENSOR 计划概念](https://docs.nvidia.com/cuda/cutensor/latest/user_guide.html)和[计划缓存说明](https://docs.nvidia.com/cuda/cutensor/latest/plan_cache.html)。[cuSPARSE 手册](https://docs.nvidia.com/cuda/cusparse/#cusparsespmm)中查 cusparseSpMM_preprocess 与 active buffer，允许变更值与不允许变更索引的条件只针对该接口。未在本机执行 CUDA 路径。

## 借用与失效

[vLLM 前缀缓存设计](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md)用于概念导读，实际按正文内的 07f8c676 固定实现对照。SGLang 再从[路径引用](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L672-L707)查到[叶子候选维护](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L880-L893)。[按原因区分未命中的社区建议](https://github.com/vllm-project/vllm/issues/60044)用于区分输入变化与容量逐出，不作为已发布行为。线程试验对照 [Python lru_cache](https://docs.python.org/3.12/library/functools.html#functools.lru_cache) 与 [Go 的 singleflight](https://pkg.go.dev/golang.org/x/sync/singleflight)，池和受控交错为本书独立实现。[Autograd 说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html)与实测乘法路径共同限定训练图的使用期限。

## 昇腾具体执行

定点编译核 op-plugin 79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3 下 op_plugin/utils/custom_functions/opapi 的 [fft_plan_op_api.h](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L30-L58)、[FFTCommonOpApi.h](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L37-L69)、[FFTCommonOpApi.cpp](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L22-L51)。保留查找代码的控制路径，使用编号工厂和简化替身，不调用实际句柄。真实计划另用 torch_npu 的 Python 入口走设备变换并独立核频谱。缓存读者事件查[实际记录接口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L236)。运行时只在单进程单设备上量串行用户。并发试验用主机线程和可控事件，各自的保证不互相替代。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| NVIDIA/cuEquivariance | [irreps_layout.py · L23-L68](https://github.com/NVIDIA/cuEquivariance/blob/321bedc9bf66b9b8a8258dd220602a817d36c959/cuequivariance/cuequivariance/group_theory/irreps_array/irreps_layout.py#L23-L68) | 321bedc9bf66 |
| pytorch/pytorch | [saved_variable.cpp · L130-L143](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L130-L143) | 449b17684101 |
| pytorch/pytorch | [saved_variable.cpp · L290-L297](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L290-L297) | 449b17684101 |
| vllm-project/vllm | [kv_cache_manager.py · L317-L359](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_manager.py#L317-L359) | 07f8c676b254 |
| vllm-project/vllm | [kv_cache_utils.py · L746-L776](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/kv_cache_utils.py#L746-L776) | 07f8c676b254 |
| vllm-project/vllm | [block_pool.py · L809-L832](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/block_pool.py#L809-L832) | 07f8c676b254 |
| vllm-project/vllm | [block_pool.py · L876-L896](https://github.com/vllm-project/vllm/blob/07f8c676b25449c1bc2cb95fe4f72ad643074335/vllm/v1/core/block_pool.py#L876-L896) | 07f8c676b254 |
| sgl-project/sglang | [radix_cache.py · L450-L503](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L450-L503) | 4852556f65cd |
| sgl-project/sglang | [radix_cache.py · L642-L670](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L642-L670) | 4852556f65cd |
| Ascend/pytorch | [_fft_plan_cache.py · L7-L23](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/_fft_plan_cache.py#L7-L23) | 3363ea59d49f |
| Ascend/pytorch | [Module.cpp · L2264-L2309](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Module.cpp#L2264-L2309) | 3363ea59d49f |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L86-L121](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L86-L121) | 79a42714ebf7 |
| Ascend/op-plugin | [fft_plan_op_api.h · L30-L58](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L30-L58) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTPlanNpuOpApi.cpp · L217-L236](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L217-L236) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.h · L37-L69](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L37-L69) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.h · L89-L109](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L89-L109) | 79a42714ebf7 |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L20-L51](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L20-L51) | 79a42714ebf7 |
| sgl-project/sglang | [radix_cache.py · L672-L707](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L672-L707) | 4852556f65cd |
| sgl-project/sglang | [radix_cache.py · L880-L893](https://github.com/sgl-project/sglang/blob/4852556f65cdb6575aa189a7310d4601d8fdb243/python/sglang/srt/mem_cache/radix_cache.py#L880-L893) | 4852556f65cd |
| Ascend/op-plugin | [FFTCommonOpApi.cpp · L22-L51](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L22-L51) | 79a42714ebf7 |
| Ascend/pytorch | [streams.py · L209-L236](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L209-L236) | 3363ea59d49f |
