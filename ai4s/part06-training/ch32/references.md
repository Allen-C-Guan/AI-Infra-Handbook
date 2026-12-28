# 第 32 章参考资料与适用条件

[返回正文](README.md)

从模型定义样本，再核对物理读取，最后看一次更新。样本数、压缩字节、设备事件和用户等待分别需要不同的证据。官方文档或社区帖子可能随版本更新，读数以随书两批实验为准。

## 谁定义训练样本

- [Poseidon 论文](https://arxiv.org/pdf/2405.19101#page=6) 与 [NeurIPS 2024 条目](https://proceedings.nips.cc/paper_files/paper/2024/hash/84e1b1ec17bb11c57234e96433022a9a-Abstract-Conference.html)。已读取 arXiv PDF 第 6 页，文件 SHA-256 为 5fedecba785e35df0664692111a73702fe65b8f3c18cc4dcbc7060cd80fca74b。保留作者报告约 5.11M 与名义满配对 5 137 440 的差异。论文、可配置的索引代码与当次训练清单分开。没有拿到原运行清单，不推断差异具体成因。
- [BaseTimeDataset 的索引映射](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/base.py#L305-L364) 与[读取轨迹数据的一个实例](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/fluids/compressible.py#L221-L237)。用 可选核查程序 实例化真实基类，在两个示例轨迹上逐个读取索引，不导入求解数据。
- [The Well 的数据格式](https://polymathic-ai.org/the_well/data_format/)与[具体样本重建](https://github.com/PolymathicAI/the_well/blob/aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44/the_well/data/datasets.py#L906-L929)帮助区分变化量、时间表和模型用的张量。这里的时间切分、受控缺测和八平面表示是本章的练习约定。
- [xarray 示例文件](https://raw.githubusercontent.com/pydata/xarray-data/a35297e9da2cc99c811014f0c8a4297345a5c28d/air_temperature.nc) 中的气温数据由美国博尔德的 [NOAA PSL](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) 提供。原始 NetCDF 为有符号两字节整数，取前 96 帧和空间左上角 24 × 48。以 time 变量的数值、单位、日历复原时次。[xarray 的示例](https://docs.xarray.dev/en/stable/examples/area_weighted_temperature.html)解释纬度余弦与面积权重。章节只对这一裁片实验，不代表全球预报。

## 存储和队列

核对 [HDF Group 的压缩访问分析](https://support.hdfgroup.org/documentation/hdf5/latest/improve_compressed_perf.html)、[h5py 块形状](https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage)、[文件对象驱动](https://docs.h5py.org/en/stable/high/file.html#python-file-like-objects)和[独立读进程](https://docs.h5py.org/en/stable/mpi.html)。实装 h5py 3.16.0、HDF5 2.0.0。zlib 展开核对全部块，不依赖将每个文件回调猜成一次解压。

[Zarr v2 规范](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html) 与 [v3 索引分片](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html) 用于拆分存储对象与逻辑块。本课实际运行 Zarr 2.18.7 与 NumCodecs 0.15.1。pydata 生态的 [Pangeo 讨论](https://discourse.pangeo.io/t/xarray-slow-read-on-cluster/4604) 提醒把工作进程、线程和调度器的竞争作为待检验因素。实验没有引入 Dask 或网络对象存储，不对它们报速度。

PyTorch 的 [DataLoader 接口](https://docs.pytorch.org/docs/2.10/data.html) 与 449b1768 提交的索引队列、worker 取数、按序缓冲、页锁定路径在正文逐处标出。另读 [NVIDIA DALI 的外部源用法](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/general/data_loading/external_input.html)。若迁移到其他加载框架，先查它接管的阶段，复核数据生命周期和按序恢复。我们没有运行 DALI，也不以换入口当作一定会减少后端解压的证据。

## 从主机交到设备

[PyTorch 锁页与异步复制教程](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)、[CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device) 与[流语义](https://docs.pytorch.org/docs/2.10/notes/cuda.html#cuda-streams)提供实验设计。Ascend PyTorch 2.10.0.post7 固定扩展提交 3363ea59。两个后端都复查了与同类型、连续输入对应的拷贝源码。实测仅为 Ascend 950DT。工具记录里有完整的设备流与运行时关联号，但不能据此恢复所有隐藏调用或设备空闲时间。主机等待是调用者视角，设备间隔只针对可见任务。

审查结果时先读 实验手册。请把下一次复测从“有多少合格请求按原序更新了参数”问起。若删掉一次拷贝却改变这份清单，后续每个速度数字都要重做。

## 源码与延伸阅读

| 项目 | 文件或文档 | 提交前缀 |
|---|---|---|
| PolymathicAI/the_well | [datasets.py · L906-L929](https://github.com/PolymathicAI/the_well/blob/aac88c0b5eb9cbe4b7b2797eaaa550a43706fb44/the_well/data/datasets.py#L906-L929) | aac88c0b5eb9 |
| camlab-ethz/poseidon | [base.py · L318-L364](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/base.py#L318-L364) | b8fa28f59bd7 |
| camlab-ethz/poseidon | [base.py · L305-L317](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/base.py#L305-L317) | b8fa28f59bd7 |
| h5py/h5py | [dataset.py · L854-L881](https://github.com/h5py/h5py/blob/b2f0347c4200333acd89b43733f1caa0c115162f/h5py/_hl/dataset.py#L854-L881) | b2f0347c4200 |
| h5py/h5py | [dataset.py · L944-L956](https://github.com/h5py/h5py/blob/b2f0347c4200333acd89b43733f1caa0c115162f/h5py/_hl/dataset.py#L944-L956) | b2f0347c4200 |
| HDFGroup/hdf5 | [H5Dchunk.c · L4580-L4618](https://github.com/HDFGroup/hdf5/blob/a6ff8aed236ee1e1deff6415e88b16c42b22f17c/src/H5Dchunk.c#L4580-L4618) | a6ff8aed236e |
| HDFGroup/hdf5 | [H5Dchunk.c · L4750-L4806](https://github.com/HDFGroup/hdf5/blob/a6ff8aed236ee1e1deff6415e88b16c42b22f17c/src/H5Dchunk.c#L4750-L4806) | a6ff8aed236e |
| HDFGroup/hdf5 | [H5Zdeflate.c · L85-L142](https://github.com/HDFGroup/hdf5/blob/a6ff8aed236ee1e1deff6415e88b16c42b22f17c/src/H5Zdeflate.c#L85-L142) | a6ff8aed236e |
| zarr-developers/zarr-python | [core.py · L2138-L2196](https://github.com/zarr-developers/zarr-python/blob/3ad97b9c783fecef6e9528c41e44aad417ca2447/zarr/core.py#L2138-L2196) | 3ad97b9c783f |
| zarr-developers/zarr-python | [storage.py · L1114-L1137](https://github.com/zarr-developers/zarr-python/blob/3ad97b9c783fecef6e9528c41e44aad417ca2447/zarr/storage.py#L1114-L1137) | 3ad97b9c783f |
| zarr-developers/zarr-python | [core.py · L2347-L2364](https://github.com/zarr-developers/zarr-python/blob/3ad97b9c783fecef6e9528c41e44aad417ca2447/zarr/core.py#L2347-L2364) | 3ad97b9c783f |
| zarr-developers/numcodecs | [zlib.py · L29-L42](https://github.com/zarr-developers/numcodecs/blob/3cf8ab1f28e6fbda24fa16c33654cf560a8d4ae2/numcodecs/zlib.py#L29-L42) | 3cf8ab1f28e6 |
| pytorch/pytorch | [dataloader.py · L1148-L1195](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1148-L1195) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L1293-L1296](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1293-L1296) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L1550-L1585](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1550-L1585) | 449b17684101 |
| pytorch/pytorch | [worker.py · L315-L377](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/_utils/worker.py#L315-L377) | 449b17684101 |
| pytorch/pytorch | [fetch.py · L46-L57](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/_utils/fetch.py#L46-L57) | 449b17684101 |
| pytorch/pytorch | [collate.py · L246-L275](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/_utils/collate.py#L246-L275) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L1515-L1548](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1515-L1548) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L1582-L1588](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1582-L1588) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L774-L805](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L774-L805) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L1206-L1228](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L1206-L1228) | 449b17684101 |
| pytorch/pytorch | [pin_memory.py · L18-L43](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/_utils/pin_memory.py#L18-L43) | 449b17684101 |
| pytorch/pytorch | [dataloader.py · L799-L805](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/data/dataloader.py#L799-L805) | 449b17684101 |
| pytorch/pytorch | [Copy.cu · L446-L470](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Copy.cu#L446-L470) | 449b17684101 |
| Ascend/pytorch | [CopyKernel.cpp · L107-L146](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/CopyKernel.cpp#L107-L146) | 3363ea59d49f |
| Ascend/pytorch | [CopyKernelOpApi.cpp · L72-L100](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/ops/op_api/CopyKernelOpApi.cpp#L72-L100) | 3363ea59d49f |
| Ascend/pytorch | [CachingHostAllocator.cpp · L1325-L1374](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/CachingHostAllocator.cpp#L1325-L1374) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L28-L70](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L28-L70) | 3363ea59d49f |
| Ascend/pytorch | [streams.py · L229-L258](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/streams.py#L229-L258) | 3363ea59d49f |
| camlab-ethz/poseidon | [base.py · L305-L364](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/base.py#L305-L364) | b8fa28f59bd7 |
| camlab-ethz/poseidon | [compressible.py · L221-L237](https://github.com/camlab-ethz/poseidon/blob/b8fa28f59bd7f7673323f28d11a12c6f3a215c61/scOT/problems/fluids/compressible.py#L221-L237) | b8fa28f59bd7 |
