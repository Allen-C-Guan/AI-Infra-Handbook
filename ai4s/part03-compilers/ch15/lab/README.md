# 第 15 章实验　动态尺寸与缓存的有效期

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch15/` 目录执行。使用新目录保存输出，保留 Python 断言。

把同一份程序、同一份拓扑和同一份已算好的几何特征分开验收。随书第一批与第二批记录均来自公开的 MeshGraphNets 圆柱绕流验证集。读原件不需要下载数据。给定相同尺寸的合成输入只验证执行机制，不能用于复现真实的物理位置和单步时延。

## 先选重放范围

使用 `--data` 会先验 SHA-256，再按[字段提取程序](cylinder.py)只缓存静态几何。重新核对 100 个编号的点、边、三角形、度数、坐标与连接摘要。不会从网络自动取文件。

先进入 ch15。作者使用 Linux aarch64、Python 3.12、PyTorch 2.10.0+cpu，依赖见[版本表](requirements.txt)。已有环境时跳过安装。以下把环境、下载与编译缓存放在本目录。更换构建后要重新判断守卫、生成代码和计数，不能只比较字节摘要。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/python/bin/python -m pip install -r lab/requirements.txt
.work/python/bin/python lab/run.py quick
```

完整验证文件大小为 1,363,987,289 字节，来源见[项目下载脚本](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/download_dataset.sh#L23-L32)和[章节依据](../references.md)。另行重做真实输入时可用下面的命令。在已有完整文件的目录跳过下载。`--lower` 需要 C++ 工具链。`--timing` 另起多个独立进程，包含编译与计时，需要 Linux 线程亲和性。`--blocks 0` 可跳过 CPU 21 万次的追加循环，此时不提供长序列实测交点。默认值为 60。

```bash
curl -fL https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow/valid.tfrecord -o valid.tfrecord

.work/python/bin/python lab/run.py trial --data valid.tfrecord --lower --timing
```

## 从错答回到第一次失效

|观察目标|执行入口|原始资料|
|---|---|---|
|节点 1324 的错答、稳定顺序与提交代次|[输入](specimen.py)、[写者](ownership.py)、[只改一处](change.py)|[尺寸](inventory.json)、[失效表](#data-owner-json)、[逐边贡献](#data-change-json)|
|前端到底有没有收到图|[计数](observe.py)、[日志提取](logs.py)|[进入与条目](#data-capture-json)、[实际守卫](#data-logs-json)|
|同样交一张图，谁多写一张表|[函数体](native.py)、[三进程](persist.py)|[程序和事件](#data-native-json)、[磁盘读数](#data-persist-json)|
|双轴容量、空输入和补位导数|[容量及验证](bucket.py)|[候选和保留集](#data-bucket-json)|
|是否真的在不断淘汰|[压力试验](pressure.py)、[混合入口](route.py)|[到达位置](#data-pressure-json)、[共享与分开](#data-route-json)|
|热态、冷调用、固定请求顺序与累计交点|[单策略](measure.py)、[批量隔离](series.py)、[逐笔复算](ledger.py)|[CPU 读数](#data-cpu-json)、[300 份请求](#data-order-json)、[累计及预测](#data-ledger-json)|

独立运行目录中的 `logs.raw` 保存未筛选的诊断。原集校验对本机版本的图、守卫和生成体有严格比对。看到差异时先查构建、架构、执行次序与具体重载。新计时重新核验轮次、事件与数学关系，不要求时延与本文相同。

## 昇腾训练与推理接入

单卡试验另用配套的 torch_npu 2.10.0.post7、TorchAir 和 CANN 9.2.1 路径。以下从项目根执行。选择本人获分配的空闲单卡，将物理编号置于环境变量 `DEVICE_ID`。进程内只用逻辑 0。`--kernel-cache` 是独立的两个新目录干预，控制变量为测试进程的 ASCEND_CACHE_PATH，不清理既有服务缓存。普通 CPU 读者无需设备扩展。

[GE 探针](device.py)在前端、图编译和真正返回的调用分别计数。预热后采集三个有同步边界的请求，记录输入尺寸与实际任务，见[GE 与设备资料](#data-ge-json)。[反向检验](grad_device.py)只把已核对的真实编号与受掩码保护的补位槽交给设备，见[数值](#data-devicegrad-json)。

计时另起进程，保留[七份请求的首次和热态](#data-npu-json)与[完整集合的循环](#data-longtail-json)。[准备区间](prerun.py)从当前安装版的 GE 日志匹配同进程同线程的开始和结束标识，见[两次长区间](#data-prerun-json)。若目标构建没有这些日志，重放可能得到空列表，须用实际可得证据重新定位。不能据此说准备时间为零。[缓存干预](kernel_cache.py)独立记录目标文件变化、编译时长和整次调用，见[三个进程](#data-kernel-json)。按实测检查目录是否生效。新设备不保证出现相同的任务名、文件数或耗时。

复核时把图程序、拓扑安排、坐标特征分别列出。对每项写清生产者、有效条件、首次取用、失效后的去向。若只能看见热态一列，暂不据此决定启动流程。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-bucket-json"></a>`bucket.json` | [bucket.py](bucket.py) |
| <a id="data-capture-json"></a>`capture.json` | [run.py](run.py) |
| <a id="data-change-json"></a>`change.json` | [change.py](change.py) |
| <a id="data-cpu-json"></a>`cpu.json` | [run.py](run.py) |
| <a id="data-devicegrad-json"></a>`devicegrad.json` | [run.py](run.py) |
| <a id="data-ge-json"></a>`ge.json` | [run.py](run.py) |
| <a id="data-kernel-json"></a>`kernel.json` | [run.py](run.py) |
| <a id="data-ledger-json"></a>`ledger.json` | [ledger.py](ledger.py) |
| <a id="data-logs-json"></a>`logs.json` | [logs.py](logs.py) |
| <a id="data-longtail-json"></a>`longtail.json` | [run.py](run.py) |
| <a id="data-native-json"></a>`native.json` | [native.py](native.py) |
| <a id="data-npu-json"></a>`npu.json` | [run.py](run.py) |
| <a id="data-order-json"></a>`order.json` | [run.py](run.py) |
| <a id="data-owner-json"></a>`owner.json` | [run.py](run.py) |
| <a id="data-persist-json"></a>`persist.json` | [persist.py](persist.py) |
| <a id="data-prerun-json"></a>`prerun.json` | [prerun.py](prerun.py) |
| <a id="data-pressure-json"></a>`pressure.json` | [pressure.py](pressure.py) |
| <a id="data-route-json"></a>`route.json` | [route.py](route.py) |
