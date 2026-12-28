# 第 5 章实验　谁收到了 8

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch05/` 目录执行。使用新目录保存输出，保留 Python 断言。

在一个新目录解开本章，进入含有 README.md 的 ch05 目录。使用 Python 3.12 创建独立环境。以下为 Linux 示例，所有命令在同一工作目录内执行。归档包不分发环境与第三方源码。

```bash
mkdir -p .cache/tmp
export HOME="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv .env
source .env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r lab/requirements.txt
python lab/run.py trial
```

它会执行上一级 README.md 内的 Python 示例，校对两组证据、第三份默认重跑和题解。禁用优化模式，保留断言。默认复查按本书固定 CPU 构建严格核对，其他版本或平台的异常文本、调试接口、profiler 嵌套和图特化可能不同，先逐项定位环境差异。不要覆盖 first 与 second。run.py 要求全新目录，每个子程序独立启动进程。

| 工作 | 先提出一个预报 | 在输出中核对 |
|---|---|---|
| [schema.py](schema.py) | 一个小时内的均值与瞬时读数是否可对齐 | [schema.json](#data-schema-json) 的 exact_others |
| [batch.py](batch.py) 和 [graphs.py](graphs.py) | 只对目标端加错一行会不会越界 | [batch.json](#data-batch-json) 的 wrong_offset、packed、representation |
| [layout.py](layout.py) | 三个头的共享能否维持到合并之后 | [layout.json](#data-layout-json) 的 storage、big、handoff |
| [capture.py](capture.py) | 改标签、单位和顺序各多出几次提交 | [capture.json](#data-capture-json) 的 graphs、export、stale |
| [format_model.py](format_model.py) | 31 列改为 33 列会有几块 | [format.json](#data-format-json) 的 model_bytes |

两轮 CPU 正文实验都用单线程，数据为显式常量，不需要权重或随机种子。保留存储相对偏移和同一进程中的存储序号。profile 范围观察内存，不能据此比时间。Slot 演示串行次序，不实现线程锁。内部重叠只读检查，切勿尝试向冲突地址并发写。

## 需要额外条件的四条路径

1. 固定微软 Aurora 修订 67759102488dc8159b594269d49a065e2f01f1c4，取得其中 aurora 目录的 [batch.py](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/batch.py) 和 [normalisation.py](https://github.com/microsoft/aurora/blob/67759102488dc8159b594269d49a065e2f01f1c4/aurora/normalisation.py)。在隔离进程用 `python lab/aurora_probe.py /path/to/aurora trial/aurora.json`。探针校验两份源文件的 SHA-256 后执行它们。仅观察批对象，不加载模型。比较[原测量](#data-aurora-json)。
2. 切换到兼容的昇腾扩展环境，按本机构建的 CANN 环境设置 ASCEND_TOOLKIT_HOME。运行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python lab/ascend.py trial/ascend.json`，查扩展前后两个登记表。对照[环境与摘要](#data-ascend-json)。此处依赖内部调试 API。
3. 在同一 SDK 环境用下列命令构建主机程序。对照[描述符读数](#data-acl-json)。运行中库本身可能输出设备探测日志，记录文件单独写入。本章无设备计算结果。
4. 有已分配的 NPU 时，按实际逻辑设备号运行 `python lab/device.py 0 trial/physical.jsonl`。0 只是调用示例。该可选程序未在本机设备执行。单独保留设备型号、驱动和固件、CANN、扩展、配置与失败日志。记录格式不符时不得归为 NZ 样本。按尺寸区分首轮与后续，比较交错的同格式对照与往返路径，再把真实消费者、数值误差和同时存活的存储加入服务试验。

```bash
h="$ASCEND_TOOLKIT_HOME"
g++ -std=c++17 -I"$h/include" lab/descriptor.cpp -L"$h/lib64" \
    -lnnopbase -Wl,-rpath,"$h/lib64" -o trial/descriptor
trial/descriptor trial/acl.json
```

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-acl-json"></a>`acl.json` | [run.py](run.py) |
| <a id="data-ascend-json"></a>`ascend.json` | [ascend.py](ascend.py) |
| <a id="data-aurora-json"></a>`aurora.json` | [run.py](run.py) |
| <a id="data-batch-json"></a>`batch.json` | [batch.py](batch.py) |
| <a id="data-capture-json"></a>`capture.json` | [capture.py](capture.py) |
| <a id="data-format-json"></a>`format.json` | [run.py](run.py) |
| <a id="data-layout-json"></a>`layout.json` | [layout.py](layout.py) |
| <a id="data-schema-json"></a>`schema.json` | [schema.py](schema.py) |
