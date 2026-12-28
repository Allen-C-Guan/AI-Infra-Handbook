# 第 6 章实验　检查一份分派报告

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch06/` 目录执行。使用新目录保存输出，保留 Python 断言。

从解包得到的 ch06 目录开始。参考环境为 AArch64 Linux、Python 3.12、PyTorch 2.10.0+cpu。代码使用内部接口，版本变化可能改变路径即使结果保持不变。所有复算均需用可信的本章程序和文本，开启断言。可用装有 CPU wheel 的环境，或者从本目录新建一份。下列命令把通常的包缓存、编译临时目录和运行输出限制在当前目录。

```bash
mkdir -p .cache/tmp
export HOME="$PWD/.cache" TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv .env
source .env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r lab/requirements.txt
python lab/run.py trial
```

默认路径不编译 C++，会用随包 torchgen 生成操作包装文本。选择新目录，不能覆盖 first 或 second。`CXX` 可指定单一编译器可执行文件路径。编译的 default.so 仅供本机进程加载，不应搬到不同的 PyTorch 环境。不给它目录名时是作者生成试验摘要的路径。

## 读记录的方法

| 观察点 | 程序与作者记录 | 必须保留的条件 |
|---|---|---|
| 数值和重载 | [请求](request.py)、[分离探针](observe.py)、[事件](#data-trace-json) | 每种调用从新底表开始，模式与 profiler 分两次，不把净分配当流量 |
| 分派键 | [教学登记](keys.py)、[调用顺序](#data-keys-json) | 在独立进程自有命名空间运行，只做前向，未覆盖 ATen |
| 包装生成 | [生成器](gen.py)、[摘要](#data-gen-json) | 只取结构化的一个操作族。完整包装随本地运行生成 |
| 显式默认路径 | [C++](default.cpp)、[动态加载](compiled.py)、[记录](#data-compiled-json) | 只检验已编译默认路径，未宣称自动分派给 NPU |
| 反向与别名 | [训练与 FX](grad.py)、[图与错误](#data-grad-json) | 不同版本检查分开触发，AOT 回调返回图函数，不计设备编译 |
| 请求计时 | [程序](route.py)、[进程一](#data-route-json)、[进程二](#data-route-json) | 逐轮保存顺序与微秒，种子 106、206，动态各加一。新目录默认 306，可用 --seed 改变 |
| 扩展与转换 | [后端探针](backend.py)、[实际表项](#data-backend-json)、[子模块](#data-links-json) | 作者额外条件见下 |

每轮输出先与字典按键参照核对。书稿的中位数复核取出版记录，重新计时只核对同轮原值、汇总与数值等价。不同 CPU 构建、profiler 分配记账与错误消息可使严格校验失败，应先检查差异。不可跳过真实错误。运行目录内含 CPU 时间线，原始 profiler 文件可能带本地进程和路径，分享前请检查。

## 扩展与设备另行采集

在安装匹配 torch_npu 2.10.0.post7 的独立环境、配好 ASCEND_TOOLKIT_HOME 后，执行 `python lab/backend.py trial/backend.json`。它读取 CANN 头文件、动态库并解析两个符号，按现场安装的随包转换器离线构造单节点的 GE 子图。当前目录不分发这些库。若缺少条件，可直接检查两组出版记录。任何导入错误与转换错误分开处理，不能在纯 CPU 环境模拟设备成功。

[时间线程序](device.py)由默认路径以 cpu 参数测试过。仅在已分配的设备上使用实际逻辑编号，例如 `python lab/device.py npu:0 trace_npu` 或 `python lab/device.py cuda:0 trace_cuda`。配套环境须有对应的采集组件和驱动。计算范围为 six/变体/长度，等待为 finish，核对范围为 verify。准备的九个请求标明设备、流、确定性选项、类型、步幅和具体长度。必要时采集原始运行时记录以关联设备任务。另在目标作业上取得真实的图模式记录、编译前后图和调度配置。CPU 实验只验证命令路径，不能给两个设备版本签收。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-compiled-json"></a>`compiled.json` | [compiled.py](compiled.py) |
| <a id="data-gen-json"></a>`gen.json` | [gen.py](gen.py) |
| <a id="data-grad-json"></a>`grad.json` | [grad.py](grad.py) |
| <a id="data-keys-json"></a>`keys.json` | [keys.py](keys.py) |
| <a id="data-links-json"></a>`links.json` | [run.py](run.py) |
| <a id="data-route-json"></a>`route.json` | [route.py](route.py) |
| <a id="data-trace-json"></a>`trace.json` | [device.py](device.py)、[run.py](run.py) |
