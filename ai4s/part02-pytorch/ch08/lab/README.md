# 第八章复验　同一个更新在何时装得下

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch08/` 目录执行。使用新目录保存输出，保留 Python 断言。

命令行程序跑在单独的 CPU 环境中，使用 CPython 3.12 与 AArch64 Linux 上 PyTorch 2.10.0+cpu。独立读者可在本章目录内准备环境。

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

trial 必须尚不存在。默认运行种子、跨点耦合、混合梯度、状态、分块、分配事件、逻辑字节、AOT eager、CPU 设备校验与一次完整扫描。保留 first 和 second 出版记录。断言必须启用。环境与构建变化可能改变内存序列、内部调度与编译诊断，严格对照失败时分项检查。没有要求新的计时与书中数字逐项相同。

## 逐项核查

| 提问 | 程序与首轮原件 |
|---|---|
| 请求是哪个导数 | [seeds.py](seeds.py)、[方向与完整表](#data-seeds-json)。[mixed.py](mixed.py) 对照[两次梯度检查](#data-mixed-json) |
| 和第 7 章同一份输入吗 | [baseline7.py](baseline7.py) 保留第七章 workload.py 的原件。[blocks.py](blocks.py) 取[逐块记录](#data-blocks-json)。[tangent7.py](tangent7.py) 仅调整原型的本地导入名 |
| 谁还在读 | [memory.py](memory.py) 的 audit 与各次独立更新，原件中查 [old.peak 和 runs](#data-memory-json)。[effects.py](effects.py) 搭配[随机与状态变化](#data-effects-json) |
| 哪条路线能更新 | [plans.py](plans.py) 规定同一次 SGD 的边界。[build.py](build.py) 取 [AOT eager 的失败位置](#data-build-json)，[traffic.py](traffic.py) 只看[四类操作的逻辑交接量](#data-traffic-json) |
| 容量与时间如何排序 | [scan.py](scan.py) 参见[第一组](#data-scan-json)和[第二组](#data-scan-json)，基础种子分别为 1808、1908。每组五项工作单，各轮重排候选。[pick.py](pick.py) 只用于这份已测独立网络 |

`python lab/pick.py 200000 --verify` 在有足够空间的环境里复验本书的选择。--verify 包含整批参照，不能当成容量受限设备的即时预检。新环境至少准备两个不同排列种子的扫描记录。可以使用 `python lab/scan.py trial/again.json 3808`，再运行 `python lab/pick.py 200000 --trials trial/scan.json trial/again.json`。如果模型、软件、硬件、工作单或计时边界改变，重新收集证据。默认独立性仅对随书网络成立。

## 可选路径

- [informer.py](informer.py) 单独运行固定 [NVIDIA 梯度文件](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py)中的自动微分模块。对可信源文件附加 `--physicsnemo /path/to/gradients.py` 给 run.py，或单独执行 `python lab/informer.py /path/to/gradients.py trial/informer.json`。校验文件摘要后才执行。对照[四点结果](#data-informer-json)。
- [inductor.py](inductor.py) 使用本机可用的 C++ 工具链，限 CPU 显式方向程序。给 run.py 加 `--explicit-inductor`，缓存放在本轮新目录。比较[首次与热态一](#data-inductor-json)和[另一个进程](#data-inductor-json)，种子为 808 和 908。另一次探索中，连续测试嵌套求导与 Inductor 的进程状态为 139，未记录最后组合的结果，[已完成的八项日志](#data-exploratory-json)供定位。默认与可选流程都不重复异常路径。
- [backend.py](backend.py) 单独在作者的 torch_npu 2.10.0.post7 环境运行，`python lab/backend.py trial/backend.json`。见[现场表项与逐节点转换](#data-backend-json)。程序用 FP32、37×24 的单元，先在 CPU 校验，随后只用元数据构造 GE，不启动 NPU。两轮结果一致。
- [device.py](device.py) 只在已经分配的设备上填入具体逻辑设备号，例如 `python lab/device.py npu:0 trial/npu.jsonl` 或 `python lab/device.py cuda:0 trial/cuda.jsonl`。作者仅运行 cpu。FP32 这一组独立比较相同设备上的四条路径，显式同步后计时，记录相对设备分配峰值、当前流与校验结果。第 −2 轮为首次，第 −1 轮预热，随后 11 轮。请同时保存现场版本、任务记录、完整模型误差与未加同步的服务时间线。涉及设备侧回退、工作区和带宽的结论仍需这些记录。

重做容量决策前，分别用 `python lab/run.py work/first --seed 1808` 和 `python lab/run.py work/second --seed 2808` 生成两组扫描。先用 `mkdir -p work` 创建父目录。也可以给 `pick.py` 加上 `--trials 路径一/scan.json 路径二/scan.json`。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-blocks-json"></a>`blocks.json` | [blocks.py](blocks.py) |
| <a id="data-build-json"></a>`build.json` | [build.py](build.py) |
| <a id="data-effects-json"></a>`effects.json` | [effects.py](effects.py) |
| <a id="data-exploratory-json"></a>`exploratory.json` | [run.py](run.py) |
| <a id="data-inductor-json"></a>`inductor.json` | [inductor.py](inductor.py) |
| <a id="data-informer-json"></a>`informer.json` | [informer.py](informer.py) |
| <a id="data-memory-json"></a>`memory.json` | [memory.py](memory.py) |
| <a id="data-mixed-json"></a>`mixed.json` | [mixed.py](mixed.py) |
| <a id="data-scan-json"></a>`scan.json` | [scan.py](scan.py) |
| <a id="data-seeds-json"></a>`seeds.json` | [seeds.py](seeds.py) |
| <a id="data-traffic-json"></a>`traffic.json` | [traffic.py](traffic.py) |
