# 第 13 章实验　把接收者编号追到提交处

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch13/` 目录执行。使用新目录保存输出，保留 Python 断言。

第一份要看的文件是[故障单](#data-ticket-json)。左边先写出自己的答案，再查 `request` 中 `tail` 的三份输入和四行结果。`trials` 以函数名、后端和整图选项索引，`issued` 是收到图的次数，`executed` 是区域调用成功后的编号序列。`matches` 中的空项代表没有正常返回。`repairs` 把非法输入与正常结果分开。图号只在一个试验内比较。

## 运行方式

实验在 Linux aarch64、CPython 3.12、PyTorch 2.10.0+cpu 和 PyG 2.7.0 上运行，依赖见[版本表](requirements.txt)。只读现有原件无需安装。最小重放需要 CPU PyTorch 和 PyG，可使用仓库根下现有解释器。完整版还需本地 C++ 编译工具与 Linux 亲和性设置。以下命令在项目根执行，只用全新的输出目录。

在 ch13 下执行。所有环境和重放写入本目录，已有匹配解释器时跳过安装部分。最小重放使用 trial，完整版使用 full_trial。计时可独立开关。运行时保持 Python 断言启用。

```bash
mkdir -p .work/home .work/tmp .work/cache
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.work/python/bin/python -m pip install -r lab/requirements.txt
.work/python/bin/python lab/run.py trial

.work/python/bin/python lab/run.py full_trial --lower --timing
```

[驱动](run.py)分进程运行。日志写在本次目录。核验严格匹配这次构建的诊断和程序，移机时若底层实现或符号名变化，要保留差异，回到语义、布局、异常和真实调用逐层比较。相对文件名前缀允许随仓库位置变化。原始读数不要求跨次相等，复核配对、样本总数、顺序和重算结果。

## 用一个待证伪的猜想阅读

|我的猜想|改变的条件与原始入口|应检查的字段|
|---|---|---|
|最大编号能给出总行数|[夹具](sample.py)、[工具包与假张量](context13.py)、[原件](#data-context-json)|保持消息条数，比较 minimal、complete 与 compact|
|分段都来自布局|[原函数](front.py)、[计数](capture.py)、[切开与重编译](#data-logs-json)|找两个不同的恢复条件，检查后段 code 是否相同|
|打开整图能消除取值|[日志采集](diagnose.py)、[生成体提取](lower.py)、[事件与包装](#data-lower-json)|按相同输入对齐 programs 与 runs|
|形状相同可复用旧版|[候选](routes.py)、[有限穷举](audit_inputs.py)、[试验](test_routes.py)|先看 versioned，再看拒绝和合法梯度|
|四项 opcheck 足够|[状态在前](first_status.py)、[实际读数](#data-repair-eager-json)|区分求导结果与测试器自己的类型运算|
|只剩一张图就最快|[完整作业](workload.py)、[计时](measure.py)、[原始轮次](#data-clock-json)|只动换版频率，按轮求差|
|空批的分母保护足够|[逐点变换](points.py)、[独立进程](isolate.py)、[空批先行](#data-empty-json)|看最早发生的错误和另一条能交付的路径|

## 后端扩展

[探针](air.py)另用作者环境中配套的 torch_npu 2.10.0.post7，直接检查同安装目录的 TorchAir 转换器。[安装文件和十条记录](#data-air-json)不依赖真机执行，未包含在默认读者重放中。已具备该扩展与配套运行库的环境可在 ch13 目录中用 `python lab/air.py air-new.json` 单独产生记录，输出文件须不存在。不同版本先核对源码登记点和具体重载，不能把直接路径失败等同于完整栈不支持。

真机继续验证时先保留同一批输入的布局和独立答案，在可用的后端检查进入前后的 FX、分解、GE 输出、设备任务、状态回读与最后一项提交。拒收样本只进入有地址防护或已经通过入口校验的计算，不把未验证输入交给教学用的内部归约。最后单独安排不带诊断的作业计时。第一处证据不一致时先解决语义问题，再对比性能。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-air-json"></a>`air.json` | [air.py](air.py) |
| <a id="data-boundary-json"></a>`boundary.json` | [run.py](run.py) |
| <a id="data-capture-json"></a>`capture.json` | [capture.py](capture.py) |
| <a id="data-clock-json"></a>`clock.json` | [run.py](run.py) |
| <a id="data-context-json"></a>`context.json` | [run.py](run.py) |
| <a id="data-eager-json"></a>`eager.json` | [run.py](run.py) |
| <a id="data-empty-json"></a>`empty.json` | [run.py](run.py) |
| <a id="data-extra-json"></a>`extra.json` | [run.py](run.py) |
| <a id="data-inductor-json"></a>`inductor.json` | [run.py](run.py) |
| <a id="data-job-json"></a>`job.json` | [run.py](run.py) |
| <a id="data-logs-json"></a>`logs.json` | [run.py](run.py) |
| <a id="data-lower-json"></a>`lower.json` | [lower.py](lower.py) |
| <a id="data-points-json"></a>`points.json` | [points.py](points.py) |
| <a id="data-repair-capture-json"></a>`repair-capture.json` | [run.py](run.py) |
| <a id="data-repair-eager-json"></a>`repair-eager.json` | [run.py](run.py) |
| <a id="data-repair-inductor-json"></a>`repair-inductor.json` | [run.py](run.py) |
| <a id="data-ticket-json"></a>`ticket.json` | [ticket.py](ticket.py) |
