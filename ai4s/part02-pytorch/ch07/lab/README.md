# 第 7 章实验手册

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch07/` 目录执行。使用新目录保存输出，保留 Python 断言。

目标是用三类独立观察回答一次工程评审。观察计算图，核对实际导数与独立数值参照，用带时间的存储记录筛选候选。所有默认实验都能在 CPU 上完成。阅读章节和查看图表无需安装 Python。

## 从哪里开始

默认验证环境为 Linux AArch64、Python 3.12、PyTorch 2.10.0+cpu 和 NumPy 1.26.4。从 ch07 目录用以下命令即可。临时结果应放进自己的实验目录，避免改动首轮记录。建议使用独立虚拟环境。

```bash
python lab/check.py --no-time --out work/first
python lab/replay.py
```

`replay.py` 会在 `work/` 下创建独立目录，逐个重新执行各项 CPU 实验。也可以将上次完整实验的目录作为第一个参数，比较各策略的峰值、保存请求数和梯度误差。

## 一位工程师的四次排查

1. 打开 engine.py 和 work/first/engine.json。先遮住输出，自己记录 grad(L,h)、grad(L,x) 与 backward 的终点。同一节点使用同一对象，不能只按名字去重。再调换左右构造顺序。入队与并行顺序不属于跨版本保证。
2. 阅读 workload.py 的 Ledger 与 Ticket。首轮 events.json 的 full 是按发生顺序排列的数组，事件编号从 1 起。先按 ticket 看一位读者，再按 storage 找齐共同保留该存储的其他人，不能把一次 read 当成 drop。版本探针只覆盖本章普通 CPU 张量与故障样本。在函数变换下读取指针失败，应换观测办法。
3. check.py 复核模型、完整参数梯度、四个中心差分方向和 profiler 的父链。非参数保留字节与分配器峰值分开。budget.py 在一个具体网络的 13 种块宽上检验拟合到保存结构的字节规律，该断言针对本章固定实现。遇到新版本失败先保留输入和事件，核实哪些保存项改变。
4. tangent.py、compare.py、attribution.py 和 select_path.py 对比普通自动微分、已有 JVP 接口和两条显式规则。先比目标、梯度和受支持的输入，再比同一组内的分位数。角色不同的三份计时文件不能混合排序。

## 扩展检查

```bash
python lab/engine.py
python lab/owners.py work/first/events.json --storage 5
python lab/owners.py work/first/events.json --event 113
python lab/branches.py work/first/branches.json
python lab/overloads.py work/first/overloads.json
python lab/budget.py work/first/budget.json
python lab/compare.py work/first/compare.json
python lab/attribution.py work/first/attribution.json
python lab/select_path.py work/first/paths.json
python lab/device.py --device cpu --out work/first/fp32.json
python lab/backend.py work/first/dispatch.json
```

先完成默认小型检查以创建目录。overloads.py 分别记录立即执行中的操作重载和显式返回梯度的 FX 图，另送入一份指定输出地址的请求，验证探针能看见它。两次回放比较原输入和行倒序输入的全部参数梯度。

backend.py 在启动时关闭后端自动载入。纯 CPU 环境只提供已有注册。具备匹配扩展时另查注册，离线 GE 转换专为 2.10.0.post7 的随包实现编写。它直接调用单个 converter，使用两个 FP32 元数据输入。运行该脚本不代表硬件执行。

device.py 必须明确指定设备。CPU 测试用 FP32 重跑原语和四条完整路径，与 FP64 对照。若有可用且已分配、匹配版本的 NPU 或 CUDA 环境，再把 cpu 改为相应设备标识，例如 npu:0 或 cuda:0。脚本先查单个原语和两份局部导数，失败即停止，保留标准错误以便定位。它不自动降精度、不做设备选型、不提供硬件性能结论。阈值为课堂小样本的预检要求。真实业务应先定义可接受的结果与误差。

## 文件约定

- work/first/summary.json 中的 marks 依次为块编号、当前阶段、即时活跃字节、到此为止的峰值和累计非参数保存请求。存储与载荷编号属于单次 trace_request，不可跨进程直接对齐。
- owners.py 可以将每份 read、drop 的序号接回最初的 pack，在每次事件后还原本存储仍被哪些载荷持有。每条事件的 live 都由存储集合重新计算并核对。branches.py 在一次独立的诊断中分别回传两条支路，记录缺边和全量参数差的复算误差。
- work/first/operators.json 统计 CPU 事件。父事件包含子事件。不要对嵌套时间直接求和。work/first/attribution.json 可以查分别投影和打包路径的实际底层存储容量、形状、步幅和偏移。
- work/first/timing.json 为整批、每块即时与延迟反向。budget.json 为块宽扫描。compare.json 为三个规模下的三条路径。paths.json 为固定 160 点的四条路径和四种块宽。其中毫秒数均按一次完整调用折算。null 表示探针没取得证据，不能作零输入或“通过”判断。
- 代码含按版本锁定的诊断接口，私有 API 变化可能影响观测和测试。与正文不同的结果应先检查版本、线程、标量类型、执行模式和输入次序。

离开本实验之前，请保留一份本来认为可以上线、却被自己的反例否决的结果。能把它归到正确的引擎入口或设备阶段，比记住这一台 CPU 的速度更有用。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-attribution-json"></a>`attribution.json` | [attribution.py](attribution.py) |
| <a id="data-branches-json"></a>`branches.json` | [branches.py](branches.py) |
| <a id="data-budget-json"></a>`budget.json` | [budget.py](budget.py) |
| <a id="data-compare-json"></a>`compare.json` | [compare.py](compare.py) |
| <a id="data-dispatch-json"></a>`dispatch.json` | [backend.py](backend.py) |
| <a id="data-engine-json"></a>`engine.json` | [engine.py](engine.py) |
| <a id="data-events-json"></a>`events.json` | [check.py](check.py) |
| <a id="data-fp32-json"></a>`fp32.json` | [device.py](device.py) |
| <a id="data-operators-json"></a>`operators.json` | [check.py](check.py) |
| <a id="data-overloads-json"></a>`overloads.json` | [overloads.py](overloads.py) |
| <a id="data-paths-json"></a>`paths.json` | [select_path.py](select_path.py) |
| <a id="data-summary-json"></a>`summary.json` | [check.py](check.py) |
| <a id="data-timing-json"></a>`timing.json` | [check.py](check.py) |
