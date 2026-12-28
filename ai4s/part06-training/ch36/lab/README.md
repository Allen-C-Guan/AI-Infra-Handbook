# 第 36 章实验手册　从一次舍入查到达标时间

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch36/` 目录执行。使用新目录保存输出，保留 Python 断言。

主机和卡上分别取数。使用 Linux、GNU timeout 和 Python 3.12，输入均本地生成。为重现同一问题先保留初始值与环境，改变类型或分块后再检查输出、各分支梯度和实际更新。

## 普通主机

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TMP="$PWD/work/tmp" TEMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip"
export PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3.12 -m venv work/reader
p="$PWD/work/reader/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH "$p" lab/run.py work/small --only rounding fields

env -u PYTHONPATH "$p" lab/run.py work/host --seed 364
```

首次安装需要包源。每次选择新目录，保留断言。--only 接受以下表中除 trace 之外的主机项目。启动器在独立进程执行，限时 700 秒，终止宽限 12 秒。日志在输出目录的 run.log，程序摘要见 programs.txt。正文中引用记录的片段可在 `PYTHONPATH="$PWD/lab" "$p"` 中运行。

|记录|先查哪一项|再查什么|
|---|---|---|
|rounding|half.groups 中 low4、low2|偏置导数与另两组梯度是否同方向改善|
|amp|dot 里原始和量化两种参照|ops 中分派、各返回类型和 reduce 的两种顺序|
|fx|输入、运算、依赖和结果元数据|同输入检查之外还要做下面的异输入测试|
|fields|两格、八格带背景与中心化轨迹|力、坐标和参数导数，单频投影幅值与相位|
|islands|均值与方差、先后求和|GradScaler 还原前后、参数和新比例|
|train|每次提交的权重与验证结果|首次达标、未达标截止、成本和额外峰值|
|trace|五段设备任务、六个标记|输入与输出类型，转换和实际 MatMulV3 数目|

## 设备

使用独立的设备 Python、驱动、CANN 和 torch_npu，先启用相匹配的环境并设置同样的工作目录与缓存。正式实测用一张 Ascend950DT_9582、PyTorch 2.10.0 与 torch_npu 2.10.0.post7。在自己已分配的空闲卡上运行，替换示例物理编号。脚本只接受一张可见的同型卡。自定义设备、采集字段或版本变化时，需重核断言和参数。

```bash
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=4
python lab/run.py work/card --seed 364 --npu
```

`profile` 下的原始 CSV 用于重提窗口，勿在核验之前移走。自动精度、显式转换与后端数学选项分别测试，HF32 许可按关、开、关记录。零维偏置和一元素向量不要混用。本次执行中的 `unscale_` 会出现设备 Double 请求回落至 Float 的警告，独立脚本会捕获这次分派。主机高精度审计先把数据送到 CPU，再提升类型。

## 补充诊断

```bash
env -u PYTHONPATH "$p" lab/probes/where.py work/where.json
env -u PYTHONPATH "$p" lab/probes/mean.py work/mean.json
env -u PYTHONPATH "$p" lab/probes/cast.py work/cast.json
env -u PYTHONPATH "$p" lab/probes/reuse.py work/reuse.json 361
```

前三个程序检查偏置交接、两格均值和 GradScaler 类型。最后一个对已追踪的同一张图分别改变特征、权重、偏置、外部权重和全部输入。单独比较 eager 的各输出和导数。在有设备的环境中另跑以下命令。

```bash
python lab/probes/where.py work/where_npu.json --npu
python lab/probes/mean.py work/mean_npu.json --npu
python lab/probes/cast.py work/cast_npu.json --npu
python lab/probes/reuse.py work/reuse_npu.json 361 --npu
python lab/probes/edge.py work/edge_npu.json 361
```

edge.py 专用于本机观察到的图属性与使用边，启动前已限定单张卡。它检查旧节点、使用者和内容，改动只在实验生成的图内。若另一版本没有该常量或节点名不同，请先看 reuse.py 的输出，不能把这个局部修正安装到业务框架。补充换图试验以 361 和 363 启动。

## 读计时时先判结果

single 用一次更新再算独立验证，三轮预热后十一轮。delivery 在相同初态上逐轮运行到达标或十二次截止，一轮预热后七轮。时间对分别记 Python 返回与设备同步完成的微秒数。delivered 包含首遍和预热，去掉 1 + warm 项后与样本逐项对应。记录的 0 步表示未达标。不能把这样的轮次当作合格样本参加时间排名。输入已准备，转换、路由、检查和触发的重算都计入相应方法。

最后复查失败的第一项用途。若它出现在最早的输入转换，后续把统计量改成更宽的格式，仍不能恢复两个已经合并的值。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-device-amp-json"></a>`device_amp.json` | [amp.py](amp.py) |
| <a id="data-device-trace-json"></a>`device_trace.json` | [run.py](run.py) |
