# 第 48 章　独立评审实验

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch48/` 目录执行。使用新目录保存输出，保留 Python 断言。

从本章目录启动。先做独立工单再看结果。输入由实验生成，可用主机复查源码与编译结果。运行时请保留断言。已测环境 Linux AArch64，CPython 3.12.13，设备为 950DT。两套主机依赖要求不同的 NumPy，用两个虚拟环境。

## 一　建立主机环境

```bash
set -eu
mkdir work
export TMPDIR="$PWD/work" XDG_CACHE_HOME="$PWD/work/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
python3.12 -m venv work/torch-env
p="$PWD/work/torch-env/bin/python"
"$p" -m pip install -r lab/requirements.txt
```

已有匹配环境可直接设置 p。加目录时只读这份清单。

## 二　从头编译

```bash
python3.12 -m venv work/jax-env
j="$PWD/work/jax-env/bin/python"
"$j" -m pip install -r lab/jax.txt
"$j" -m pip install --no-build-isolation jax-cosmo==0.1.0 jaxpm==0.1.6
"$j" -m pip check
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_NUM_CPU_DEVICES=1 \
    "$j" lab/sweep.py work/run 484
"$p" lab/probes/port.py work/run work/torch
"$p" lab/probes/radii.py work/run work/radii
```

先配 setuptools、setuptools-scm、wheel 等固定构建依赖，再编译 jax-cosmo。JaxPM 的样条模块还需 Haiku，已在 jax.txt 里固定。本机 jax-cosmo 导入时提示 pkg_resources 弃用。本章保持该环境用于复现。程序不会修改安装包，保留发行版首个错误。新版本修复问题时应用新证据替换相应判断。核对脚本针对本章版本和原始条件。

输入已就绪后才分别计 lower、compile、首次和正式窗口。作者单端 JAX 用 taskset 限制在 40 至 47 号逻辑核，主机 PyTorch 在 48 至 55。请按自己的分配选择可用 CPU，不能按编号直接套用。每个目录必须全新，保留原始 HLO 与 JSON。若只跑 4³，不能用它推出大输入时间。

## 三　独立分片与分配

```bash
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=16 "$j" lab/probes/mesh.py work/mesh

"$j" lab/probes/buffers.py work/buffers
```

逻辑设备试验要在导入 JAX 以前设置。分配脚本自动创建四个独立进程并设置 XLA 转储选项。查看 work/buffers/report.json 和各程序的原始转储文件。按第 48.8 节核对形状、大小和偏移。不同编译器可能改变文本字段和内存计划，不能把旧偏移当作接口保证。

## 四　单卡另行选做

选择兼容 torch_npu 2.10.0.post7、PyTorch 2.10.0 和 CANN 9.2.1 的环境。DEVICE_PYTHON 指向该解释器，ASCEND_RT_VISIBLE_DEVICES 指定获分配的单个空闲物理编号。该进程只应看到一张匹配的卡。使用新目录并顺序执行。

```bash
: "${ASCEND_RT_VISIBLE_DEVICES:?}" "${DEVICE_PYTHON:?}"
export ASCEND_RT_VISIBLE_DEVICES TORCH_DEVICE_BACKEND_AUTOLOAD=0
"$DEVICE_PYTHON" lab/probes/port.py work/run work/card --npu
"$DEVICE_PYTHON" lab/probes/radii.py work/run work/radii-card --npu

"$DEVICE_PYTHON" lab/probes/activity.py work/run/bridge8.json work/window
```

最后一行需要采集权限。核对 work/window/diagnosis.json 的两份记录，用相同设备与窗口查主机事件和任务名。另开进程的采集时间不能代替正式测量。4³ 与 8³ 验收完整 PyTorch 移植，半径实验中的 32³ 和 64³ 只验修正表与其参数反馈。没有 512³ 装载、真实网络或业务科学质量的实测。

## 五　把运行目录对应到正文

本书三次运行的种子分别为 481、482、483。用本次种子生成的数据核对本次的 HLO。`work/run/16/flat.batch.hlo.txt` 与 `work/run/n16.json` 要来自同一个进程。独立分片与分配实验也请先按第三节运行。

```bash
python ../../guide/lab/collect.py work/first work/run t-=work/torch r-radii.json=work/radii/result.json mesh.json=work/mesh/mesh.json buffer.json=work/buffers/report.json
```

可选的单卡实验结束后，追加 `python ../../guide/lab/collect.py work/first d-=work/card g-radii.json=work/radii-card/result.json device.json=work/window/diagnosis.json`。不同种子各用独立目录。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-bridge4-json"></a>`bridge4.json` | [sweep.py](sweep.py) |
| <a id="data-bridge8-json"></a>`bridge8.json` | [sweep.py](sweep.py) |
| <a id="data-buffer-json"></a>`buffer.json` | [正文中的对照](../README.md) |
| <a id="data-d-port8-json"></a>`d-port8.json` | [正文中的对照](../README.md) |
| <a id="data-device-json"></a>`device.json` | [正文中的对照](../README.md) |
| <a id="data-g-radii-json"></a>`g-radii.json` | [radii.py](probes/radii.py) |
| <a id="data-mesh-json"></a>`mesh.json` | [mesh.py](probes/mesh.py) |
| <a id="data-n16-json"></a>`n16.json` | [sweep.py](sweep.py) |
| <a id="data-n4-json"></a>`n4.json` | [sweep.py](sweep.py) |
| <a id="data-r-radii-json"></a>`r-radii.json` | [radii.py](probes/radii.py) |
| <a id="data-upstream-json"></a>`upstream.json` | [upstream.py](upstream.py) |
