# 第 29 章实验手册　什么时候可以不交换

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch29/` 目录执行。使用新目录保存输出，保留 Python 断言。

先重放十格，再只改一项条件。临时文件和采集目录请给新名字。程序拒绝复用旧的结果目录。下文在仓库中的 ch29 下启动，以 Linux、aarch64、Python 3.12、四个以上可用 CPU 核为例。全程仅有合成输入。

## 一　把两条接缝复现出来

在普通主机上建立可丢弃的读者环境。本章使用与解释器安装在一起的 MPICH 和 mpi4py。先设置这些目录，也让临时目录、软件缓存都在工作区。

```bash
mkdir -p work/{home,tmp,cache,logs}
export HOME="$PWD/work/home" TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
export XDG_CACHE_HOME="$PWD/work/cache" PIP_CACHE_DIR="$PWD/work/cache/pip" PYTHONPYCACHEPREFIX="$PWD/work/cache/py"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv work/host
p="$PWD/work/host/bin/python"
env -u PYTHONPATH "$p" -m pip install -r lab/requirements.txt
env -u PYTHONPATH PATH="$PWD/work/host/bin:$PATH" "$p" lab/run.py work/quick --only strip corner
```

打开 work/quick/strip.json。查 cases 下的 5/sync、5/seal2、5/oldflux、5/cache，每项找索引 1。先盖住 wire，按两格答案反推左右两端各自扣下与加回的量。再看 wire 的收发、实际使用与时间版本。角点程序用四进程，查 pulse 下每一端的 traffic。第二种输入 pattern 再验一次。同一原型还可以直接用 `work/host/bin/mpiexec -n 2 "$p" lab/strip.py work/extra.json` 运行。

做完整的普通主机实验，用下列命令。首次安装的 torch 在本机是 2.10.0 CPU 构建，其他架构选择相应的官方 CPU 轮包。每组都启动新进程，进程组通过本机文件会合，使用回环网卡。

```bash
env -u PYTHONPATH PATH="$PWD/work/host/bin:$PATH" "$p" lab/run.py work/local
```

|记录|起点|一次可以推翻判断的变化|
|---|---|---|
|strip、corner|一维两帧、二维两个方向|错用旧值，漏斜角|
|progress|MPICH 实际调用，固定 65536 列|只改可提前求值的内部行数，另看最后一次等齐|
|ten|十点，点 5 的回程 2.25|换坐标但不改一端发送表，或者只丢一个方向的贡献|
|adjoint|两帧有权重，初值 5 的导数 18|改为一次借两行，核一包 [12.625,1]|
|advance|八条两帧路线，每个形状一个完整参考|整块、拆开、切片、拷贝与两种通信后端分别换|
|layer|四种形状，固定权重与两层结果|把 128 到 512 换成 2048 到 16|
|traincheck|弱引用和显式诊断|只在有限的独立试验保留原输出，正式计时关闭记录器|
|groups|世界进程 1 与 3 组成的子组|两个方向长度不同，观察返回对象数量与最后结果|

时钟允许变。代码、实验形状、参考结果、记录数、版本特有的观察有明确断言。换版本后若不满足，先核实际分支，保留环境差异。单独运行书中的 Python 片段可用 `PYTHONPATH="$PWD/lab" "$p"` 打开解释器。

## 二　实装 PhysicsNeMo 入口

这条路可选。给 2.2.2 的两个附加依赖集合单独的安装位置。下列清单只覆盖本章进入 halo_padding 的 CPU 探针，不代替全模型训练环境。

```bash
mkdir work/pn
env -u PYTHONPATH "$p" -m pip install --no-deps --target work/pn/extra -r lab/physics.txt
env -u PYTHONPATH "$p" -m pip install --no-deps --target work/pn/cloud -r lab/cloud.txt
env -u PYTHONPATH "$p" lab/run.py work/library --official work/pn --only official
```

查两种宽度下 a2a 的正向分派与两次反向。再区分 p2p 的配置拒绝和设备检查。只对实际走过的分支作结论。GPU 设备上的可用性、编译图和性能需在相应环境另验。

## 三　四进程 PETSc 交叉检查

已有以相同 MPI 编译的 PETSc 3.26.2 实数共享库、源树和架构目录时直接用该树。否则在本实验目录下载并核验[源码包](https://pypi.org/project/petsc/3.26.2/)，使用本机的 C 编译器和 GNU make。配置过程还会取得 f2cblaslapack 源码。这里在子 shell 里临时切换 Python 与 MPI，不影响后面设备端的解释器。

```bash
(
set -eu
export PATH="$PWD/work/host/bin:$PATH"
unset PYTHONPATH
curl -fL https://files.pythonhosted.org/packages/53/c5/4c2bb500d7a95ac28aac0e93a1f7c598ec5970078eb632607fb60901171b/petsc-3.26.2.tar.gz -o work/petsc.tgz

tar -xzf work/petsc.tgz -C work
export PETSC_DIR="$PWD/work/petsc-3.26.2" PETSC_ARCH=arch-lesson
(
cd "$PETSC_DIR"
python configure --with-cc="$(command -v mpicc)" --with-cxx=0 --with-fc=0 --with-debugging=1 --with-shared-libraries=1 --with-x=0 --with-make-np=4 --download-f2cblaslapack
make -j4 all
make check
)
bash lab/petsc.sh work/grid

)
```

STAR 和 BOX 的标记数由 events.txt 保存。C 端坐标采用数组的行、列顺序，xy 记录本端起点的列、行。point44 只在持有它的一端记录真实值，其他地方用 −1 标记。角点程序的未更新标记不用于求值。

## 四　昇腾通信与采集

使用已经加载运行库的开发环境。本次设备为同机 Ascend950DT_9582，PyTorch 2.10.0+cpu，torch_npu 2.10.0.post7，CANN 9.2.1。`python` 此时是带 torch_npu 的解释器，`p` 仍是上面普通主机的解释器。保留 NPU 运行库的路径。将 ASCEND_RT_VISIBLE_DEVICES 设置为分配给你的两个或四个空闲物理编号，以逗号分隔。本次是 4、5 和 4 至 7。双卡项目用其中前两个。四卡才启动 device_groups。换一种设备需要重看适配层分支。没有采集权限可用 --only 选择 device_ten、device_advance、device_adjoint、device_traincheck、device_layer。

```bash
export ASCEND_WORK_PATH="$PWD/work/ascend" ASCEND_CACHE_PATH="$PWD/work/cache/ascend"
export ASCEND_PROCESS_LOG_PATH="$PWD/work/logs/ascend" ASCEND_SLOG_PRINT_TO_STDOUT=1
python lab/run.py work/board --npu --seed 291
```

用新的目录与 --seed 292 取得另一套交错次序。device_advance 和 device_layer 的 samples 逐轮先给主机提交时间，再给设备同步完成时间，单位微秒。timeline 是另起进程的采集。它可能没有完整的通信子任务。正文同时保留第二条采集路径，在相同两张设备上只选相应的两个编号，再执行下列命令。

```bash
python lab/detail.py work/detail 291 2 --npu
```

发送字节没有核齐时 identified 为空，不能填成零。独立的诊断计时不用于挑最快程序。随书 detail.json 是相应的 result.json。换种子后顺序会改变，先查窗口中的 job、height 和 cols。

## 五　提交评审

用 `env -u PYTHONPATH "$p" lab/review.py` 重算两层门槛。要用自己的计时，读入两次独立的 device_layer.json，再把这两份字典作为列表交给 gate。先确认输入、两帧、峰值口径和精度。它只处理实测形状和两个已知候选。

同步、计数和耗时的日志可以帮助复查，但签字时要回到第一位真正读到这行的算子。若它用的版本错了，任何更短的时间都不能改变这一点。

## 用两轮新测量评审

本章的候选选择程序按相同逻辑名读取两轮数据。将两次独立实验的输出分别整理到 `work/first/` 和 `work/second/`。多组程序写入不同目录时，按[实验指南](../../../guide/experiments.md)合并文件名。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-adjoint-json"></a>`adjoint.json` | [adjoint.py](adjoint.py) |
| <a id="data-corner-json"></a>`corner.json` | [corner.py](corner.py) |
| <a id="data-detail-json"></a>`detail.json` | [detail.py](detail.py) |
| <a id="data-device-adjoint-json"></a>`device_adjoint.json` | [adjoint.py](adjoint.py) |
| <a id="data-device-advance-json"></a>`device_advance.json` | [advance.py](advance.py) |
| <a id="data-device-groups-json"></a>`device_groups.json` | [groups.py](groups.py) |
| <a id="data-device-layer-json"></a>`device_layer.json` | [layer.py](layer.py) |
| <a id="data-device-ten-json"></a>`device_ten.json` | [ten.py](ten.py) |
| <a id="data-device-traincheck-json"></a>`device_traincheck.json` | [traincheck.py](traincheck.py) |
| <a id="data-groups-json"></a>`groups.json` | [groups.py](groups.py) |
| <a id="data-official-json"></a>`official.json` | [official.py](official.py) |
| <a id="data-petsc-json"></a>`petsc.json` | [run.py](run.py) |
| <a id="data-progress-json"></a>`progress.json` | [progress.py](progress.py) |
| <a id="data-strip-json"></a>`strip.json` | [strip.py](strip.py) |
| <a id="data-ten-json"></a>`ten.json` | [ten.py](ten.py) |
| <a id="data-timeline-json"></a>`timeline.json` | [timeline.py](timeline.py) |
