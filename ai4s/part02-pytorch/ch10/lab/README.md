# 第 10 章实验手册

[返回本章](../README.md) · [全书实验指南](../../../guide/experiments.md)

命令从 `ch10/` 目录执行。使用新目录保存输出，保留 Python 断言。

先尝试把会通过 `gradgradcheck`、却让参数收到 90 的程序找出来。暂时只读[逐项参照](oracle.py)，用三条消息算一次正确值，再去看[三种反向](rows.py)。最后让同一个请求跨过编译分区，检验你对“哪一行先执行”的判断。

## 复现 CPU 记录

作者使用 Linux AArch64、Python 3.12、PyTorch 2.10.0+cpu、NumPy 1.26.4 和单线程。纯列表程序不需要安装包。建议使用与当前主机相符的 CPU 轮子和[版本约定](requirements.txt)。默认命令不加载外置设备插件。可选的两个开关分别编译 C++17 扩展以及运行 CPU Inductor，实测编译器 g++ 11.4，另需匹配的 Linux 开发环境。C++ 直接链接当前 PyTorch，不依赖预存共享库。

在 ch10 下，选择没有用过的输出目录。可先用以下命令把解释器、缓存和中间文件限制在自己的项目内。已有环境可跳过安装。

```bash
mkdir -p .work/cache .work/tmp .work/home
export HOME="$PWD/.work/home" TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv .work/python
.work/python/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r lab/requirements.txt
.work/python/bin/python lab/run.py trial

.work/python/bin/python lab/run.py full_trial --cpp --inductor
```

[run.py](run.py) 将每项试验分到不同进程，指定独立编译缓存。请保留断言。重放在相同构建上严格比较图、报错类别、部分文本和执行路径。换构建出现差异时，先看是哪一条断言失败。旧构建上的失败用例在新版本通过也值得报告。编译器生成的文件名和计时值无需逐字重现。

## 从现象往回查

| 先看 | 再看 | 应能解释的变化 |
|---|---|---|
| [五份输入](../../../part04-cann-and-kernels/ch26/lab/fixtures10.json) | [有效与拒绝集](bounds.py) | 同一项何时可以返回副本，何时不能返回输入本身 |
| [检查矩阵](#data-tests-json) | [具体目标](testing.py) | 两倍反向为什么只在部分检验里暴露 |
| [同一个共享标量](shared.py) | [图内外两条路径](#data-shared-json) | 为什么更换求导节点仍然得到同一份错误梯度 |
| [假实现](shapes.py) | [两种步幅](#data-shapes-json) | 数值不可见时可以检查哪些性质 |
| [两种切分](partition.py) | [生成代码与次序](#data-compiled-json) | 区分提前构造、实际报错和人为中断 |
| [调用者计划](plan.py) | [修订与形状保护](#data-plan-json) | 外表相同的两次请求何时必须重新准备 |
| [CPU 注册](row_cpu.cpp) | [构建和导数](extension.py) | C++ 只负责哪部分，哪一部分依然共享 |
| [力的反例](force.py) | [原始结果](#data-force-json) | 力与损失正确时参数梯度为什么仍会错 |

[观察器](observe.py) 查复制与父事件。[计时程序](compare.py) 独立运行，保存首次观测、准备时间、每轮顺序、原始微秒、同轮配对差和中位数。默认六条路线，加 `--cpp` 后七条。每个组预热三轮，交错 21 轮。`train` 仅计前向与一次向量回传。执行次序使用不同随机种子，重放可指定 `--seed`。在未验证的输入上不要单独调用 `native`、`composite` 或 `from_ids`。

## 设备边界

[后端查表](backend.py) 在作者另一个带 torch_npu 2.10.0.post7 与 TorchAir 的环境完成。离线 GE 构图依赖相应版本的内部接口，CPU 默认重跑只查[存档](#data-backend-json)及三个源文件摘要。无 CUDA 或 NPU 的设备数据。

[设备探针](device.py) 可以对已分配的设备分别运行。命令形式为 `python lab/device.py cpu prepared result.jsonl`。把 cpu 换成实际已分配的 `cuda:0` 或 `npu:0` 等编号，每次选 prepared、composite、native 中的一条并使用新的结果文件。在 CPU 上前两条完成三项校验。最后一条可能在二阶处抛异常，保留标准错误与最后一条进入记录。不要把失败当作耗时样本。脚本在各阶段同步并读回，便于定位失败，不能用作稳态计时。值相符也不能排除主机回退，需要另留同一请求的设备活动与传输证据。

带着[给第 26 章的交接](contract26.md)离开实验室时，应能在没有这份实现的情况下算出答案，并说清还要再拿到哪些平台证据。

## 正文读数与实验输出

以下是正文采用的文件名。先按上方步骤运行相应实验，再查本次输出。点击程序名可查看采集或计算过程。仅用于展示的历史观测以正文的数值、图和条件为准。

| 文件 | 对应程序或阅读位置 |
|---|---|
| <a id="data-backend-json"></a>`backend.json` | [backend.py](backend.py) |
| <a id="data-bounds-json"></a>`bounds.json` | [bounds.py](bounds.py) |
| <a id="data-compiled-json"></a>`compiled.json` | [run.py](run.py) |
| <a id="data-events-json"></a>`events.json` | [run.py](run.py) |
| <a id="data-fixtures-json"></a>`fixtures.json` | [run.py](run.py) |
| <a id="data-force-json"></a>`force.json` | [force.py](force.py) |
| <a id="data-graphs-json"></a>`graphs.json` | [run.py](run.py) |
| <a id="data-plan-json"></a>`plan.json` | [plan.py](plan.py) |
| <a id="data-shapes-json"></a>`shapes.json` | [shapes.py](shapes.py) |
| <a id="data-shared-json"></a>`shared.json` | [shared.py](shared.py) |
| <a id="data-tests-json"></a>`tests.json` | [run.py](run.py) |
| <a id="data-timing-json"></a>`timing.json` | [run.py](run.py) |
