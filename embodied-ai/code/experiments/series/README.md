# 导论与 RLinf 实验手册

[← 实验索引](../../README.md) · [导论](../../../book1-embodied-ai-intro/实验与符号.md) · [RLinf](../../../book2-embodied-rl-rlinf/实验与符号.md) · [参考记录](../../results/series/)

从 `embodied-ai/code` 目录运行。保留 Python 断言。重测时使用独立副本，以便和随书记录比较。

## 一　无网络、无加速卡

```bash
python -S replay.py A B
```

这条命令使用 Python 3.12 标准库，在临时副本中核对 19 组实验，共 30 次调用。核对的是保存记录和算例，不会重新训练模型或测量延迟。

建议先找一组能自己算完的问题。下面五条选择了五种不同的证据。

```bash
python experiments/series/L07_两步抓取.py --records
python experiments/series/L17_推理响应.py --records
python experiments/series/L19_读设备时间线.py --records
python experiments/series/L19_复核优化结果.py --records
python experiments/series/L19_更快学会了吗.py --records --extended
```

| 如果想判断 | 首先打开 | 复核的边界 |
|---|---|---|
| 同一成功应归给哪些位置 | [八次真实采样](L12_八次真实采样.py)与 [成员 0](../../results/series/libero/member0.json) | 行为已经记录，执行步数按反馈计算 |
| 组内全同分时梯度为何消失 | [固定批对照](L13_真实轨迹更新对照.py)与 [按轨迹归约](L13_按轨迹归约.py) | 真实采样分数，另加可训练的 256 维偏置。91 步分界只用于测试 |
| 昇腾上哪段能提前 | [设备轨迹](../../results/series/oft-trace.json.gz)与 [无分析器窗口](../../results/series/profile-plain.json) | 独立测量。区间并集只含指定轨道事件 |
| 批量整理是否错行 | [保序与梯度](L19_保序与梯度.py) | 先验图像摘要，再验梯度，故意错接优势 |
| 实际模型能否控制相同场景 | [闭环复查](L19_闭环复查.py)与 [逐对结果](../../results/series/L19.json) | 仿真世界、单任务同初态、八个采样种子 |
| 更快处理是否更早学会 | [原预算](../../results/series/L19-learning.json)与 [延长实验](../../results/series/L19-learning-extended.json) | 小模型更新和配对随机过程真实执行，时钟为教学赋值 |

`--records` 只用于确实提供这一开关的脚本。有的会从原始区间或采样重新计算，有的只检验已保存的硬件返回与手算值。首册 L01～L03、L05、L06 在临时副本中重新生成汇总。L04 读取模拟结果。L15 和最后的两步训练可以完整重跑教学过程。`replay.py` 源码列出了选择入口的规则。

## 二　第一册的数据和模型实测

两种数据格式的版本、分片和对齐误差见 [L02 复核说明](L02-数据与供数复核.md)与[取数清单](../data.lock.json)。若需完整的双相机输入，请先按[基础实验说明](../README.md)重建每台相机的 135 张 PNG。

```bash
bash common/setup.sh
source common/env.sh
python -m pip install mujoco==3.5.0
python experiments/series/L04_运动与观测.py
```

主机若需从头生成首册的供数结果，按基础实验说明执行 `fetch.py`、`audit.py`、`benchmark.py` 等。SmolVLA 采用独立 `.envs/model`，参考 [推理依赖](../../requirements/model-requirements.txt)。本版 L01～L06 使用的硬件记录已经随书提供。不同 CPU、解码器版本、并发和页缓存会改变测量结果，重测时保存独立记录。

## 三　重建 RLinf 源码和工作环境

以下为在相同或兼容宿主环境上重建的路径。工作区内创建覆盖环境，不会安装驱动或修改系统 Python。宿主为 Linux AArch64、Python 3.12.13、CANN 9.2.1、Ascend 950DT。使用 PyTorch 2.10.0+cpu、torchvision 0.25.0+cpu、torch-npu 2.10.0.post7、Ray 2.48.0。宿主已有 NumPy 1.26.4、SciPy 1.17.1、Pillow 11.2.1、safetensors 0.8.0、einops 0.8.2、pydantic 2.14.1 等。`rl` 使用宿主 Transformers 5.14.1，`rig` 指向单独锁定的 OFT 分支。环境脚本会检查关键宿主库，标准库复核不依赖它们。

```bash
source common/env.sh
python common/series/fetch_sources.py
bash common/series/bootstrap.sh rl
source common/series/rl.sh
```

[源文件检查](../../common/series/fetch_sources.py)使用公开归档，按 SHA-256 验证后解开，核对 [RLinf 锁文件](../../fixtures/series/rlinf.lock.json)中 31 个入口，并检查书中所引用的固定提交文件和行号范围。固定提交为 `de879c8daed75df08157164ae4312b4a0f8082aa`。源码、缓存和下载均留在 `.cache/series`。如上游改变归档字节，脚本会停止供核对。仅希望阅读代码时，执行前两行即可。

`rl` 与 `rig` 是两个 `--system-site-packages` 环境，继承加速器软件栈。Hydra 使用 antlr4-python3-runtime 4.9.3，宿主上与实验无关的 latex2sympy2-extended 要求另一版本。OFT 还使用推理所需的独立 tokenizers、peft 和 hub 版本。不要把这些覆盖包直接装进其他工程的公共环境。读者在空白系统上需先取得与硬件匹配的宿主软件栈。脚本不承诺在任意裸机上安装完整 RLinf 训练集群。

### 从算法接口到训练与推理调用

下列 L13 真实轨迹更新及 L19 保序实验需要先完成第四节的采样与重算，其他命令按需选择。以下命令在已执行 `source common/series/rl.sh` 的终端运行。书中使用的配置与计算函数都来自固定提交。Runner 实验用工作组替身记录调用顺序，Channel 是本地实现，SGLang 与 PhyAI 适配器测试使用构造的响应，没有向外部服务提交任务。

```bash
python experiments/series/L07_两步抓取.py
python experiments/series/L08_边界与裁剪.py --npu
python experiments/series/L09_组内比较.py --npu
python experiments/series/L10_动作与路径.py
python experiments/series/L11_配置与资源.py
python experiments/series/L11_调度次序.py
python experiments/series/L11_按键收发.py
python experiments/series/L12_轨迹重组.py
python experiments/series/L13_真实轨迹更新对照.py --npu
python experiments/series/L13_按轨迹归约.py --npu
python experiments/series/L14_半次权重发布.py
python experiments/series/L15_排程与滞后.py
python experiments/series/L16_双卡分桶.py 2 3
python experiments/series/L16_双卡分片更新.py 2 3
python experiments/series/L17_推理响应.py
python experiments/series/L18_两份相同动作.py
python experiments/series/L18_两种学习目标.py --npu
python experiments/series/L19_注意力掩码.py --npu
python experiments/series/L19_保序整理.py
python experiments/series/L19_保序与梯度.py --npu
python experiments/series/L19_更快学会了吗.py
python experiments/series/L19_更快学会了吗.py --extended
```

带 `--npu` 的行去掉该参数可只做 CPU 分支。L14 的第二部分需要本地编号 1，L16 用两个可见设备编号，示例为 2 和 3。其他 NPU 单卡实验主要用编号 0。按本机实际可用设备选择，设备名字与物理编号的对应见第二册第 20 章。L16 采用 HCCL，L14 是本地回调。L12 重组使用随书的八个成员。涉及 L13 和 L19 的真实观察和分数时，请先完成第四节，生成 `data/rlinf/probe`。重采集后应沿依赖顺序重算。尤其注意重新计时会改变旧汇总，需在独立副本执行 `python experiments/series/L19_复核优化结果.py` 更新对照。

## 四　让真实模型接管仿真

在上一节已建立 `rl` 后，准备 CPU 离屏渲染用 OSMesa。在本机 Ubuntu jammy 的 arm64 环境可使用 `python common/sim_deps.py`，依赖可用的系统包索引，只将校验过的库解包到本地 `.envs/simlibs`。系统已提供这些库时可使用现成环境。随后执行下列命令。

```bash
source common/env.sh
bash common/series/bootstrap.sh rig
source common/series/rig.sh
python experiments/series/rig.py
python experiments/series/取回OFT权重.py
python experiments/series/OFT_单次交互.py
```

[场景清单](../../fixtures/series/libero-assets.lock.json)包含 585 项，约 405 MiB。[模型清单](../../fixtures/series/oft.lock.json)指定 Haozhan72/Openvla-oft-SFT-libero-spatial-traj1 提交 39e5240e879c80b6cda6b3a83763dad717f5c05d。bootstrap 只取模型小文件和场景，`rig.py` 检查处理器、任务与两路图像。完整权重另需约 15 GiB，并为分片合并留出临时空间。取数脚本逐文件核验 Git 对象或 LFS 的 SHA-256，可续取。程序使用本地类和 safetensors，未启用权重仓库的远程 Python 代码。公开权重和数据沿用各自来源的使用条件。

实际模型路径指向固定提交的 OpenVLA-OFT 与它的 Transformers 分支。[环境准备程序](../../common/series/rig_paths.py)只挂接前向所需的 Prismatic 模块，并从原定义处重新导出同一个 NormalizationType，省去 TensorFlow 数据管线。使用 rlinf-libero 0.1.3、robosuite 1.4.1、MuJoCo 3.3.7 与 NumPy 1.26.4，和首册滑块实验分开。

### 重新测量与续跑

随书保留八个成员的紧凑记录和初始物理状态。真实采样与固定轨迹重算生成图像、状态和分数，供后续实测使用。重采时在独立副本内先执行下面的备份步骤，续跑时跳过备份。

```bash
mkdir -p .cache/series
backup=$(mktemp -d .cache/series/original.XXXXXXXX)
mkdir -p "$backup/libero"
mv results/series/libero/member*.json "$backup/libero/"
mv results/series/render results/series/online "$backup/"
if [ -d data/rlinf/probe ]; then mv data/rlinf/probe "$backup/"; fi
```

```bash
source common/series/rig.sh
python experiments/series/L12_八次真实采样.py
python experiments/series/OFT_固定轨迹重算.py
python experiments/series/L19_策略时间线.py
python experiments/series/L19_读设备时间线.py
python experiments/series/L19_减少无消费的渲染.py --probe
python experiments/series/L19_减少无消费的渲染.py
python experiments/series/L19_闭环复查.py
source common/series/rl.sh
python experiments/series/L12_轨迹重组.py
python experiments/series/L13_真实轨迹更新对照.py --npu
python experiments/series/L13_按轨迹归约.py --npu
python experiments/series/L19_保序整理.py
python experiments/series/L19_保序与梯度.py --npu
python experiments/series/L19_复核优化结果.py
```

切回 `rl` 时脚本恢复最初的 PYTHONPATH 和动态库路径，按需求也可另开终端。各脚本按出版时固定案例做断言。若重采样产生新的长度、成功或像素，先保留差异并检查软件与输入版本，随后再决定是否为新实验定义新阈值。不要把额外的分支运行混入旧基线。完整微调、跨机训练、真机机器人和全套 LIBERO 成功率不在这份实测记录中。
