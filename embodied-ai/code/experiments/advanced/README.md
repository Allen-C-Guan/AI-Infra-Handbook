# 推理、算子、仿真与评测实验手册

[← 实验索引](../../README.md) · [前两册和宿主条件](../series/README.md) · [基础测量](../README.md)

**重采输入。** 离线复核已包含所需的小样本。若要重新测量，L21、L35、L41 和 L49 的 OFT 路径需先按[前两册手册第四节](../series/README.md)运行 L12 与固定轨迹重算，重建 `data/rlinf/probe`。用到完整相机逐帧输入、视频或原始分片时，先按[基础测量](../README.md)运行取数与审计。下文各组可单独查阅。

从 `embodied-ai/code` 目录运行。离线重算只用 Python 3.12 标准库，读取随书记录。按章传入编号可以只检验选读部分，按单册传入字母会检查整册。关闭 Python 优化模式，保留断言。

```bash
source common/env.sh
python -S replay.py C01 C02 C03
```

**如何区分实测和复核。** 每章说明硬件、模型版本、入口、输入、形状、时钟和推论范围。`--records` 重算教学模型或核对硬件明细，不能替代在读者机器上重新采集。复测在独立副本内完成，保留出版记录供比较。脚本从代码目录读取数据，下载、虚拟环境、运行缓存和临时目录都放在项目内。主机已有的驱动和运行时沿用不变，环境脚本详见前两册实验手册。测量的时间、误差和随机结果可能因软件版本与硬件变化而不同。

## 第三册　具身智能推理引擎原理与架构

### L20～L22　请求、动作与视频

- L20 基于第二册保留的 `results/series/libero` 和 `online` 各八位成员的逐块环境时间，服务时刻来自离散事件推演。脚本不带参数即可从头计算。
- L21 使用两套互相隔离的环境。LeRobot 0.5.1 对应提交 1396b9f，SmolVLA 使用导论中的第 55 帧。OFT 使用第二册固定 RLinf 版本和成员 0 第一块，取回约 15 GiB 权重的路径见前两册手册。投影时间只含独立线性层。
- L22 的形状计算只需 [模型配置字段](../../fixtures/advanced/cosmos-specs.json)，不下载 Cosmos 3 权重。重做组件实验时，脚本从指定源码文件抽取已核对 SHA-256 的函数，给予所需的最小上下文，调用其原始逻辑。小张量验证补齐与还原，可见性反例是自行构造的注意力测试。没有启动 vLLM-Omni 服务。

```bash
source common/env.sh
python experiments/advanced/L20_谁产生下一次请求.py
python common/advanced/upstream.py vla
python common/advanced/upstream.py omni
python common/advanced/cosmos_specs.py
```

已配置导论 SmolVLA 环境和示范数据后，在新的终端运行第一组。配置 OFT、RLinf 后在各自的终端运行后两组。每个括号是独立的子进程环境。

```bash
(source common/model.sh && python experiments/advanced/L21_动作块里有几次前向.py --smol)
(source common/series/rig.sh && python experiments/advanced/L21_动作块里有几次前向.py --oft)
(source common/series/rig.sh && python experiments/advanced/L21_输出投影.py)
(source common/series/rl.sh && python experiments/advanced/L22_从视频到位置.py --npu)
```

### L23～L27　服务、引擎与阶段

先用 `python -S replay.py C04 C05 C06 C07 C08` 复核归档。以下步骤用于真正重新执行。源码方法实验先运行取回脚本读取锁定的公开 GitHub 提交，检查文件摘要与行号。未启动整个引擎集群。核对函数时按名称从固定版本提取对应的 Python 定义，跳过未使用的包级初始化。手工构造的运行环境在各脚本中逐项列出。

```bash
source common/env.sh
python experiments/advanced/L23_两间房的服务.py
(source common/model.sh && python experiments/advanced/L23_把两张图合到一起.py)
python common/advanced/upstream.py vllm
python -S experiments/advanced/L24_下一轮谁进来.py
python common/advanced/upstream.py sg
python common/advanced/upstream.py phy
(source common/series/rl.sh && python experiments/advanced/L25_一棵树和两张图.py)
(source common/series/rl.sh && python experiments/advanced/L26_两种布局.py --npu)
(source common/series/rl.sh && python experiments/advanced/L26_是谁选了这一步.py --npu)
python common/advanced/upstream.py omni
python -S experiments/advanced/L27_组件与阶段.py
```

- L23 的两个程序分别运行状态机故障注入与单进程 SmolVLA 双输入服务。位置为导论第 55、90 帧，输入从预先准备好的观察字典起算。没有外部网络请求。
- L24 执行 vLLM 的块元数据与队列类、请求命中上限函数。连续批与抢占时间来自单独的调度模型。L25 使用本机 `msgspec 0.22.0`、torch，执行 SGLang 的分段键、媒体身份、匹配、插入和锁引用逻辑。设备分配由整数代替，事件回调不连接外部进程，路由部分为教学对照。
- L26 的两个 Python 计算程序使用 PyTorch，`--npu` 额外在昇腾执行。布局实验的成员、特征张量是合成的。转移试验只取原始循环和归约的函数主体，速度、选步和价值输出均可控，未执行整套策略网络或完整训练。
- L27 的声明来自模型流水线定义，局部执行配置检查和步数选择。两张卡的排程由脚本计算，1 GiB 的条件来自 L22 的长度预算，时间和有效带宽是教学值。

**ApxInf 原生 CPU 对照。** 需要 Rust 工具链，本文使用 1.95.0 与 Cargo 锁定依赖。`SERIES_RUST_BIN` 指向已安装的真实工具链 bin 目录，脚本将构建、注册表和归档置于本地。若 cargo 已是可直接执行的工具而非 rustup 代理，可省略 export 行。初次需联网取回公开源代码及依赖。使用 CPU 标量回退和上游极小合成权重，无需 GPU 或 BLAS 安装。

```bash
source common/env.sh
python common/advanced/upstream.py apx
export SERIES_RUST_BIN="$(dirname "$(rustup which cargo)")"
source common/advanced/rust.sh
python experiments/advanced/L26_ApxInf参考路径.py
```

若 `source common/env.sh` 改变了 rustup 查找目录，可在进入隔离环境之前记录实际的工具链路径，并直接设为 `SERIES_RUST_BIN`。L26 的 Rust 脚本先检验 ApxInf 归档 SHA-256，再跑 `cpu_pi05` 集成目标及库内 `cpu_pi05::` 子集，记录名称、编译器和结果。

### L28～L31　异构负载、双卡与版本切换

```bash
source common/env.sh
python -S replay.py C09 C10 C11 C12
python -S experiments/advanced/L28_尾部在等谁.py
python -S experiments/advanced/L29_把一张卡留给两种生成.py
(source common/model.sh && python experiments/advanced/L29_中途让出动作专家.py)
(source common/series/rl.sh && python experiments/advanced/L30_交换位置和头.py 2 3)
(source common/series/rl.sh && python experiments/advanced/L30_条件接力.py 2 3)
python common/advanced/upstream.py phy
python -S experiments/advanced/L31_一半的新权重.py
(source common/series/rl.sh && python experiments/advanced/L31_错用另一份旧概率.py --npu)
```

L28 的时钟模型将 L23 的单、双条时间取整，和 L20 的环境节奏结合，未将另一份策略实际接进仿真。复测 L23 若得到了新时长，这条曲线也会随之改变。L29 保留合成时间线和真实的 950DT 上不同步数的 SmolVLA 切换试验。后者只在两个独立请求间更换执行次序，未使用设备内核抢占。

L30 的两个数字为本机两个不同的可见 NPU 编号。运行时需要参与者能用 HCCL 组成同一通信组、共享本地文件系统。真实交换使用合成张量与 CPU 对照，广播窗口写入和检查填充值，用时按两端较慢一方统计。L31 的状态机试验抽取原引擎控制方法，使用故障可控的小型入口。旧量对照读取第二册的 95 块分数、动作索引与同一份受控评分，CPU 和 NPU 都只更新假设的输出偏置所需的梯度。

### L32～L34　迁移、自动调优与混合服务

L32 有三种层次。先读当前包与静态语法，另取固定 vLLM-Ascend 公开源码的一处有残差归一化方法，最后才启动本机安装的 vLLM 小语言模型。后者依赖已与宿主匹配的 vLLM 0.30.0+empty 与 vLLM-Ascend 0.30.0rc2.dev219+g3dda2fc79。本机工作树对应 ced6857 和 3dda2fc，与讲解所固定的较新提交不同。只在本地随机初始化两层 Qwen3，权重约 12 MiB，直接使用词元，跳过分词器并显式传停止条件。可能出现缺少分词器的提示，不能将这条路径当作文字处理通过。该脚本使用本地 NPU，默认宿主可见编号 0；可用 SERIES_DEVICE 切换。L32 的图测试另用直接 torch-npu 调用。

```bash
source common/env.sh
python common/advanced/upstream.py vla
python common/advanced/upstream.py ascent
(source common/series/rl.sh && python experiments/advanced/L32_迁移清单.py && python experiments/advanced/L32_第一处差异.py)
(source common/advanced/serve.sh && python experiments/advanced/L32_微型语言服务.py --build && python experiments/advanced/L32_微型语言服务.py)
```

L33、L34 在导论的 LeRobot 0.5.1 与 SmolVLA 环境中各次启动独立进程。请把下列示例设备 4 替换为实际有权使用的可见卡。普通和图执行都从已驻留设备的输入字典、噪声开始，图需更新每次请求的前缀。模型包仅在当前实例内调整固定掩码建立位置，不改安装目录。首次记录和新进程复测分开，最终代码都显式保留掩码。旧版本丢失持有者时的失败记录保留在 [初次测量](../../results/advanced/L34-before.json)，没有要求读者主动读取已经失效的设备地址。验证用弱引用及主动回收检查寿命，前缀内容错误另有对照。

```bash
source common/model.sh
export ASCEND_RT_VISIBLE_DEVICES=4
python experiments/advanced/L33_用保留帧检验图选择.py
python experiments/advanced/L33_用保留帧检验图选择.py --repeat
python experiments/advanced/L33_选择有多可靠.py
python experiments/advanced/L34_策略与视频代价.py
python experiments/advanced/L34_两类到达.py
python experiments/advanced/L34_交错实跑.py
python experiments/advanced/L34_交错实跑.py --repeat
```

图执行脚本与 [action_graph.py](action_graph.py) 放在同一目录。每次复测会更新当前副本的汇总，硬件时间与获选参数均可能不同。按章核对原版数值时使用未经改动的仓库副本。L34 的 36 个后台订单以重复全注意力和残差更新为替代负载，两个进程的单卡实跑会保留每段事件和迟到案例。只有这两项单卡混合方式实跑，其他部署对照由按微秒排程得到。

**第四册的起点**　第三册选择模型形状的依据见前述 OFT 和 SmolVLA 记录。算子例同时记录执行和设备边界。重做设备测试应保留先修的模型权重、处理器与控制记录，独立的受控形状实验不要求重新训练策略。

## 第四册第一篇　从完整策略还原设备问题

```bash
source common/env.sh
python -S replay.py D01 D02 D03
```

L35 的压缩时间线位于 [原始记录](../../results/advanced/L35-chrome.json.gz)。采集时在第二册的单相机 OFT 环境里调用实际模型，主线程钩子要求模块没有同名重入。记录文件只保留一个活动步。关联程序逐条读原始事件，核对连接和形状。若更新了采集器，需先检查其命名与时间单位。下列命令会更新当前副本的数据，在独立实验副本中执行。L36 与 L37 仅需本机 PyTorch 和昇腾扩展，设备可见列表按所在机器调整。

```bash
(source common/series/rig.sh && python experiments/advanced/L35_带形状的抓取.py && python -S experiments/advanced/L35_从设备找回形状.py)
source common/series/rl.sh
export ASCEND_RT_VISIBLE_DEVICES=6
python experiments/advanced/L36_矩阵和搬运.py
python experiments/advanced/L36_轮换权重.py
python experiments/advanced/L37_夹爪与梯度.py
```

L36 记录设备事件与主机同步两种时间，重复与轮换试验分开启动，带宽均按有效载荷计算。L37 用标准库重算舍入次序和解析梯度，设备数据来自同一脚本的三个精度分支。每个脚本附加 `--records` 均可在无设备时重核随书记录。


## 第四册第二篇　从向量流水到矩阵分组

```bash
source common/env.sh
python -S replay.py D04 D05 D06
```

L38 和 L39 共用 [Ascend C 设备源码](action.asc) 和[主机封装](action_map.py)。无设备复算分别重建全部 252523 个参考数、检查源文件摘要以及重算 61 组配置的时间和尾部划分。原来使用本机 AArch64、CANN 9.2.1、Ascend 950DT 的 `dav-3510` 编译目标，二进制需在本机工作区重建。[编译命令](../../common/advanced/compile.sh) 产生 `.cache/follow/action/libaction.so`，仅用于同进程、输入合法且不并发改动存储的教学调用。复现原始测量时先在已配置 CANN 的新实验副本中执行下列步骤。

```bash
bash common/advanced/compile.sh
source common/series/rl.sh
export ASCEND_RT_VISIBLE_DEVICES=6
python experiments/advanced/L38_动作内核.py
python experiments/advanced/L39_流水与尾块.py
python experiments/advanced/L40_点积与分组.py
python experiments/advanced/L40_不等长分组.py
```

L40 两支独立实测。前者固定每间 200 个查询，另有改变行数的边界试验。后者改变 16 组的行数分布和特征宽度，比较 `npu_grouped_matmul` 与补齐批乘，显式区分预先排好与需重新收集、还原两种成本。两者都用固定种子生成整数格点，主机参考核对所有有效输出。分组编号与索引预先计算，未覆盖动态建组。


## 第四册第三篇　注意力、时空编码和输入

```bash
source common/env.sh
python -S replay.py D07 D08 D09 D10
```

L41 独立重算分块状态，设备实验另需第二册的单相机策略环境和基准观测。L42、L43 需要固定版本的两个上游源文件，按仓库对象和 SHA 校验，只执行选定辅助函数。L44 使用第一册记录的公开视频轨迹 1283 及 SmolVLA 模型，PNG 热读在 CPU 完成。所有时间均依赖当前系统，重采需与原始记录分开存放。

```bash
source common/env.sh
export ASCEND_RT_VISIBLE_DEVICES=6
python experiments/advanced/L41_合并两块.py
(source common/series/rig.sh && python experiments/advanced/L41_两条注意力路径.py)
python common/advanced/upstream.py omni vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py
python common/advanced/upstream.py diff src/diffusers/models/autoencoders/autoencoder_kl_wan.py
(source common/series/rl.sh && python experiments/advanced/L42_时空旋转.py && python experiments/advanced/L43_接缝与时刻.py)
(source common/model.sh && python experiments/advanced/L44_像素落点.py && python experiments/advanced/L44_双相机到动作.py)
```

L41 的融合计时从已经准备好的合法布尔掩码开始，原查询、键、值来自实际首层，受控矩形另列。L42 使用抽取的 Cosmos3 多轴旋转辅助程序，8 个头的合成输入，未载入视频模型。L43 以实际 Wan 两个类演示接缝，设备时间属于独立的单卷积。L44 的最后一级输出保持动作初始噪声固定，接入不同图像时比较模型返回的 50×7 个数，未接真机。


## 第四册第四篇　空间、物理和交付

```bash
source common/env.sh
python -S replay.py D11 D12 D13 D14 D15
```

L45 首先运行真实 MuJoCo 双相机，第二支程序消费两幅小端 FP32 度量深度图。L46 的固定半径列表在 CPU 逐点查验，NPU 三近邻另用有界的整数网格。L47 先对照模拟器的法向接触与约束行，再独立比较人工构造的局部系数与稠密装配。L48 的 CPU 教学光栅与 NPU 已排序贡献合成有不同的输入边界。它们都可以在现有的各自环境重新测量。

```bash
(source common/sim.sh && python experiments/advanced/L45_相机看桌面.py && python experiments/advanced/L47_碰撞候选.py)
python -S experiments/advanced/L46_邻域与稀疏度.py
python -S experiments/advanced/L48_看得见的前景.py
source common/series/rl.sh
export ASCEND_RT_VISIBLE_DEVICES=6
python experiments/advanced/L45_每点一份矩阵.py
python experiments/advanced/L46_三个邻居.py
python experiments/advanced/L47_稀疏与稠密.py
python experiments/advanced/L48_块合成.py
```

L49 重新加载第一篇的单相机策略，要求具备第二册保存的八条输入及同一权重。下面的每一行 Python 命令都是新进程。第一组和第二组各有自己的原路径对照，不混用两次进程的基线。每一组的 `--repeat` 将写入不同命名的第二份记录，保留独立顺序。测试期间只在单进程串行预测的作用域内拦截指定的注意力入口，不能照搬给并发生产服务。

```bash
source common/series/rig.sh
export ASCEND_RT_VISIBLE_DEVICES=6
python experiments/advanced/L49_放碗策略的注意力.py
python experiments/advanced/L49_放碗策略的注意力.py --repeat
python experiments/advanced/L49_保留精度的候选.py
python experiments/advanced/L49_保留精度的候选.py --repeat
```


运行 `python -S experiments/advanced/L49_相同答案的选择.py` 从四份记录生成评审表。默认优先核对动作与概率，再比较时间与增量峰值。这是回放决策，未在服务中启用自动切换。

## 第五册第一篇　运动、力与接触

```bash
source common/env.sh
python -S replay.py E01 E02 E03
source common/sim.sh
python experiments/advanced/L50_八条命令.py
python experiments/advanced/L51_两段手臂.py
python experiments/advanced/L52_落地的那一步.py
```

第一条 Python 调用离线复算随书记录。其余三条在 MuJoCo 3.5.0 环境中重建模型并更新当前副本，使用内嵌 MJCF，无需下载场景。L50 验证常力滑块，另有无阻尼振子和一步后派生量。L51 用六个姿态和一个独立自由体检查惯性、速度与四元数。L52 每个场景都运行 0.6 个模拟秒，记录步首接触和步尾速度，计时另起同样初态。表中脚底为倾斜方盒，三块体硬冲量题与真实引擎的软约束分开核对。


## 第五册第二篇　状态与并行引擎

```bash
source common/env.sh
python -S replay.py E04 E05 E06
(source common/sim.sh && python experiments/advanced/L53_把一间房带回来.py)
```

L53 仍使用 MuJoCo 3.5.0，配有 OSMesa。L54 和 L55 另用 Python 3.12 的隔离环境，勿在原仿真环境中直接升级。参考安装和重测顺序如下。依赖见 [world-requirements.txt](../../requirements/world-requirements.txt)。运行前为构建缓存保留工作区磁盘空间。首次编译可能比重复试验长很多。

```bash
source common/env.sh
python -m venv .envs/world
source common/advanced/world.sh
python -m pip install -r requirements/world-requirements.txt
python experiments/advanced/L54_从源码到一轮推进.py
python experiments/advanced/L55_四个世界.py
```

L54 与 [motion_kernels.py](motion_kernels.py) 放同一目录。两个子进程只在此次实验的本地临时目录共享编译结果，实测 CPU 上的命令捕获、自动求导与外部覆盖反例。L55 的四个球从同一组高度下落，计时不含逐步读回，另有独立的容量 1、2、4、8 实验。最小两档会刻意触发宽阶段容量警告。不要拿溢出时的结果推进一个正式环境。两章均运行在 CPU，代码在本机未使用 CUDA。阅读的版本固定为 [Warp](../../fixtures/advanced/warp120.json)、[MuJoCo-Warp](../../fixtures/advanced/mjw410.json)、[Newton](../../fixtures/advanced/nwt190.json)。


## 第五册第三篇　异构计算与仿真验收

```bash
source common/env.sh
python -S replay.py E07 E08 E09
(source common/series/rl.sh && export ASCEND_RT_VISIBLE_DEVICES=6 && python experiments/advanced/L56_约束要不要往返.py && python experiments/advanced/L56_不跨界的迭代.py)
(source common/sim.sh && python experiments/advanced/L57_站立时间.py && python experiments/advanced/L58_移动平台.py)
python -S experiments/advanced/L58_三张成绩单.py
```

L56 受控输入在主机由单计算线程处理，普通完整往返包括转置打包。图重放程序另用连续输入。L57 与 [upright.py](upright.py) 同目录，记录诊断状态和每次提前结束，实测单工作线程与四线程。L58 的 [40 条经历](../../results/advanced/L58-episodes.jsonl) 还引用第二册 `results/series/libero` 与 `results/series/online`，八条原始放碗记录共用一份初始状态。完整复现这批机械臂闭环另见第二册实验 L19。本章读取其现有测量，不重跑策略。多工作者、设备数量和单价只在排程推演里改变。


## 第六册第一篇　数据来源与生成考题

```bash
source common/env.sh
python -S replay.py F01 F02 F03
```

L59 从保存的回合级信息恢复全部 986 个视角窗口，重新比较三种划分，并在内存数据库里做一次版本查询和依赖撤回。重新提取原始数据时，先按导论实验准备两种公开导出的切片。L60 调用锁版 MimicGen 的位姿转换函数，再运行 [bowl_scene.py](bowl_scene.py) 的独立 MuJoCo 教学场景。L61 延续这个场景，保留原来的浮点阈值反例。完整重采时在另备的实验副本中顺序执行。

```bash
source common/env.sh
python experiments/fetch.py
python experiments/advanced/L59_来源图.py
python -S experiments/advanced/L59_迟到的证据.py
python common/advanced/upstream.py mim mimicgen/utils/pose_utils.py
source common/sim.sh
python experiments/advanced/L60_移动黑碗.py
python experiments/advanced/L61_难例的分母.py
```

物体用圆柱代替，按明确的接近误差启用附着约束，没有模拟真实手指摩擦和实机可达性。位置、挡板和闭环复核的教学常数不能用作实际机器的配置建议。定向二分搜索没有并入分层随机样本。


## 第六册第二篇　多相机证据与生成管线

```bash
source common/env.sh
python -S replay.py F04 F05 F06
```

L62 的两支程序先运行真实双相机视觉语言模型，再汇总区间与证据。模型使用[固定权重](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)。[装载准备](../../common/advanced/vision_weights.py) 使用 `results/smol_sources.json` 中的配置摘要，并校验约 2.03 GB 的独立权重文件。权重需单独获取。L63 使用同一份教学圆柱与条件附着，用低维状态拟合动作条件模型。L64 第一支重采还需前面的两路固定 MP4。第二支在工作区内部建立临时数据库，模拟提交前后断开，复算时也会真正执行中断与重试。

```bash
source common/env.sh
python common/advanced/vision_weights.py
(source common/model.sh && export ASCEND_RT_VISIBLE_DEVICES=6 && python experiments/advanced/L62_双相机复核.py)
python -S experiments/advanced/L62_事件边界.py
(source common/sim.sh && python experiments/advanced/L63_同一刻的两种未来.py)
python experiments/advanced/L64_交回原来的顺序.py
python -S experiments/advanced/L64_恢复与背压.py
```

L62 的二选一分数只来自指定词元与固定提示。L63 的判据不以预测器自己生成的末帧作为真实奖励。L64 主机图像程序不运行 L62 大模型，读取与小型提交分别计时。


### L65～L68　把过去的失败送到新的考场

[任务适配和判据](bowl_protocol.py)与[教学场景](bowl_scene.py)使用同一套长度与步数约定。L65 运行三个开发家族，策略与判据另起进程。L66 在 20 个训练家族中提取纠偏，再在 8 个开发家族上做干预。L67 的教师从同一初态重新执行，FP32 标量在 CPU 与 Ascend 950DT 分别按整批更新十次。评测执行用 MuJoCo 3.5.0。L68 在 24 个单独家族上按固定成绩规则各试 4 种版本，另算保留配对的家族区间。四次执行分别属于不同版本，不能拼成四次机会。

优先从 `embodied-ai/code` 目录执行 `python -S replay.py F07 F08 F09 F10`。它只用已存记录，核对来源、重算梯度、裁决与区间。若要重做物理实验，另取完整副本，通过下列命令将**副本**中的已封存评分移至对照目录。先确认副本确实独立，保留原版不动。计时和版本变化会改变摘要。由于考试题和结果已随教材公开，重跑只能复现实验，新的研究假设应另留未见任务。

```bash
source common/env.sh
mkdir results/advanced/previous
mv results/advanced/L68*.json results/advanced/previous/
python -S experiments/advanced/bowl_protocol.py freeze
(source common/sim.sh && python experiments/advanced/L65_裁判和执行器.py)
(source common/sim.sh && python experiments/advanced/L66_局部经验.py)
(source common/sim.sh && python experiments/advanced/L67_接管与更新.py prepare)
(source common/series/rl.sh && export ASCEND_RT_VISIBLE_DEVICES=6 && python experiments/advanced/L67_接管与更新.py fit)
(source common/sim.sh && python experiments/advanced/L67_接管与更新.py evaluate)
python -S experiments/advanced/L68_独立考试.py lock
(source common/sim.sh && python experiments/advanced/L68_独立考试.py run)
python -S experiments/advanced/L68_独立考试.py --records
```

设备号按本机复测条件选择。L65 的逻辑时钟与接收规则在本地重放，L66 的提示由确定程序识别，L67 学习抓点修正，L68 的墙钟只覆盖本地主机的一次策略、仿真与判分调用。它们没有部署远程推理服务，也没有训练完整的视觉动作模型。真实视觉模型、物理近似和调度推演的证据各有边界。
