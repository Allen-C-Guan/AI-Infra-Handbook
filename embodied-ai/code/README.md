# 具身智能随书实验

[← 系列导读](../README.md) · [数据与基础测量](experiments/README.md) · [导论与 RLinf 实验手册](experiments/series/README.md) · [推理、算子、仿真与评测手册](experiments/advanced/README.md)

## 第一次运行

在仓库根目录执行。使用 Python 3.12，保留断言，无需安装第三方包、联网或使用加速卡。

```bash
cd embodied-ai/code
python -S replay.py L01
```

打开 [135 行观测](results/episode.csv)，对照[第一章](../book1-embodied-ai-intro/第一篇-模型输出以后，世界发生了什么/ch01-从一次抓取认识具身智能.md)检查第 55 帧的指令与指间距离。想看程序输出的具体数值，可以直接运行 `python -S experiments/replay.py 54 55 56 62`。输出依次列出帧号、夹爪指令 g、指间距离 gap 与高度 z。帧间隔不能当作推理耗时。

以下命令和各章示例均以 **`embodied-ai/code` 为当前目录**。字母表示分册，字母加两位数字表示章节，L 加两位数字选择一组实验。

```bash
python -S replay.py B                 # 复核第二册
python -S replay.py C12 D01 F10       # 选读若干章
python -S replay.py L19 L20           # 检查两组相互关联的实验
python -S replay.py                   # 全部 68 组，共 108 次调用
```

[复核程序](replay.py)在临时副本中执行。教学算例从头计算，设备实验用已保存的输出检验数值、统计或协议。通过检查说明随书证据满足脚本里的断言，设备时延和训练效果仍需在目标机器上重新测量。

## 重新测量前

请在独立副本和新的 Bash 终端中重测。直接运行采集程序可能更新同名记录。环境脚本会把缓存和临时文件放到当前代码目录，退出该终端即可恢复原先的环境。不要将生成的数据、模型与运行环境提交到仓库。

| 需要的材料 | 从哪里开始 |
|---|---|
| 只读参考记录 | [原始测量及分组汇总](results/)与[必要输入和版本清单](fixtures/)。保留原有记录路径，以便按文件名核对来源和结课协议。 |
| 双相机导出、视频解码与供数 | [基础实验](experiments/README.md)按[固定提交](experiments/data.lock.json)下载选定分片。随书仅提供第一章随堂观察和离线复核用到的 [30 张原始 PNG](fixtures/control/)。完整双相机输入由 `fetch.py` 与 `audit.py` 重建。 |
| PyTorch、RLinf、OpenVLA-OFT | [前两册手册](experiments/series/README.md)说明源码、场景与权重版本。依赖 `data/rlinf/probe` 的实测需先完成 L12 采样与固定轨迹重算。 |
| Ascend C、推理后端、仿真与评测 | [后四册手册](experiments/advanced/README.md)列出各环境的切换顺序和实测边界。涉及设备时请按主机选择有效编号。 |
| 软件依赖 | [分环境依赖](requirements/)与[环境脚本](common/)。仿真、训练和模型推理依赖不同版本，请按实验手册分别安装。 |

## 实验索引

下列各组的「正文」可以回到相应章节。源码链接也包含需要额外软硬件的采集程序，离线复核只需运行组号对应的 `replay.py` 命令。

## 第一册　具身智能 AI Infra 导论

### L01

正文　[A01 从一次抓取认识具身智能](../book1-embodied-ai-intro/第一篇-模型输出以后，世界发生了什么/ch01-从一次抓取认识具身智能.md) · [A02 从两个相机看见同一只碗](../book1-embodied-ai-intro/第一篇-模型输出以后，世界发生了什么/ch02-从两个相机看见同一只碗.md) · [A03 七个数从哪里来，又在何时生效](../book1-embodied-ai-intro/第一篇-模型输出以后，世界发生了什么/ch03-七个数从哪里来，又在何时生效.md)

源码　[闭环证据](experiments/series/L01_闭环证据.py)

### L02

正文　[A04 从双相机轨迹到训练批次](../book1-embodied-ai-intro/第二篇-一次示范怎样变成能行动的模型/ch04-从双相机轨迹到训练批次.md)

源码　[从记录重算供数](experiments/series/L02_从记录重算供数.py)

[数据与供数复核说明](experiments/series/L02-数据与供数复核.md)

### L03

正文　[A05 从模仿示范到视觉语言动作模型](../book1-embodied-ai-intro/第二篇-一次示范怎样变成能行动的模型/ch05-从模仿示范到视觉语言动作模型.md) · [A06 从噪声到一段动作](../book1-embodied-ai-intro/第二篇-一次示范怎样变成能行动的模型/ch06-从噪声到一段动作.md)

源码　[从双峰到动作块](experiments/series/L03_从双峰到动作块.py)

### L04

正文　[A07 仿真环境怎样回答一次动作](../book1-embodied-ai-intro/第三篇-让策略进入环境，再把经验带回来/ch07-仿真环境怎样回答一次动作.md)

源码　[运动与观测](experiments/series/L04_运动与观测.py)

### L05

正文　[A08 世界模型能替代哪一部分环境](../book1-embodied-ai-intro/第三篇-让策略进入环境，再把经验带回来/ch08-世界模型能替代哪一部分环境.md) · [A09 从示范、试错到评测](../book1-embodied-ai-intro/第四篇-一次局部加速，离学得更快有多远/ch09-从示范、试错到评测.md)

源码　[反事实与配对](experiments/series/L05_反事实与配对.py)

### L06

正文　[A10 从一千个环境找到第一个优化机会](../book1-embodied-ai-intro/第四篇-一次局部加速，离学得更快有多远/ch10-从一千个环境找到第一个优化机会.md)

源码　[迭代预算](experiments/series/L06_迭代预算.py)

## 第二册　具身强化学习与 RLinf

### L07

正文　[B01 跟踪一分迟到的奖励](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch01-跟踪一分迟到的奖励.md) · [B02 从一次尝试到 Bellman 方程](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch02-从一次尝试到Bellman方程.md) · [B03 从期望回报推导策略梯度](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch03-从期望回报推导策略梯度.md)

源码　[两步抓取](experiments/series/L07_两步抓取.py)

### L08

正文　[B04 从一步预测误差到 GAE](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch04-从一步预测误差到GAE.md) · [B05 旧策略的数据怎样参与 PPO 更新](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch05-旧策略的数据怎样参与PPO更新.md)

源码　[边界与裁剪](experiments/series/L08_边界与裁剪.py)

### L09

正文　[B06 GRPO 如何让一组尝试彼此比较](../book2-embodied-rl-rlinf/第一篇-一次成功应该鼓励哪些决策/ch06-GRPO如何让一组尝试彼此比较.md)

源码　[组内比较](experiments/series/L09_组内比较.py)

### L10

正文　[B07 动作块、提前结束与概率的单位](../book2-embodied-rl-rlinf/第二篇-机器人的一次选择究竟有多大/ch07-动作块、提前结束与概率的单位.md) · [B08 生成式策略怎样留下可训练的记录](../book2-embodied-rl-rlinf/第二篇-机器人的一次选择究竟有多大/ch08-生成式策略怎样留下可训练的记录.md)

源码　[动作与路径](experiments/series/L10_动作与路径.py)

### L11

正文　[B09 从一份配置找到真正运行的程序](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch09-从一份配置找到真正运行的程序.md) · [B10 WorkerGroup、资源布局与 Channel](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch10-WorkerGroup、资源布局与Channel.md)

源码　[按键收发](experiments/series/L11_按键收发.py) · [调度次序](experiments/series/L11_调度次序.py) · [配置与资源](experiments/series/L11_配置与资源.py)

### L12

正文　[B11 环境和采样器怎样共同走出一步](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch11-环境和采样器怎样共同走出一步.md) · [B12 轨迹如何从异步消息变成训练张量](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch12-轨迹如何从异步消息变成训练张量.md)

源码　[八次真实采样](experiments/series/L12_八次真实采样.py) · [轨迹重组](experiments/series/L12_轨迹重组.py)

### L13

正文　[B13 Actor 怎样用一批轨迹更新参数](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch13-Actor怎样用一批轨迹更新参数.md)

源码　[按轨迹归约](experiments/series/L13_按轨迹归约.py) · [真实轨迹更新对照](experiments/series/L13_真实轨迹更新对照.py)

### L14

正文　[B14 权重从训练器到下一次决策](../book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch14-权重从训练器到下一次决策.md)

源码　[半次权重发布](experiments/series/L14_半次权重发布.py)

### L15

正文　[B15 从一张时间线理解 M²Flow](../book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch15-从一张时间线理解M²Flow.md) · [B17 异步采样、轨迹池与策略滞后](../book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch17-异步采样、轨迹池与策略滞后.md)

源码　[排程与滞后](experiments/series/L15_排程与滞后.py)

### L16

正文　[B16 训练分片、显存峰值与跨设备同步](../book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch16-训练分片、显存峰值与跨设备同步.md) · [B20 沿昇腾时间线定位一次迭代的瓶颈](../book2-embodied-rl-rlinf/第五篇-把方法带到新模型与昇腾系统/ch20-沿昇腾时间线定位一次迭代的瓶颈.md)

源码　[双卡分桶](experiments/series/L16_双卡分桶.py) · [双卡分片更新](experiments/series/L16_双卡分片更新.py)

### L17

正文　[B18 把策略采样接到中心推理引擎](../book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch18-把策略采样接到中心推理引擎.md)

源码　[推理响应](experiments/series/L17_推理响应.py)

### L18

正文　[B19 从 OpenVLA-OFT 迁移到 Cosmos 3](../book2-embodied-rl-rlinf/第五篇-把方法带到新模型与昇腾系统/ch19-从OpenVLA-OFT迁移到Cosmos3.md)

源码　[两份相同动作](experiments/series/L18_两份相同动作.py) · [两种学习目标](experiments/series/L18_两种学习目标.py)

### L19

正文　[B20 沿昇腾时间线定位一次迭代的瓶颈](../book2-embodied-rl-rlinf/第五篇-把方法带到新模型与昇腾系统/ch20-沿昇腾时间线定位一次迭代的瓶颈.md) · [B21 毕业项目　更快地产生经验，策略更早学会了吗](../book2-embodied-rl-rlinf/第五篇-把方法带到新模型与昇腾系统/ch21-毕业项目　更快地产生经验，策略更早学会了吗.md)

源码　[保序与梯度](experiments/series/L19_保序与梯度.py) · [保序整理](experiments/series/L19_保序整理.py) · [减少无消费的渲染](experiments/series/L19_减少无消费的渲染.py) · [复核优化结果](experiments/series/L19_复核优化结果.py) · [更快学会了吗](experiments/series/L19_更快学会了吗.py) · [注意力掩码](experiments/series/L19_注意力掩码.py) · [策略时间线](experiments/series/L19_策略时间线.py) · [读设备时间线](experiments/series/L19_读设备时间线.py) · [闭环复查](experiments/series/L19_闭环复查.py)

## 第三册　具身智能推理引擎

### L20

正文　[C01 谁在等这次推理](../book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch01-谁在等这次推理.md)

源码　[谁产生下一次请求](experiments/advanced/L20_谁产生下一次请求.py)

### L21

正文　[C02 一次动作预测里有几种时间](../book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch02-一次动作预测里有几种时间.md)

源码　[动作块里有几次前向](experiments/advanced/L21_动作块里有几次前向.py) · [输出投影](experiments/advanced/L21_输出投影.py)

### L22

正文　[C03 把世界模型的形状写在纸上](../book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch03-把世界模型的形状写在纸上.md)

源码　[从视频到位置](experiments/advanced/L22_从视频到位置.py)

### L23

正文　[C04 从本地模型到一个可检验的服务](../book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch04-从本地模型到一个可检验的服务.md)

源码　[两间房的服务](experiments/advanced/L23_两间房的服务.py) · [把两张图合到一起](experiments/advanced/L23_把两张图合到一起.py)

### L24

正文　[C05 vLLM 如何在每一步重新安排工作](../book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch05-vLLM如何在每一步重新安排工作.md)

源码　[下一轮谁进来](experiments/advanced/L24_下一轮谁进来.py)

### L25

正文　[C06 SGLang 怎样找到可复用的前缀](../book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch06-SGLang怎样找到可复用的前缀.md)

源码　[一棵树和两张图](experiments/advanced/L25_一棵树和两张图.py)

### L26

正文　[C07 PhyAI 与 ApxInf 如何执行动作策略](../book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch07-PhyAI与ApxInf如何执行动作策略.md)

源码　[ApxInf参考路径](experiments/advanced/L26_ApxInf参考路径.py) · [两种布局](experiments/advanced/L26_两种布局.py) · [是谁选了这一步](experiments/advanced/L26_是谁选了这一步.py)

### L27

正文　[C08 vLLM-Omni 如何组织多模态生成](../book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch08-vLLM-Omni如何组织多模态生成.md)

源码　[组件与阶段](experiments/advanced/L27_组件与阶段.py)

### L28

正文　[C09 合批需要等多久](../book3-inference-engine/第三篇-让快慢请求共用设备/ch09-合批需要等多久.md)

源码　[尾部在等谁](experiments/advanced/L28_尾部在等谁.py)

### L29

正文　[C10 长前缀和短去噪怎样共享一张卡](../book3-inference-engine/第三篇-让快慢请求共用设备/ch10-长前缀和短去噪怎样共享一张卡.md)

源码　[中途让出动作专家](experiments/advanced/L29_中途让出动作专家.py) · [把一张卡留给两种生成](experiments/advanced/L29_把一张卡留给两种生成.py)

### L30

正文　[C11 跨卡接力的成本和条件](../book3-inference-engine/第三篇-让快慢请求共用设备/ch11-跨卡接力的成本和条件.md)

源码　[交换位置和头](experiments/advanced/L30_交换位置和头.py) · [条件接力](experiments/advanced/L30_条件接力.py)

### L31

正文　[C12 一次换权重如何穿过在途请求](../book3-inference-engine/第三篇-让快慢请求共用设备/ch12-一次换权重如何穿过在途请求.md)

源码　[一半的新权重](experiments/advanced/L31_一半的新权重.py) · [错用另一份旧概率](experiments/advanced/L31_错用另一份旧概率.py)

### L32

正文　[C13 从第一处不一致开始迁移](../book3-inference-engine/第四篇-在昇腾上完成一次引擎选型/ch13-从第一处不一致开始迁移.md)

源码　[微型语言服务](experiments/advanced/L32_微型语言服务.py) · [第一处差异](experiments/advanced/L32_第一处差异.py) · [迁移清单](experiments/advanced/L32_迁移清单.py)

### L33

正文　[C14 让自动调优对真实请求负责](../book3-inference-engine/第四篇-在昇腾上完成一次引擎选型/ch14-让自动调优对真实请求负责.md)

源码　[用保留帧检验图选择](experiments/advanced/L33_用保留帧检验图选择.py) · [选择有多可靠](experiments/advanced/L33_选择有多可靠.py)

### L34

正文　[C15 毕业项目　八只手和一批视频如何共用服务](../book3-inference-engine/第四篇-在昇腾上完成一次引擎选型/ch15-毕业项目　八只手和一批视频如何共用服务.md)

源码　[两类到达](experiments/advanced/L34_两类到达.py) · [交错实跑](experiments/advanced/L34_交错实跑.py) · [策略与视频代价](experiments/advanced/L34_策略与视频代价.py)

## 第四册　领域算子与昇腾系统加速

### L35

正文　[D01 从一次策略调用认出真正的热点](../book4-domain-operators/第一篇-一个算子值多少时间/ch01-从一次策略调用认出真正的热点.md)

源码　[从设备找回形状](experiments/advanced/L35_从设备找回形状.py) · [带形状的抓取](experiments/advanced/L35_带形状的抓取.py)

### L36

正文　[D02 计算量、字节与机器的速度](../book4-domain-operators/第一篇-一个算子值多少时间/ch02-计算量、字节与机器的速度.md)

源码　[矩阵和搬运](experiments/advanced/L36_矩阵和搬运.py) · [轮换权重](experiments/advanced/L36_轮换权重.py)

### L37

正文　[D03 一个足够可信的数值参考](../book4-domain-operators/第一篇-一个算子值多少时间/ch03-一个足够可信的数值参考.md)

源码　[夹爪与梯度](experiments/advanced/L37_夹爪与梯度.py)

### L38

正文　[D04 从张量表达式到 Ascend C 内核](../book4-domain-operators/第二篇-在昇腾上写出一条可执行的路径/ch04-从张量表达式到AscendC内核.md)

源码　[动作内核](experiments/advanced/L38_动作内核.py)

### L39

正文　[D05 流水、双缓冲与尾块](../book4-domain-operators/第二篇-在昇腾上写出一条可执行的路径/ch05-流水、双缓冲与尾块.md)

源码　[流水与尾块](experiments/advanced/L39_流水与尾块.py)

### L40

正文　[D06 矩阵单元喜欢怎样的工作](../book4-domain-operators/第二篇-在昇腾上写出一条可执行的路径/ch06-矩阵单元喜欢怎样的工作.md)

源码　[不等长分组](experiments/advanced/L40_不等长分组.py) · [点积与分组](experiments/advanced/L40_点积与分组.py)

### L41

正文　[D07 注意力为什么可以不写出整张分数表](../book4-domain-operators/第三篇-视频与动作模型的计算主干/ch07-注意力为什么可以不写出整张分数表.md)

源码　[两条注意力路径](experiments/advanced/L41_两条注意力路径.py) · [合并两块](experiments/advanced/L41_合并两块.py)

### L42

正文　[D08 把三维位置送进旋转编码](../book4-domain-operators/第三篇-视频与动作模型的计算主干/ch08-把三维位置送进旋转编码.md)

源码　[时空旋转](experiments/advanced/L42_时空旋转.py)

### L43

正文　[D09 因果三维卷积与视频 VAE](../book4-domain-operators/第三篇-视频与动作模型的计算主干/ch09-因果三维卷积与视频VAE.md)

源码　[接缝与时刻](experiments/advanced/L43_接缝与时刻.py)

### L44

正文　[D10 从原始像素到视觉词元](../book4-domain-operators/第三篇-视频与动作模型的计算主干/ch10-从原始像素到视觉词元.md)

源码　[像素落点](experiments/advanced/L44_像素落点.py) · [双相机到动作](experiments/advanced/L44_双相机到动作.py)

### L45

正文　[D11 相机、点云与成批坐标变换](../book4-domain-operators/第四篇-空间计算和物理工作负载/ch11-相机、点云与成批坐标变换.md)

源码　[每点一份矩阵](experiments/advanced/L45_每点一份矩阵.py) · [相机看桌面](experiments/advanced/L45_相机看桌面.py)

### L46

正文　[D12 点云近邻与不规则归约](../book4-domain-operators/第四篇-空间计算和物理工作负载/ch12-点云近邻与不规则归约.md)

源码　[三个邻居](experiments/advanced/L46_三个邻居.py) · [邻域与稀疏度](experiments/advanced/L46_邻域与稀疏度.py)

### L47

正文　[D13 从碰撞候选到接触约束](../book4-domain-operators/第四篇-空间计算和物理工作负载/ch13-从碰撞候选到接触约束.md)

源码　[碰撞候选](experiments/advanced/L47_碰撞候选.py) · [稀疏与稠密](experiments/advanced/L47_稀疏与稠密.py)

### L48

正文　[D14 渲染中的排序、遮挡与合成](../book4-domain-operators/第四篇-空间计算和物理工作负载/ch14-渲染中的排序、遮挡与合成.md)

源码　[块合成](experiments/advanced/L48_块合成.py) · [看得见的前景](experiments/advanced/L48_看得见的前景.py)

### L49

正文　[D15 毕业项目　从一组形状决定是否交付内核](../book4-domain-operators/第四篇-空间计算和物理工作负载/ch15-毕业项目　从一组形状决定是否交付内核.md)

源码　[保留精度的候选](experiments/advanced/L49_保留精度的候选.py) · [放碗策略的注意力](experiments/advanced/L49_放碗策略的注意力.py) · [相同答案的选择](experiments/advanced/L49_相同答案的选择.py)

## 第五册　物理仿真与系统加速

### L50

正文　[E01 一次 step 跨过了多少物理时间](../book5-physics-simulation/第一篇-从运动到接触/ch01-一次step跨过了多少物理时间.md)

源码　[八条命令](experiments/advanced/L50_八条命令.py)

### L51

正文　[E02 从关节坐标到末端受力](../book5-physics-simulation/第一篇-从运动到接触/ch02-从关节坐标到末端受力.md)

源码　[两段手臂](experiments/advanced/L51_两段手臂.py)

### L52

正文　[E03 脚落地时求解器在做什么](../book5-physics-simulation/第一篇-从运动到接触/ch03-脚落地时求解器在做什么.md)

源码　[落地的那一步](experiments/advanced/L52_落地的那一步.py)

### L53

正文　[E04 状态、重置和一段可以重放的经历](../book5-physics-simulation/第二篇-把一个世界变成许多个/ch04-状态、重置和一段可以重放的经历.md)

源码　[把一间房带回来](experiments/advanced/L53_把一间房带回来.py)

### L54

正文　[E05 Warp 怎样把一个函数变成并行工作](../book5-physics-simulation/第二篇-把一个世界变成许多个/ch05-Warp怎样把一个函数变成并行工作.md)

源码　[从源码到一轮推进](experiments/advanced/L54_从源码到一轮推进.py)

### L55

正文　[E06 MuJoCo-Warp 与 Newton 如何管理世界](../book5-physics-simulation/第二篇-把一个世界变成许多个/ch06-MuJoCo-Warp与Newton如何管理世界.md)

源码　[四个世界](experiments/advanced/L55_四个世界.py)

### L56

正文　[E07 CPU 与 NPU 怎样分一次仿真](../book5-physics-simulation/第三篇-让并发产生可信的经验/ch07-CPU与NPU怎样分一次仿真.md)

源码　[不跨界的迭代](experiments/advanced/L56_不跨界的迭代.py) · [约束要不要往返](experiments/advanced/L56_约束要不要往返.py)

### L57

正文　[E08 从脚底接触看人形并发](../book5-physics-simulation/第三篇-让并发产生可信的经验/ch08-从脚底接触看人形并发.md)

源码　[站立时间](experiments/advanced/L57_站立时间.py)

### L58

正文　[E09 毕业项目　多快的仿真仍值得相信](../book5-physics-simulation/第三篇-让并发产生可信的经验/ch09-毕业项目　多快的仿真仍值得相信.md)

源码　[三张成绩单](experiments/advanced/L58_三张成绩单.py) · [移动平台](experiments/advanced/L58_移动平台.py)

## 第六册　数据生成、Harness 与评测

### L59

正文　[F01 怎样给一次尝试留下来历](../book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch01-怎样给一次尝试留下来历.md)

源码　[来源图](experiments/advanced/L59_来源图.py) · [迟到的证据](experiments/advanced/L59_迟到的证据.py)

### L60

正文　[F02 从示范重组到轨迹生成](../book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch02-从示范重组到轨迹生成.md)

源码　[移动黑碗](experiments/advanced/L60_移动黑碗.py)

### L61

正文　[F03 如何把有限预算花在长尾上](../book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch03-如何把有限预算花在长尾上.md)

源码　[难例的分母](experiments/advanced/L61_难例的分母.py)

### L62

正文　[F04 双相机视频怎样生成可核验的标注](../book6-data-harness-evaluation/第二篇-让生成的数据经得起复核/ch04-双相机视频怎样生成可核验的标注.md)

源码　[事件边界](experiments/advanced/L62_事件边界.py) · [双相机复核](experiments/advanced/L62_双相机复核.py)

### L63

正文　[F05 世界模型与物理引擎怎样合用](../book6-data-harness-evaluation/第二篇-让生成的数据经得起复核/ch05-世界模型与物理引擎怎样合用.md)

源码　[同一刻的两种未来](experiments/advanced/L63_同一刻的两种未来.py)

### L64

正文　[F06 数据生成流水线何时真的更快](../book6-data-harness-evaluation/第二篇-让生成的数据经得起复核/ch06-数据生成流水线何时真的更快.md)

源码　[交回原来的顺序](experiments/advanced/L64_交回原来的顺序.py) · [恢复与背压](experiments/advanced/L64_恢复与背压.py)

### L65

正文　[F07 一次任务由谁编排和裁决](../book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch07-一次任务由谁编排和裁决.md)

源码　[裁判和执行器](experiments/advanced/L65_裁判和执行器.py)

### L66

正文　[F08 复盘、提示、记忆与技能更新](../book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch08-复盘、提示、记忆与技能更新.md)

源码　[局部经验](experiments/advanced/L66_局部经验.py)

### L67

正文　[F09 从恢复轨迹到一次策略更新](../book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch09-从恢复轨迹到一次策略更新.md)

源码　[接管与更新](experiments/advanced/L67_接管与更新.py)

### L68

正文　[F10 毕业项目　下一间实验室里的黑碗](../book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch10-毕业项目　下一间实验室里的黑碗.md)

源码　[全程复核](experiments/advanced/L68_全程复核.py) · [独立考试](experiments/advanced/L68_独立考试.py)

[结课技术评审](results/advanced/L68-技术评审.md)
