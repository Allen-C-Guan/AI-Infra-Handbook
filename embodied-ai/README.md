# 具身智能 AI Infra 系列 · 从一次抓取到一次策略更新

[← AI Infra 一本通](../README.md) · [模型系列](../models/README.md) · [推理与 vLLM 系列](../inference/README.md) · [AI 编译器系列](../compilers/README.md) · [AI4S Infra 系列](../ai4s/README.md) · [实验与代码](code/README.md)

一台机械臂要把黑碗放在盘子里。相机送来两张照片，模型给出一段动作。换了更快的推理引擎，机械臂会更早合拢吗？把同一条指令交给一千个仿真环境，策略会更早学会吗？

这两个问题决定了六册的阅读顺序。先跟踪一次动作如何改变世界，再追踪这次经历如何改变模型。机械臂是贯穿全书的例子，人形运动与移动导航用于检验同一套分析方法的适用范围。

## 写给谁

如果你会用 PyTorch，能读懂模型前向、张量形状与基本计时，就可以从第一册开始。坐标系、奖励、接触与控制从例子引入。书中结合昇腾实测与不同平台的开源实现，着重训练一种判断能力：在哪里测量，怎样做对照，什么证据足以支持投入一项系统优化。

## 六册怎样衔接

设想在实验室只留下一份失败录像。做控制的人想知道夹爪何时闭合，做数据的人要找它取自哪条轨迹，做后训练的人关心奖励归给了哪次决策。同一时刻，在三套系统中可能有三个编号。以这份录像引出全系列的三条联系。

```text
执行      观测 ──→ 策略推理 ──→ 动作 ──→ 环境 ──→ 下一次观测
                    ↑                    │
学习              权重发布 ←── 训练更新 ←── 轨迹、奖励
                    ↑                    │
改进           评测与对照 ←── 新旧策略比较    └──→ 失败案例与再采样
```

| 书籍 | 核心问题 | 开始阅读 |
| :--- | :--- | :--- |
| **Book1 · 具身智能 AI Infra 导论** | 模型给出了正确的七个数，机械臂为什么仍会抓空？ | [进入本书](book1-embodied-ai-intro/README.md) |
| **Book2 · 具身强化学习与 RLinf** | 怎样让并行采样和训练更新真正缩短学会任务的时间？ | [进入本书](book2-embodied-rl-rlinf/README.md) |
| **Book3 · 具身智能推理引擎** | 动作请求有期限，视频生成耗时长，服务端怎样分配资源？ | [进入本书](book3-inference-engine/README.md) |
| **Book4 · 领域算子与昇腾系统加速** | 从一条设备时间线出发，哪一段计算值得重写？ | [进入本书](book4-domain-operators/README.md) |
| **Book5 · 物理仿真与系统加速** | 怎样知道一次仿真加速仍然保留了正确的接触和反馈？ | [进入本书](book5-physics-simulation/README.md) |
| **Book6 · 数据生成、Harness 与评测** | 怎样判断新数据和新策略对未见过的任务有没有帮助？ | [进入本书](book6-data-harness-evaluation/README.md) |

六册共 23 篇、80 章、181 幅图、407 道习题和 68 组实验。A～F 依次表示六册，章号在每册内从 01 开始。L01～L68 是跨册连续的实验编号。每章页首列出先修章节，页尾可跳到解答或下一章。

**第一次系统阅读**　从 [A01 一次抓取](book1-embodied-ai-intro/第一篇-模型输出以后，世界发生了什么/ch01-从一次抓取认识具身智能.md) 开始。第一册画清一次任务的计算与反馈，第二册沿 RLinf 跟完一次更新。第三、四册把等待追到服务和算子，第五、六册检验环境、数据与评测能否支持原来的结论。

## 从已有知识进入

| 已有基础 | 可以追问的工程问题 | 入口 |
|---|---|---|
| [Transformer 与注意力](../models/README.md) | 模型预测一段动作，哪些维度真正进入了控制器？ | [A05](book1-embodied-ai-intro/第二篇-一次示范怎样变成能行动的模型/ch05-从模仿示范到视觉语言动作模型.md)、[A06](book1-embodied-ai-intro/第二篇-一次示范怎样变成能行动的模型/ch06-从噪声到一段动作.md)、[C02](book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch02-一次动作预测里有几种时间.md) |
| [推理系统与 vLLM](../inference/README.md) | 在途请求与下一版策略同时到来，如何避免串用版本？ | [B14](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch14-权重从训练器到下一次决策.md)、[B18](book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch18-把策略采样接到中心推理引擎.md)、[C12](book3-inference-engine/第三篇-让快慢请求共用设备/ch12-一次换权重如何穿过在途请求.md) |
| [编译器与算子](../compilers/README.md) | 设备上的一处加速能给整个任务省多少时间？ | [D01](book4-domain-operators/第一篇-一个算子值多少时间/ch01-从一次策略调用认出真正的热点.md)、[D04](book4-domain-operators/第二篇-在昇腾上写出一条可执行的路径/ch04-从张量表达式到AscendC内核.md)、[D15](book4-domain-operators/第四篇-空间计算和物理工作负载/ch15-毕业项目　从一组形状决定是否交付内核.md) |
| 训练与分布式系统 | 采样、优势、更新与权重发布在哪里交接？ | [B09](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch09-从一份配置找到真正运行的程序.md)、[B12](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch12-轨迹如何从异步消息变成训练张量.md)、[B13](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch13-Actor怎样用一批轨迹更新参数.md)、[B14](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch14-权重从训练器到下一次决策.md) |
| 仿真和数据管线 | 提高环境步数后，独立样本是否也增加了？ | [E04](book5-physics-simulation/第二篇-把一个世界变成许多个/ch04-状态、重置和一段可以重放的经历.md)、[E09](book5-physics-simulation/第三篇-让并发产生可信的经验/ch09-毕业项目　多快的仿真仍值得相信.md)、[F01](book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch01-怎样给一次尝试留下来历.md)、[F10](book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch10-毕业项目　下一间实验室里的黑碗.md) |

## 按工作问题选读

- **复盘一次 RLinf 更新。** 从 [B09](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch09-从一份配置找到真正运行的程序.md) 的执行入口开始，读到 [B14](book2-embodied-rl-rlinf/第三篇-沿RLinf源码跟完一次更新/ch14-权重从训练器到下一次决策.md) 的发布，再读 [B18](book2-embodied-rl-rlinf/第四篇-哪些等待可以消掉/ch18-把策略采样接到中心推理引擎.md)、[C12](book3-inference-engine/第三篇-让快慢请求共用设备/ch12-一次换权重如何穿过在途请求.md) 和 [F09](book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch09-从恢复轨迹到一次策略更新.md)。逐项核对动作来源、权重接替和损失的有效样本。
- **缩短一次策略服务。** 从 [C01](book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch01-谁在等这次推理.md) 与 [C02](book3-inference-engine/第一篇-从机械臂和视频读懂推理负载/ch02-一次动作预测里有几种时间.md) 的请求入手，沿 [C04](book3-inference-engine/第二篇-沿真实代码走进五种引擎/ch04-从本地模型到一个可检验的服务.md)～[C15](book3-inference-engine/第四篇-在昇腾上完成一次引擎选型/ch15-毕业项目　八只手和一批视频如何共用服务.md) 的调度、执行与实测去找等待。把设备热点交给 [D01](book4-domain-operators/第一篇-一个算子值多少时间/ch01-从一次策略调用认出真正的热点.md) 与 [D15](book4-domain-operators/第四篇-空间计算和物理工作负载/ch15-毕业项目　从一组形状决定是否交付内核.md)，回到原调用复核结果。
- **判断仿真与数据投入。** [E01](book5-physics-simulation/第一篇-从运动到接触/ch01-一次step跨过了多少物理时间.md)、[E04](book5-physics-simulation/第二篇-把一个世界变成许多个/ch04-状态、重置和一段可以重放的经历.md) 和 [E09](book5-physics-simulation/第三篇-让并发产生可信的经验/ch09-毕业项目　多快的仿真仍值得相信.md) 负责真实运动、恢复和多任务计价。接 [F01](book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch01-怎样给一次尝试留下来历.md)、[F03](book6-data-harness-evaluation/第一篇-从一条成功示范到一批新任务/ch03-如何把有限预算花在长尾上.md)、[F06](book6-data-harness-evaluation/第二篇-让生成的数据经得起复核/ch06-数据生成流水线何时真的更快.md) 检查样本来历和产量，再读 [F07](book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch07-一次任务由谁编排和裁决.md)～[F10](book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch10-毕业项目　下一间实验室里的黑碗.md) 跟到独立评测。

## 配套实验

从仓库根目录执行以下命令，先用 Python 3.12 标准库复算一组记录。它会在临时副本里核对观测、控制与排队，不需要加速卡。

```bash
cd embodied-ai/code
python -S replay.py L01
```

[实验索引](code/README.md)列出了每组实验的代码和对应章节。模型、设备和仿真实验另有环境要求。对照书中性能数据时，需要同时核对输入、测量边界和硬件条件。

读到最后，请试着独立评审一条结论。新策略在下一间实验室里更常把碗放对地方，能把多少收益归给训练？先完成[第六册毕业项目](book6-data-harness-evaluation/第三篇-Harness如何让失败改变下一次尝试/ch10-毕业项目　下一间实验室里的黑碗.md)，再打开[评审报告](code/results/advanced/L68-技术评审.md)。
