# AI4S Infra · 从科学计算负载到 AI 基础设施设计

[← AI Infra 一本通](../README.md) · [从第 1 章开始](part01-workloads/ch01/README.md) · [逐章先修](guide/README.md) · [按模型查阅](guide/model-routes.md) · [运行实验](guide/experiments.md)

两份推理请求用的是同一个能量模型。第一位用户问两种状态哪一种能量低，第二位用户要每个点受到的力。平台复用了同一条推理路径，冻结权重，关闭梯度。第一个请求交付了，第二个却连答案也算不出来。**究竟该改推理框架的入口、自动微分的执行图，还是设备上的算子？**

科学模型也会改变一张表的含义、一次通信的边界、一次训练的完成条件。八篇 48 章沿着软件栈追踪这些变化。你会读源码，重画执行顺序，用最小原型与现有实现比较，再判断哪些改动值得投入。书中并列研究 PyTorch、JAX/XLA、NVIDIA 与昇腾的实现，设备结论附有各自的测量条件。

## 写给谁

面向昇腾和其他平台的框架、编译器、算子、训练与推理工程师。熟悉 Python、张量、训练循环和推理过程即可开始。关于力、频率和几何的必要知识会在首次影响工程判断时引入。

需要补基础时，可从 [Transformer](../models/book1-transformer-original/README.md)、[ATen 算子](../compilers/operator/README.md)、[Inductor](../compilers/Inductor%20Introduction/README.md)、[推理原理](../inference/book6-inference-systems-intro/README.md) 与 [vLLM 源码](../inference/book8-vllm-v1-source-code/README.md) 选读。

## 从手头的工作开始

| 方向 | 一条可实际走通的路线 |
|---|---|
| PyTorch 框架 | [6 查分派](part02-pytorch/ch06/README.md) → [7 复原丢失的梯度](part02-pytorch/ch07/README.md) → [10 验收自定义反向](part02-pytorch/ch10/README.md) |
| 图编译 | [12 识别捕获边界](part03-compilers/ch12/README.md) → [14 追前后向图](part03-compilers/ch14/README.md) → [17 比较图改写](part03-compilers/ch17/README.md) |
| CANN 与领域算子 | [19 查访存](part04-cann-and-kernels/ch19/README.md) → [20 分段归约](part04-cann-and-kernels/ch20/README.md) → [26 自研核接入](part04-cann-and-kernels/ch26/README.md) → [46 回到整网](part08-system-design/ch46/README.md) |
| 训练与分布式 | [27 画出分片](part05-distributed/ch27/README.md) → [31 重排通信](part05-distributed/ch31/README.md) → [35 比较重算](part06-training/ch35/README.md) → [37 看达标时间](part06-training/ch37/README.md) |
| 推理运行时 | [38 识别迭代](part07-inference/ch38/README.md) → [41 判断缓存有效期](part07-inference/ch41/README.md) → [43 验证重放与恢复](part07-inference/ch43/README.md) → [47 评审混合请求](part08-system-design/ch47/README.md) |
| 技术规划 | [3 识别瓶颈](part01-workloads/ch03/README.md) → [44 筛选机会](part08-system-design/ch44/README.md) → [45 设置对照](part08-system-design/ch45/README.md) → [48 独立评审](part08-system-design/ch48/README.md) |

## 全书目录

系统学习先读第一篇，再沿第二至四篇从框架走到硬件。第五篇讨论跨设备协作，第六、七篇分别回到训练和推理。第八篇把局部结果带回完整请求。每篇末尾都有独立委托，读完后可以用新输入推翻先前的判断。

### [第一篇　全景与工作负载](part01-workloads/README.md)

每个位置有几位读者，谁还在等最后一帧？

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 01 | [AI4S 全景与 AI Infra 的新任务](part01-workloads/ch01/README.md) | [天气模型的四种执行计划](part01-workloads/ch01/README.md#s1-4) | [实验](part01-workloads/ch01/lab/README.md) |
| 02 | [从 Transformer 工作负载走向科学计算工作负载](part01-workloads/ch02/README.md) | [把装载与按时交付分开](part01-workloads/ch02/README.md#s2-7) | [实验](part01-workloads/ch02/lab/README.md) |
| 03 | [AI4S 的核心计算模式与性能分析方法](part01-workloads/ch03/README.md) | [沿 CPU 事件树复原一次请求](part01-workloads/ch03/README.md#s3-5) | [实验](part01-workloads/ch03/lab/README.md) |
| 04 | [全球 AI4S 基础设施的软件栈与产业技术路线](part01-workloads/ch04/README.md) | [查昇腾注册、适配与图转换](part01-workloads/ch04/README.md#s4-5) | [实验](part01-workloads/ch04/lab/README.md) |

综合课 · [谁动了第 185 行](part01-workloads/capstone/README.md)

### [第二篇　PyTorch 与计算框架](part02-pytorch/README.md)

同一个能量模型，从前向服务换到力预测和训练，哪一项优化必须撤回？

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 05 | [科学数据如何挑战传统 Tensor 抽象](part02-pytorch/ch05/README.md) | [编号没有越界，结果为何交错了人](part02-pytorch/ch05/README.md#s5-2) | [实验](part02-pytorch/ch05/lab/README.md) |
| 06 | [从 ATen Dispatcher 到 torch_npu 的执行路径](part02-pytorch/ch06/README.md) | [一次 TensorMove 能证明实际复制吗](part02-pytorch/ch06/README.md#s6-8) | [实验](part02-pytorch/ch06/lab/README.md) |
| 07 | [PyTorch Autograd 的系统架构与 AI4S 工作负载](part02-pytorch/ch07/README.md) | [区分保留原图和记录求导过程](part02-pytorch/ch07/README.md#s7-3) | [实验](part02-pytorch/ch07/lab/README.md) |
| 08 | [高阶自动微分的性能瓶颈与优化](part02-pytorch/ch08/README.md) | [让最后一次回读提前需要哪些前提](part02-pytorch/ch08/README.md#s8-5) | [实验](part02-pytorch/ch08/lab/README.md) |
| 09 | [不规则图计算与 PyG、DGL 的框架抽象](part02-pytorch/ch09/README.md) | [沿压缩结果把贡献还给每一条边](part02-pytorch/ch09/README.md#s9-5) | [实验](part02-pytorch/ch09/lab/README.md) |
| 10 | [科学模型中的算子扩展与自定义梯度](part02-pytorch/ch10/README.md) | [识别通过多项检查的错误反向](part02-pytorch/ch10/README.md#s10-6) | [实验](part02-pytorch/ch10/lab/README.md) |
| 11 | [PyTorch、JAX 与科学计算框架的设计差异](part02-pytorch/ch11/README.md) | [从实际反向图找回跨步依赖](part02-pytorch/ch11/README.md#s11-3) | [实验](part02-pytorch/ch11/lab/README.md) |

综合课 · [总梯度也会放过的错误](part02-pytorch/capstone/README.md)

### [第三篇　编译器与计算图](part03-compilers/README.md)

让一行程序换一种算法，谁来证明原来那份工作仍有人做完？

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 12 | [AI4S 计算图的典型结构与编译挑战](part03-compilers/ch12/README.md) | [去生成的循环里找已经消失的操作](part03-compilers/ch12/README.md#s12-3) | [实验](part03-compilers/ch12/lab/README.md) |
| 13 | [TorchDynamo、FX 与动态图捕获](part03-compilers/ch13/README.md) | [为什么一个整数会挡住整张图](part03-compilers/ch13/README.md#s13-4) | [实验](part03-compilers/ch13/lab/README.md) |
| 14 | [AOTAutograd 与前后向联合优化](part03-compilers/ch14/README.md) | [拿真实割边与前向存储相互核对](part03-compilers/ch14/README.md#s14-3) | [实验](part03-compilers/ch14/lab/README.md) |
| 15 | [动态 Shape、动态拓扑与编译缓存](part03-compilers/ch15/README.md) | [同样的尺寸，哪一份缓存已经过期](part03-compilers/ch15/README.md#s15-2) | [实验](part03-compilers/ch15/lab/README.md) |
| 16 | [Inductor、XLA、TorchAir 与 GE 的实现思路](part03-compilers/ch16/README.md) | [沿输入边确认设备实际执行的转换](part03-compilers/ch16/README.md#s16-7) | [实验](part03-compilers/ch16/lab/README.md) |
| 17 | [面向图计算、频域与张量收缩的编译优化](part03-compilers/ch17/README.md) | [让图改写知道自己该在哪里退出](part03-compilers/ch17/README.md#s17-4) | [实验](part03-compilers/ch17/lab/README.md) |

综合课 · [只回答点名的查询](part03-compilers/capstone/README.md)

### [第四篇　CANN、硬件架构与领域算子库](part04-cann-and-kernels/README.md)

沿一条消息从地址走到整层，再决定该改调用者、库，还是核。

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 18 | [从 AI4S 工作负载重新审视 GPU 与 NPU 架构](part04-cann-and-kernels/ch18/README.md) | [从一行 37 个数画出地址](part04-cann-and-kernels/ch18/README.md#s18-3) | [实验](part04-cann-and-kernels/ch18/lab/README.md) |
| 19 | [不规则访存与 Gather、Scatter 算子](part04-cann-and-kernels/ch19/README.md) | [让反向把每份反馈还给原行](part04-cann-and-kernels/ch19/README.md#s19-3) | [实验](part04-cann-and-kernels/ch19/lab/README.md) |
| 20 | [分段归约、原子操作与长尾负载](part04-cann-and-kernels/ch20/README.md) | [用最忙的工作块检查平均数](part04-cann-and-kernels/ch20/README.md#s20-2) | [实验](part04-cann-and-kernels/ch20/lab/README.md) |
| 21 | [稀疏计算与 cuSPARSE、CANN 相关能力](part04-cann-and-kernels/ch21/README.md) | [检验非线性是否挡住合并](part04-cann-and-kernels/ch21/README.md#s21-2) | [实验](part04-cann-and-kernels/ch21/lab/README.md) |
| 22 | [FFT、复数计算与科学计算数学库](part04-cann-and-kernels/ch22/README.md) | [查清 257 与 272 分别在数什么](part04-cann-and-kernels/ch22/README.md#s22-4) | [实验](part04-cann-and-kernels/ch22/lab/README.md) |
| 23 | [Einsum、张量收缩与 cuTENSOR](part04-cann-and-kernels/ch23/README.md) | [换括号前先给中间表估价](part04-cann-and-kernels/ch23/README.md#s23-2) | [实验](part04-cann-and-kernels/ch23/lab/README.md) |
| 24 | [等变计算与 NVIDIA cuEquivariance](part04-cann-and-kernels/ch24/README.md) | [用一次几何变换挑出错误答案](part04-cann-and-kernels/ch24/README.md#s24-1) | [实验](part04-cann-and-kernels/ch24/lab/README.md) |
| 25 | [三角计算、特殊注意力与算子融合](part04-cann-and-kernels/ch25/README.md) | [追到算子调用以前的分配](part04-cann-and-kernels/ch25/README.md#s25-2) | [实验](part04-cann-and-kernels/ch25/lab/README.md) |
| 26 | [Ascend C 自定义算子开发、调优与工程接入](part04-cann-and-kernels/ch26/README.md) | [查自定义入口是否真在图中执行](part04-cann-and-kernels/ch26/README.md#s26-13) | [实验](part04-cann-and-kernels/ch26/lab/README.md) |

综合课 · [为什么接收点求和可以整段消失](part04-cann-and-kernels/capstone/README.md)

### [第五篇　分布式与通信](part05-distributed/README.md)

先找出每个位置的主人，再沿两次读取看清一笔交换如何发生。

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 27 | [从张量并行走向科学计算的域分解](part05-distributed/ch27/README.md) | [在不等长分片中核对接收空间](part05-distributed/ch27/README.md#s27-8) | [实验](part05-distributed/ch27/lab/README.md) |
| 28 | [分布式图计算、图划分与负载均衡](part05-distributed/ch28/README.md) | [解释握有相同节点数的两端为什么不同步](part05-distributed/ch28/README.md#s28-9) | [实验](part05-distributed/ch28/lab/README.md) |
| 29 | [Halo Exchange 与邻域通信](part05-distributed/ch29/README.md) | [送回一次边缘读取对输入的影响](part05-distributed/ch29/README.md#s29-6) | [实验](part05-distributed/ch29/lab/README.md) |
| 30 | [分布式 FFT 与全局数据重排](part05-distributed/ch30/README.md) | [把标记 23 从打包前追到重排后](part05-distributed/ch30/README.md#s30-3) | [实验](part05-distributed/ch30/lab/README.md) |
| 31 | [NCCL、HCCL 与 AI4S 通信模式](part05-distributed/ch31/README.md) | [区分提交、设备工作与第一次消费](part05-distributed/ch31/README.md#s31-9) | [实验](part05-distributed/ch31/lab/README.md) |

综合课 · [连做四步，场该留在哪里](part05-distributed/capstone/README.md)

### [第六篇　训练框架](part06-training/README.md)

沿一次有效更新，检查输入、分母、内存、重放、精度与最后的质量确认。

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 32 | [科学数据集、存储系统与数据加载](part06-training/ch32/README.md) | [把物理读取顺序还原成用户的训练窗口](part06-training/ch32/README.md#s32-6) | [实验](part06-training/ch32/lab/README.md) |
| 33 | [不规则样本、动态组批与训练目标](part06-training/ch33/README.md) | [分清每个位置的权重和每个进程的份额](part06-training/ch33/README.md#s33-3) | [实验](part06-training/ch33/lab/README.md) |
| 34 | [分布式训练与模型状态管理](part06-training/ch34/README.md) | [解释只少保存一份状态为何还会越过容量](part06-training/ch34/README.md#s34-10) | [实验](part06-training/ch34/lab/README.md) |
| 35 | [高阶导数、长轨迹与激活重计算](part06-training/ch35/README.md) | [追到内层求导触发的重放入口](part06-training/ch35/README.md#s35-6) | [实验](part06-training/ch35/lab/README.md) |
| 36 | [科学计算中的混合精度与数值可靠性](part06-training/ch36/README.md) | [换同形输入检查自动精度与图的读者](part06-training/ch36/README.md#s36-7) | [实验](part06-training/ch36/lab/README.md) |
| 37 | [大规模 AI4S 训练系统的架构案例](part06-training/ch37/README.md) | [从同一批轮号计算互斥的训练与评估时间](part06-training/ch37/README.md#s37-5) | [实验](part06-training/ch37/lab/README.md) |

综合课 · [快了一半的作业能否交付](part06-training/capstone/README.md)

### [第七篇　推理与运行时](part07-inference/README.md)

沿一份科学请求，跟踪在途批次、跨步状态和最后一位读者。

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 38 | [大模型推理框架的哪些假设需要重新审视](part07-inference/ch38/README.md) | [哪种工作可以在一次迭代后重新调度](part07-inference/ch38/README.md#s38-8) | [实验](part07-inference/ch38/lab/README.md) |
| 39 | [多步模拟的状态管理与生命周期](part07-inference/ch39/README.md) | [换槽后回到原成员的下一份输入](part07-inference/ch39/README.md#s39-5) | [实验](part07-inference/ch39/lab/README.md) |
| 40 | [动态请求调度、集合推理与异构组批](part07-inference/ch40/README.md) | [短单先行时怎样给长任务留位置](part07-inference/ch40/README.md#s40-7) | [实验](part07-inference/ch40/lab/README.md) |
| 41 | [科学计算中的缓存体系与失效机制](part07-inference/ch41/README.md) | [新计划来了，先问旧地址还有谁在用](part07-inference/ch41/README.md#s41-8) | [实验](part07-inference/ch41/lab/README.md) |
| 42 | [需要梯度的推理与动态求解器执行](part07-inference/ch42/README.md) | [试算为何不能提前算作交付](part07-inference/ch42/README.md#s42-6) | [实验](part07-inference/ch42/lab/README.md) |
| 43 | [面向 AI4S 的推理运行时架构设计](part07-inference/ch43/README.md) | [查一次真实的生产完成与复制未完](part07-inference/ch43/README.md#s43-10) | [实验](part07-inference/ch43/lab/README.md) |

综合课 · [第一份越界的场](part07-inference/capstone/README.md)

### [第八篇　系统设计与实践](part08-system-design/README.md)

从真实热点、评估方法到两个完整项目，最后独立审查一次陌生负载。

| 章 | 正文 | 工程问题 | 实践 |
|---|---|---|---|
| 44 | [如何从模型热点发现具有研究价值的问题](part08-system-design/ch44/README.md) | [查一项恢复以后仍然留下的错误](part08-system-design/ch44/README.md#s44-8) | [实验](part08-system-design/ch44/lab/README.md) |
| 45 | [AI4S Benchmark 的设计与可信性能评估](part08-system-design/ch45/README.md) | [给主要判线与追加探索分开签字](part08-system-design/ch45/README.md#s45-13) | [实验](part08-system-design/ch45/lab/README.md) |
| 46 | [综合项目一　构建图模拟器的高效计算后端](part08-system-design/ch46/README.md) | [判断位置与连接改变后该重建什么](part08-system-design/ch46/README.md#s46-16) | [实验](part08-system-design/ch46/lab/README.md) |
| 47 | [综合项目二　设计多步 AI4S 推理运行时](part08-system-design/ch47/README.md) | [两份观测相等，谁有权合并](part08-system-design/ch47/README.md#s47-13) | [实验](part08-system-design/ch47/lab/README.md) |
| 48 | [面对陌生模型的独立技术评审](part08-system-design/ch48/README.md) | [坐标移动时，为什么光有转置不够](part08-system-design/ch48/README.md#s48-4) | [实验](part08-system-design/ch48/lab/README.md) |

综合课 · [三台仪器停在同一处](part08-system-design/capstone/README.md)

## 合上书之前

先做[第 48 章独立工单](part08-system-design/ch48/assignment.md)，再用[五项结业评审](guide/final-review.md)检查自己。面对一项陌生的工作，能否画出结果交给用户之前的最后一步，找到一处可以改变的软件实现，再写出足以让自己撤回提议的对照实验？
