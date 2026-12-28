# 写给接到第一份科学模型的工程师

[AI Infra 一本通](../../README.md) · [AI4S 全书目录](../README.md) · [模型路线](model-routes.md) · [实验环境](experiments.md) · [结业评审](final-review.md)

你可能已经调过大模型的训练并行、推理批次和缓存，知道一次长尾会让整套系统等多久。今天有人带来两张同形的表。第一张代表一个场，第二张代表会移动的点。他说两份输入都很小，先按长度并在一起跑吧。

第 1 章从这份工作开始。遇到陌生名词，先问它会改变哪一项工程决定。为分清一次不可省略的反向，我们会手算导数。为认出搬错的频率，我们会跟踪一个偏离原点的亮点。为查清一份迟到的回复，我们会真的终止进程。不需要先学完一门学科才打开第一篇。

## 三种读法

**第一次系统读。** 先走第一篇的四章，学会给一次应用画出工作范围。再从总目录挑自己负责的一层，补齐表中的直接先修。每一篇的综合课都给你一个需要独立作出的决定。

**正在查问题。** 按一个模型选读。[七条模型路线](model-routes.md)各沿一个输入追七个位置。每到一处，先预测程序应该收到什么、原来的解释可能错在哪里，再看图和实测。

**准备立项。** 先在第 44 章学习淘汰一个看好的机会。在第 46、47 章交出原型与对照，再独立做第 48 章。合上书之前，最后五次答辩要把局部数字带回用户的交付。

把自己的第一次判断写在纸上。改过一次主意以后，再去看是哪一项新证据改变了它。这一行通常比一整页速度数字更值得保留。

## 逐章先修

每一行列出直接依赖。若能独立完成第三栏的任务，可以从该章开始。第 48 章有单独的[一小时工单](../part08-system-design/ch48/assignment.md)，可在阅读讲解前作答。

| 章 | 直接先修 | 进入时需要的能力 |
|---|---|---|
| [1 AI4S 全景与 AI Infra 的新任务](../part01-workloads/ch01/README.md) | 起点 | 能区分模型训练、推理和一次请求即可。给一张位置表，先说出自己缺少的上下文。 |
| [2 从 Transformer 工作负载走向科学计算工作负载](../part01-workloads/ch02/README.md) | [1](../part01-workloads/ch01/README.md) | 能说出一行是格点、粒子还是位置对，并指出它从谁读取。 |
| [3 AI4S 的核心计算模式与性能分析方法](../part01-workloads/ch03/README.md) | [2](../part01-workloads/ch02/README.md) | 能区分一批样本、一次更新与整条轨迹，先数一次合格交付。 |
| [4 全球 AI4S 基础设施的软件栈与产业技术路线](../part01-workloads/ch04/README.md) | [3](../part01-workloads/ch03/README.md) | 在两条有交叠的时间线上找出完成时刻，把容量与流量分开。 |
| [5 科学数据如何挑战传统 Tensor 抽象](../part02-pytorch/ch05/README.md) | [2](../part01-workloads/ch02/README.md) | 用四点图与三步请求说清连接、批量与时间标签。 |
| [6 从 ATen Dispatcher 到 torch_npu 的执行路径](../part02-pytorch/ch06/README.md) | [5](../part02-pytorch/ch05/README.md) | 能追踪一次索引读取的地址，理解视图与真实复制的差别。 |
| [7 PyTorch Autograd 的系统架构与 AI4S 工作负载](../part02-pytorch/ch07/README.md) | [6](../part02-pytorch/ch06/README.md) | 能把 PyTorch 的一次调用区分为声明、分派和实际执行。 |
| [8 高阶自动微分的性能瓶颈与优化](../part02-pytorch/ch08/README.md) | [7](../part02-pytorch/ch07/README.md) | 画出一阶求导图，指出哪条导数本身还会被下一位消费者读取。 |
| [9 不规则图计算与 PyG、DGL 的框架抽象](../part02-pytorch/ch09/README.md) | [5](../part02-pytorch/ch05/README.md) | 能在两张小图组批后恢复原始节点和接收编号。 |
| [10 科学模型中的算子扩展与自定义梯度](../part02-pytorch/ch10/README.md) | [6](../part02-pytorch/ch06/README.md)、[7](../part02-pytorch/ch07/README.md)、[9](../part02-pytorch/ch09/README.md) | 能读算子声明、追反向路径并写出边消息被送到哪一行。 |
| [11 PyTorch、JAX 与科学计算框架的设计差异](../part02-pytorch/ch11/README.md) | [7](../part02-pytorch/ch07/README.md) | 能区分输入梯度、参数梯度和需要继续求导的量。 |
| [12 AI4S 计算图的典型结构与编译挑战](../part03-compilers/ch12/README.md) | [3](../part01-workloads/ch03/README.md)、[6](../part02-pytorch/ch06/README.md) | 对齐 CPU 事件与设备完成时刻，能读一行 ATen 调用的输入和输出。 |
| [13 TorchDynamo、FX 与动态图捕获](../part03-compilers/ch13/README.md) | [12](../part03-compilers/ch12/README.md) | 能区分前端捕获图、后端图与一次真实执行。 |
| [14 AOTAutograd 与前后向联合优化](../part03-compilers/ch14/README.md) | [7](../part02-pytorch/ch07/README.md)、[13](../part03-compilers/ch13/README.md) | 能解释反向图为何需要前向值，能保存 FX 图及一份原始参照。 |
| [15 动态 Shape、动态拓扑与编译缓存](../part03-compilers/ch15/README.md) | [13](../part03-compilers/ch13/README.md) | 能把图中断与内容依赖定位到第一条语句。 |
| [16 Inductor、XLA、TorchAir 与 GE 的实现思路](../part03-compilers/ch16/README.md) | [11](../part02-pytorch/ch11/README.md)、[13](../part03-compilers/ch13/README.md) | 能让同一小程序以显式状态循环和 FX 两种方式交出末态。 |
| [17 面向图计算、频域与张量收缩的编译优化](../part03-compilers/ch17/README.md) | [9](../part02-pytorch/ch09/README.md)、[15](../part03-compilers/ch15/README.md)、[16](../part03-compilers/ch16/README.md) | 能识别边输入的三段含义、匹配动态条件、在生成图查找真实中间量。 |
| [18 从 AI4S 工作负载重新审视 GPU 与 NPU 架构](../part04-cann-and-kernels/ch18/README.md) | [3](../part01-workloads/ch03/README.md)、[5](../part02-pytorch/ch05/README.md) | 能按输入步幅算出地址和逻辑字节，把数据生命周期画在时间线上。 |
| [19 不规则访存与 Gather、Scatter 算子](../part04-cann-and-kernels/ch19/README.md) | [9](../part02-pytorch/ch09/README.md)、[18](../part04-cann-and-kernels/ch18/README.md) | 能追踪从节点到边的读取并按硬件访问粒度画地址。 |
| [20 分段归约、原子操作与长尾负载](../part04-cann-and-kernels/ch20/README.md) | [19](../part04-cann-and-kernels/ch19/README.md) | 能说明读与反向散写的关系，给定重复目标可以手算正确输出。 |
| [21 稀疏计算与 cuSPARSE、CANN 相关能力](../part04-cann-and-kernels/ch21/README.md) | [20](../part04-cann-and-kernels/ch20/README.md) | 能从连续编号、空行和行长构造一个逐段求和参照。 |
| [22 FFT、复数计算与科学计算数学库](../part04-cann-and-kernels/ch22/README.md) | [5](../part02-pytorch/ch05/README.md)、[18](../part04-cann-and-kernels/ch18/README.md) | 能用实数或复数每项字节与实际步幅核算一份变换输入。 |
| [23 Einsum、张量收缩与 cuTENSOR](../part04-cann-and-kernels/ch23/README.md) | [12](../part03-compilers/ch12/README.md)、[18](../part04-cann-and-kernels/ch18/README.md) | 能按张量轴追踪视图与分配，辨别计算图和真实调用。 |
| [24 等变计算与 NVIDIA cuEquivariance](../part04-cann-and-kernels/ch24/README.md) | [7](../part02-pytorch/ch07/README.md)、[23](../part04-cann-and-kernels/ch23/README.md) | 能追坐标导数和带下标的通道收缩。旋转与表示规则就地讲解。 |
| [25 三角计算、特殊注意力与算子融合](../part04-cann-and-kernels/ch25/README.md) | [7](../part02-pytorch/ch07/README.md)、[18](../part04-cann-and-kernels/ch18/README.md) | 能为一个共享输入累加反向贡献，并单独估计一个工作块的活跃数据。 |
| [26 Ascend C 自定义算子开发、调优与工程接入](../part04-cann-and-kernels/ch26/README.md) | [10](../part02-pytorch/ch10/README.md)、[20](../part04-cann-and-kernels/ch20/README.md) | 能写一个注册与反向齐全的 CPU 参照，能说明分段归并需要的地址和任务表。 |
| [27 从张量并行走向科学计算的域分解](../part05-distributed/ch27/README.md) | [3](../part01-workloads/ch03/README.md)、[5](../part02-pytorch/ch05/README.md) | 给出一份带编号的场或图，能推算哪个对象先装不下。 |
| [28 分布式图计算、图划分与负载均衡](../part05-distributed/ch28/README.md) | [9](../part02-pytorch/ch09/README.md)、[27](../part05-distributed/ch27/README.md) | 能分别列出源和目标节点，知道一个切口会让哪项输入成为远端依赖。 |
| [29 Halo Exchange 与邻域通信](../part05-distributed/ch29/README.md) | [27](../part05-distributed/ch27/README.md) | 能区分内部切口、真实边界和不同时间版本。 |
| [30 分布式 FFT 与全局数据重排](../part05-distributed/ch30/README.md) | [22](../part04-cann-and-kernels/ch22/README.md)、[27](../part05-distributed/ch27/README.md) | 能核对变换方向与原长，并为一条完整轴标出本地所有者。 |
| [31 NCCL、HCCL 与 AI4S 通信模式](../part05-distributed/ch31/README.md) | [27](../part05-distributed/ch27/README.md) | 能从各进程的局部结果写出所需的全局结果。光环与铅笔在章内给缩图。 |
| [32 科学数据集、存储系统与数据加载](../part06-training/ch32/README.md) | [3](../part01-workloads/ch03/README.md)、[5](../part02-pytorch/ch05/README.md) | 能给一个输入窗口标出有效时间和必要布局，画出数据准备与计算交接点。 |
| [33 不规则样本、动态组批与训练目标](../part06-training/ch33/README.md) | [31](../part05-distributed/ch31/README.md)、[32](../part06-training/ch32/README.md) | 能列出属于本次更新的样本键与全局归约规则。 |
| [34 分布式训练与模型状态管理](../part06-training/ch34/README.md) | [7](../part02-pytorch/ch07/README.md)、[27](../part05-distributed/ch27/README.md) | 能区分被反向引用的存储与参数状态，知道一次分片在哪里恢复完整形状。 |
| [35 高阶导数、长轨迹与激活重计算](../part06-training/ch35/README.md) | [8](../part02-pytorch/ch08/README.md)、[34](../part06-training/ch34/README.md) | 能逐项核对参数梯度，找到峰值处真正同时存活的状态。 |
| [36 科学计算中的混合精度与数值可靠性](../part06-training/ch36/README.md) | [3](../part01-workloads/ch03/README.md)、[7](../part02-pytorch/ch07/README.md) | 能安排全程计时和独立梯度对照。精度、舍入与误差传播在本章建立。 |
| [37 大规模 AI4S 训练系统的架构案例](../part06-training/ch37/README.md) | [25](../part04-cann-and-kernels/ch25/README.md)、[33](../part06-training/ch33/README.md)、[34](../part06-training/ch34/README.md)、[36](../part06-training/ch36/README.md) | 知道成对状态有效范围、全局损失与状态峰值，并能设置质量门槛。 |
| [38 大模型推理框架的哪些假设需要重新审视](../part07-inference/ch38/README.md) | [2](../part01-workloads/ch02/README.md) | 能用自回归请求解释前缀有效期，并区分物理步与成员轴。 |
| [39 多步模拟的状态管理与生命周期](../part07-inference/ch39/README.md) | [38](../part07-inference/ch38/README.md) | 能区分调度器选择、状态更新与用户结果提交三件事。 |
| [40 动态请求调度、集合推理与异构组批](../part07-inference/ch40/README.md) | [39](../part07-inference/ch39/README.md) | 能将逻辑成员映射到物理槽，并解释一次抢占后哪些状态不能丢。 |
| [41 科学计算中的缓存体系与失效机制](../part07-inference/ch41/README.md) | [5](../part02-pytorch/ch05/README.md)、[39](../part07-inference/ch39/README.md) | 能识别共享存储和逻辑身份，知道哪些量可能在同形条件下变化。 |
| [42 需要梯度的推理与动态求解器执行](../part07-inference/ch42/README.md) | [7](../part02-pytorch/ch07/README.md)、[39](../part07-inference/ch39/README.md) | 能判断一次梯度查询需要保留到哪里，写出一个候选步与已提交状态的区别。 |
| [43 面向 AI4S 的推理运行时架构设计](../part07-inference/ch43/README.md) | [40](../part07-inference/ch40/README.md)、[41](../part07-inference/ch41/README.md)、[42](../part07-inference/ch42/README.md) | 能分别解释调度兼容性、失效条件和求导边界。具备这三项才设计公共执行接口。 |
| [44 如何从模型热点发现具有研究价值的问题](../part08-system-design/ch44/README.md) | [3](../part01-workloads/ch03/README.md)、[4](../part01-workloads/ch04/README.md) | 能指出一次交付的关键路径，并从实现表找到一个应比较的已有方案。 |
| [45 AI4S Benchmark 的设计与可信性能评估](../part08-system-design/ch45/README.md) | [3](../part01-workloads/ch03/README.md)、[44](../part08-system-design/ch44/README.md) | 能写出一条可推翻的假设，并把质量、设备和计时条件定在同一个交付窗口。 |
| [46 综合项目一　构建图模拟器的高效计算后端](../part08-system-design/ch46/README.md) | [17](../part03-compilers/ch17/README.md)、[21](../part04-cann-and-kernels/ch21/README.md)、[26](../part04-cann-and-kernels/ch26/README.md)、[29](../part05-distributed/ch29/README.md)、[45](../part08-system-design/ch45/README.md) | 能读图改写、选择图后端、验证域切分和设置公平基准。接入昇腾按真实能力划界。 |
| [47 综合项目二　设计多步 AI4S 推理运行时](../part08-system-design/ch47/README.md) | [43](../part07-inference/ch43/README.md)、[45](../part08-system-design/ch45/README.md) | 能实现受控状态提交、调度与复用，并在计时前冻结比较口径。 |
| [48 面对陌生模型的独立技术评审](../part08-system-design/ch48/README.md) | [30](../part05-distributed/ch30/README.md)、[46](../part08-system-design/ch46/README.md)、[47](../part08-system-design/ch47/README.md) | 能算全局换轴，能分开工程与科学两份判决，能核验运行时身份和完整交付。 |

[AI Infra 一本通](../../README.md) · [AI4S 全书目录](../README.md) · [模型路线](model-routes.md) · [实验环境](experiments.md) · [结业评审](final-review.md)
