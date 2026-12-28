# 第 4 章　全球 AI4S 基础设施的软件栈与产业技术路线

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [全景与工作负载](../README.md) · [上一章](../ch03/README.md) · [篇末综合课](../capstone/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

<details>
<summary>本章目录</summary>

- [4.1 怎样读一张产业软件栈地图](#s4-1)
- [4.2 行业框架把哪些工作接了过去](#s4-2)
- [4.3 把一次归并送到 PyTorch 和 CUDA](#s4-3)
- [4.4 为什么编译器收到的工作会变样](#s4-4)
- [4.5 在昇腾栈逐层核实同一条请求](#s4-5)
- [4.6 现成库能替我们做多少工作](#s4-6)
- [4.7 当用户把推理改成训练](#s4-7)
- [4.8 怎样决定下一笔研发投入](#s4-8)
- [4.9 实验课　评审一项声称已经覆盖的能力](#s4-9)
- [4.10 本章总括　给每一条箭头写上责任](#s4-10)

</details>

部门收到一份立项申请。天气组正在把一套网格预测程序接到昇腾上。材料组也发来消息，说每一轮都得把很多邻居的贡献加回到各自的位置。两边都花了不少时间整理下标。申请人在最后写道，“建议为科学计算增加一套后端，先补齐图归约”。

你面前有上一章的三条 CPU 记录。

```text
109  field/scatter
     114  aten::index_add_
          116  aten::scatter_add_
```

一个团队想改上面的框架接口，另一个团队想在下面写核。还有人提醒，行业里可能早就有满足这项需求的库。

**假如第一笔预算只够支持一个方向，你愿意先给哪一项工作？要看到什么，才会把预算改交给另一支团队？**

本章要陪你亲手审完这份申请。我们将读两条行业应用的调用路径，在 PyTorch 与 JAX 里核对同一个小算例，查到昇腾的注册表、算子适配、计算图转换和设备库接口，最后拿两份可运行的实现做对照。每走过一层，都要把已经知道的事实与还欠的那一项证据分开。

<a id="s4-1"></a>

## 4.1　怎样读一张产业软件栈地图

<a id="s4-1-1"></a>

### 4.1.1　“后端”两个字落在哪个调用者后面

推理工程师说要换一个后端，可能只是要把结果从本地文件换成对象存储。做 PyTorch 的同事说要增加一种设备后端，可能要处理张量、设备、流、分配器、算子分派与自动微分。编译器工程师听到同一句话，想到的可能是接收一段图，把它变成指定硬件可以运行的程序。

三种工作都能被称作后端。直接拿产品名称开会，十分钟以后每个人都能画出一张很有道理的图，三张图却从不同位置开始。

先给申请人一个很小的任务。**写出你希望接手的上一个调用者，以及要交还给它的结果。** 例如“接收一张 PyTorch 的 FX 图，返回一个调用后能得到正确张量的可执行对象”。这样，前端捕获、算子分解、图优化和设备执行之间就出现了可供检查的边界。又例如“给定端点编号和消息，在一张指定的输出表上累加，并尊重调用者当前的流”。这时讨论就能集中到具体的张量语义、设备接口与异步行为。

![图 4-1　从同一份预报应用往下走。在三个不同的接口旁填上“后端”，每次需要接收的对象与完成条件都变了。](figures/back.svg)

第一件值得保留的研发习惯，是在接到“缺后端”的工单时找一句真正能写成接口的话。写不下去的位置，往往就是还没弄清楚的责任。

<a id="s4-1-2"></a>

### 4.1.2　把一次请求沿职责拆开

接着画一张比产品列表更有用的图。这次从一次预报的输出开始，逐段追问谁知道什么。

**应用与运行时知道用户要哪些结果。** 起报时刻、预报时效、成员编号和写到哪里，都属于这份工作。Earth2Studio 的运行接口是一个很好的阅读样本。它能把一批预报任务拆开，驱动模型和数据源，并把需要的结果交给输出方。若一份结果已经写过，重复启动后是否还会写一次，不能指望一个矩阵乘法库回答。

**领域模型知道一行特征的科学含义。** 网格模型知道哪里存节点，哪里存边，哪些层会把两端特征送到一起。几何模型知道某三个分量是一支随坐标转动的向量。PhysicsNeMo 等领域框架把这些约定组织成可复用的模块。这里的一个配置开关有时就能消掉整张中间表。

**通用框架知道张量与程序的语义。** PyTorch 需要维护形状、步幅、元素类型、设备、别名关系和求导历史。JAX 允许使用者把求导、批量化和编译等变换作用到函数上。两套系统都可能把一个用户表达式改写为更小的计算步骤。只核对 Python 函数名会漏掉这些变化。

**图编译系统看到的是一段程序。** 例如，`torch.compile` 可以把捕获的图送到指定后端。TorchAir 为昇腾提供这样一类入口。在另一条路线中，JAX 能给出 StableHLO 等中间表示，交由 XLA 等编译实现继续处理。到这层可以问，“这个临时表会不会被另一项操作直接消费”“两次写入能否安全地合并”。若模型早已把关系信息丢掉，编译器也可能只看见一串普通整数索引。

**库、设备运行时与硬件执行具体工作。** CUDA 生态里能看到通用张量核、cuFFT 之类的数学库，也能看到 cuEquivariance 这样的领域库。昇腾上，`torch_npu` 负责把 PyTorch 请求接入设备，适配代码可能通过 CANN 的算子接口和运行时提交工作。到了具体执行阶段，布局、临时工作区、流间等待和设备资源都能改变结果交付的时间。

**通信系统负责跨设备的数据交接。** NCCL、HCCL 提供集合通信等原语。是否要交换网格边界、哪些节点的特征由另一台设备持有，往往在更高层才知道。通信库可以高效地完成一次给定的传递，却无法从一份平铺的缓冲区自动恢复已经丢失的节点身份。

![图 4-2　按责任读软件栈。应用任务和领域模型在上，通用框架可以走立即执行或图编译。跨卡交接可能从多个层次发起。左右两路只画有共同问题的部分。](figures/map.svg)

这几段并不是一次调用必须依次访问的六层。应用可以直接调用数学库，领域算子也可以在图内以一个整体存在。即使同一家厂商发布的两个项目都出现在图里，也要查它们在当前产品里是否真的相接。下一节会把两条独立的 NVIDIA 项目路径分别走一遍。

<a id="s4-1-3"></a>

### 4.1.3　给“支持”写上能够复查的条件

假设有人在库手册里找到 `index_add`，就在表格里填了一个绿色对勾。把鼠标移到这个勾上，至少应该能展开下面几类材料。

| 你已经看到什么 | 它允许你说什么 | 还不能代替哪项检查 |
|---|---|---|
| 手册与操作声明 | 有这个接口，知道参数怎样传 | 安装包是否注册到相应设备 |
| 固定版本的注册与生成代码 | 找到了这份构建的候选入口 | 该输入实际选中了哪个分支 |
| 捕获图和转换结果 | 明确某种图能表示或转换到哪一步 | 编译是否成功、设备实际做了什么 |
| 目标机事件与数值对照 | 该环境下，这份输入确实执行并通过相应检查 | 换形状、求导目标或版本后仍满足要求 |
| 完整服务的验收 | 给定范围内取得了可以交付的结果 | 另一份业务也能直接照用 |

这几项证据可以从不同方向取得。Graph 模式有转换边界，立即执行也可以直接到设备。某个模型的端到端结果正确，还可能掩盖一处代价很大的主机回退。因此调查表应该允许一行有几格已经核实、有几格仍然未知。

我们约定本章每次出现“已验证”都带上相应范围。PyTorch、JAX、Earth2Studio 的工作项构造、几何描述与候选归约有实际 CPU 观察。昇腾侧还会在已安装的扩展中查询注册，用图元数据运行一次真实的转换入口。本机没有取得可用的 NPU 或 CUDA 整网执行记录。表里这些空白都要留下来，不能把它们填成“缺失”，也不能填成“可上线”。

<a id="s4-1-4"></a>

### 4.1.4　先把两支团队的委托放在一起

天气组的接收者可能是网格节点。从许多格点传来的消息到达同一个节点，输出行数由目的网格决定。若几何、分区和编号不动，明天早晨还可能使用今天那份连接。实际天气值每天都变。

材料组的接收者可能是一颗移动的原子。它需要把邻居的贡献合起来。到了这条归并语句，和天气组很像。再往前看，谁是邻居却可能刚刚变化，消息还可能需要符合旋转约定。再往后看，用户也许还要从能量算出力，甚至用力的误差更新参数。

![图 4-3　把两份委托各自向归并处靠拢。中间能抽出同一条求和规则，左边的建边条件和右边的求导责任仍然分开。](figures/tickets.svg)

如果只看中间一行，我们有理由研究一个公共的归并接口。若把两头也一起抄到公共实现里，则必须解释为什么两个团队能共用同一份复用和验收规则。先带着这个分歧去查现有软件。

<a id="s4-2"></a>

## 4.2　行业框架把哪些工作接了过去

<a id="s4-2-1"></a>

### 4.2.1　从两次起报开始阅读 Earth2Studio

先拿起天气组的外层程序。假设有两个起报时刻，某日零时和中午十二时。每次都要做到 24 小时以后，而且各要三位成员，编号为 3、7、9。手里有三个工作进程。应该给每个进程分配几份任务？

读者也许已经心算出 $2\times3=6$ 份，一人两份。先把答案留着。打开 [Earth2Studio 的 Pipelines and Runners 说明](https://nvidia.github.io/earth2studio/main/userguide/components/execution/)，再翻到提交 `afcd58c7…` 的 [WorkItem 定义](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L60-L75)。一项工作包含起报时刻 `time`、最终预报时效 `final_lead_time`，以及可选的一组 `member_ids`。注意最后是**一组**成员。

[生成列表的程序](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L107-L142)先检查时刻与时效，然后按时间遍历成员，为每一组构造一个工作项。若指定 `member_batch=2`，三个人并没有消失，但是同一个起报时刻下的 3 和 7 会一起行动。

| 工作项 | 起报时刻 | 最终时效 | 这一项的成员 |
|---|---|---|---|
| 0 | 当日 00 时 | 24 h | 3、7 |
| 1 | 当日 00 时 | 24 h | 9 |
| 2 | 当日 12 时 | 24 h | 3、7 |
| 3 | 当日 12 时 | 24 h | 9 |

假设每次模型推进 6 小时，24 小时对应四次外部推进。表里的四行却来自分组方式。把最终时效改成 48 小时，工作项仍然可以只有四个。把组宽改成 1，工作项就变成六个。不要把“有多少份要调度的工作”与“一份工作内部还要走几步”合并成同一项统计。

![图 4-4　两个起报时刻、三个成员。组宽从 1 变为 2 再变为 3，观察可独立交给进程的工作项数量。](figures/items.svg)

<details>
<summary>对照例题 · 两个起报时刻，三位工作进程</summary>

| 条件 | 结果与判断 |
|---|---|
| 每项最多几位成员 2 | 组宽 2，共 4 项。 进程 0 00时 \[3,7\] 00时 \[9\] 合计 3 份成员 · 进程 1 12时 \[3,7\] 合计 2 份成员 · 进程 2 12时 \[9\] 合计 1 份成员 · 首个时刻包含成员 7 的工作项，其组首是 3。 |
| 每项最多几位成员 3 | 组宽 3，共 2 项。 进程 0 00时 \[3,7,9\] 合计 3 份成员 · 进程 1 12时 \[3,7,9\] 合计 3 份成员 · 进程 2 合计 0 份成员 · 首个时刻包含成员 7 的工作项，其组首是 3。 |

</details>

[distribute_work](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L218-L266)接收的是已经构造好的列表。它依工作项个数给不同进程分配连续的片段。拿四项除以三个进程，商是 1，余数是 1，第一位多领一个。于是进程 0 得到 0、1，进程 1 得到 2，进程 2 得到 3。若改看各自承担的成员数，结果却是 3、2、1。

我们在本地取了这一提交的完整 `work.py`，核验文件摘要后，用[独立程序](lab/workitem.py)直接调用其中的工作构造、成员种子与分配函数。没有下载预报权重。下表是[两轮相同的观察](lab/README.md#data-workitem-json)。

| 成员组宽 | 工作项总数 | 三个进程各得几项 | 三个进程各含几份成员 |
|---|---:|---|---|
| 1 | 6 | 2、2、2 | 2、2、2 |
| 2 | 4 | 2、1、1 | 3、2、1 |
| 3 | 2 | 1、1、0 | 3、3、0 |

最后一行甚至出现一位没领到工作的人。单项内部的批量增加了，可同时分出去的项反而变少。此时判断哪一档更快，需要知道一份两成员批的真实成本、获取数据时能共享多少，以及最慢进程何时写完。只凭上表还不能挑出赢家。另一个更便宜的检查是传入重复成员 `[3,7,7]`。所查构造器拒绝了它，因为同一个交付位置不能由两个工作项各自覆盖。

<a id="s4-2-2"></a>

### 4.2.2　同一位成员在不同批次里，还是同一条轨迹吗

有位维护者提出，将组宽改成 2 以后，只要工作清单中还包含成员 7，预测就可以按原始成员号逐项对比。我们查两处代码。

第一处 [member_seed](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/work.py#L189-L215)接收基础种子、起报时刻和成员号。给定这三个输入，工作分给几台设备不影响这个函数的返回。以基础种子 91、2020 年 1 月 1 日零时为例，若用成员 7 调用它，三种分组方式下都得到同一个整数。

第二处 [PrognosticRunner.run_item](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L586-L609)却提醒我们查另一个问题，调用者究竟送进去了哪个成员号？在这个提交中，给模型设置批次随机流时取的是本组第一位成员的编号。再读 [_seed_model](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L297-L310)，还要看模型是否声明随机性、是否提供了设置随机流的方法。

| 目标成员 | 所在组 | 直接用成员 7 得到的种子 | 用本组首员得到的种子 |
|---|---|---:|---:|
| 7 | 仅 7 | 1099535458949508503 | 1099535458949508503 |
| 7 | 3、7 | 1099535458949508503 | 1099531060902995659 |

![图 4-5　上游的种子函数没有改变，调用者送入的成员身份却可能变了。只测函数本身会漏掉分组变化。](figures/seed.svg)

这里我们实际调用了种子函数，按所查运行器的组首规则复算第二列输入。没有运行某个随机天气模型。因此这份材料给出的结论是，**如果要求同一成员换批后仍逐位复现，需要再查模型从整组随机流里怎样取数**。它没有证明每种随机模型的最终场都会不同，也没有证明所有输入扰动与内部随机步骤都共用这一份流。

若产品的验收对象是整个集合的统计分布，允许的实现变化可能更宽。若要求恢复某个成员在故障前已经发布的轨迹，约定就更严格。第一种服务可以讨论统计误差与抽样，第二种服务可能要保留分组历史、生成状态，或使用独立的成员随机流。实现并行调度时先把这项条件写在测试里，比事后拿两张图猜哪里出现随机差异便宜得多。

<a id="s4-2-3"></a>

### 4.2.3　模型返回以后，谁在宣布这一项完成

沿着同一份 `run_item` 继续读到[预测循环末尾](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/runner.py#L596-L620)。运行器取得初态、处理扰动，根据配置可能先发布初始条件。随后它为模型准备外部驱动量，创建迭代器，取得下一份输出，后续还可以把当前步所需的数据送回迭代器。`finally` 中关闭迭代器。这里的推进状态和输出流已经有了明确的交接位置。

换到 [Pipeline 的执行循环](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L358-L391)。外层遍历本进程收到的工作项，内部从运行器拿到多个时刻、多个名字的输出。沿 [交付函数](https://github.com/NVIDIA/earth2studio/blob/afcd58c7bfc7cd7397d16874af9c9b5464c61dc8/earth2studio/run/pipeline.py#L447-L462)往下，还可能重映射网格、评分、补集合轴以及写出。回到内部工作项结束处，可以找到 `outputs.flush()`。外层是在 `_run_item` 返回后才走到 `_mark_done`。

![图 4-6　从工作列表读到完成标记。把运行器交出一帧、输出后端完成这批工作、进度登记三处分别圈出。](figures/pipeline.svg)

上一章问过秒表应该停在哪里。现在就能把答案落到几行代码上。若业务只要求模型交下一帧，记录迭代器交回结果的位置就有意义。若承诺一项预报可以从后端读到，还得核对 `write` 和 `flush` 的实际语义。尤其是网络存储、后台写出和外部副本，不能从一个叫作 flush 的函数名自动推出所有端都已持久化。若允许崩溃恢复，再问进度标记与结果可读之间是否可能留下缺口。

到这里，我们可以给天气平台先提一项无需写设备核的检查。改变成员组宽前后，记录模型进入次数、每次真正包含的成员、各进程最后一份写出确认和完整成员集合。若差异主要来自最后一个进程仍承担一整组成员，先改任务划分或调度比优化一个短小的逐点加法更值得试。

<a id="s4-2-4"></a>

### 4.2.4　切到 PhysicsNeMo，问题从成员变成一条边

现在单独看另一份行业实现。下面阅读的是 [PhysicsNeMo 的 MeshGraphNet](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)。我们没有把刚才的预报任务说成一定调用了这个模型。选择它的理由是它把另一类重要的工程决定直接摆在了构造函数里。

打开提交 `152ce8b5…` 中的[模型构造与入口](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L202-L273)。从第 231 行起，模型把处理器深度、隐藏通道数、归约方式、`do_concat_trick` 和部分重算相关参数交给处理器。到第 246 行，`forward` 才接到节点表、边表和图。于是有两组不同的决定。网络构造时已经挑好一类计算方式，请求进来时才有当前节点数、边数与连接内容。

第一章读过两种投影。这里再查[边块的选择条件](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_edge_block.py#L66-L97)和[分投影实现](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_graph_mlp.py#L461-L495)。在合适的权重共享条件下，模型能先在节点上完成部分投影，避免同一个节点随每条边重复执行相同的计算。第三章的对照已经取消了拼接，却仍在逐边投影。若要给用户选最快路线，还欠这个现成开关一次同题比较。

再沿[节点更新用到的 PyG 辅助函数](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L290-L304)看下去。它将接收编号和输出大小交给 `torch_scatter.scatter`，归约方式来自上层配置。我们本章要研究的是其中按目的端求和的共同需求。它可以在另一份程序里用 `index_add` 来表达，仍需要分别确认当前库的真实调用。

![图 4-7　两条行业路径各自的状态所有者。上方按起报、成员和时效组织交付，下方按节点、边和层次组织一次前向。把两条调用图分开，才看得见复用的边界。](figures/owners.svg)

给这两份软件各写一条复用建议。可以参考 Earth2Studio 的工作项、输出与完成约定，避免把业务状态塞进算子。可以对照 PhysicsNeMo 的处理器配置和算子组合，避免在已有变体还没参加比较时就提出新核。真正需要拿到下层去比对的第一件东西，现在已经从“支持两个模型”缩小成了“给这些编号上的消息做一次正确的归并”。

<a id="s4-3"></a>

## 4.3　把一次归并送到 PyTorch 和 CUDA

<a id="s4-3-1"></a>

### 4.3.1　先拿五条消息立一份约定

给四个接收者各放两个通道。原状态叫作 `base`。五条待处理消息叫作 `src`，与它们逐行对应的接收编号叫作 `dst`。接收者 0 和 2 会反复出现，1 和 3 不收任何消息。

```python
import torch

base = torch.tensor([[10., 20.], [4., 8.], [1., 2.], [7., 6.]])
dst = torch.tensor([2, 0, 2, 2, 0])
src = torch.tensor([[2., -1.], [3., 4.], [-2., 5.],
                    [1., 2.], [4., -2.]])
y = torch.index_add(base, 0, dst, src, alpha=1)
```

先用手走一遍，让后端团队也能不看程序验算。前两个通道分别相加。同一接收者收到的消息都要算上，原来存着的数也要留下来。`alpha` 只缩放新来的贡献。于是第 $j$ 行的结果为

$$
Y_j=B_j+\alpha\sum_{e:\,\mathrm{dst}[e]=j} S_e .
$$

| 接收者 | 原状态 | 收到的消息编号 | 新贡献之和 | 结果 |
|---|---|---|---|---|
| 0 | 10，20 | 1、4 | 7，2 | 17，22 |
| 1 | 4，8 | 空 | 0，0 | 4，8 |
| 2 | 1，2 | 0、2、3 | 1，6 | 2，8 |
| 3 | 7，6 | 空 | 0，0 | 7，6 |

![图 4-8　按消息原序画五条线。先查两条空行会不会被清零，再查第 2 行收到的三份贡献有没有被最后一份覆盖。](figures/messages.svg)

<details>
<summary>对照例题 · 逐条收下五份贡献</summary>

| 条件 | 结果与判断 |
|---|---|
| 已到达的消息数 5，缩放 α 1 | 已收 5 份，α = 1。 行 0 \[17, 22\] · 行 1 \[4, 8\] · 行 2 \[2, 8\] · 行 3 \[7, 6\] · 当前平方和的一半为 503。 |
| 已到达的消息数 0，缩放 α 1 | 已收 0 份，α = 1。 行 0 \[10, 20\] · 行 1 \[4, 8\] · 行 2 \[1, 2\] · 行 3 \[7, 6\] · 当前平方和的一半为 335。 |
| 已到达的消息数 5，缩放 α 2 | 已收 5 份，α = 2。 行 0 \[24, 24\] · 行 1 \[4, 8\] · 行 2 \[3, 14\] · 行 3 \[7, 6\] · 当前平方和的一半为 761。 |

</details>

为什么偏偏选这么一组数？若原表全零，用错了“清空后求和”还可能得出相同结果。若每行只出现一次，把累加误写成覆盖很难被发现。若所有接收者都出现，错误地用最大目的编号加一推算输出行数也会过关。若所有数据都一样，调乱消息与目的编号的对应关系仍可能完全看不出来。

本次核心样本的值很小，可以精确复算。真实模型里还要指定允许的精度、重复地址上的顺序要求以及无效输入的处理。随书[公共入口](lab/ops.py)先把两套候选都限定为非负且小于接收者数量的整数索引、同宽度、同类型的二维浮点表。下标非法时先返回输入错误。没有把某一后端碰巧容忍的值当作公共约定。

<a id="s4-3-2"></a>

### 4.3.2　同一个数可以交回三份不同的对象

接着取这五条消息，用三个几乎同名的入口交付。

```python
result = torch.index_add(base, 0, dst, src)

buf = torch.empty_like(base)
written = torch.index_add(base, 0, dst, src, out=buf)

owner = base.clone()
reader = owner.view_as(owner)
updated = owner.index_add_(0, dst, src)
```

第一句要交回一份新结果，原来的 `base` 继续可读。第二句指定用 `buf` 接收结果。第三组先构造一个可修改的工作副本，`reader` 同它共享存储。执行 `index_add_` 后，`reader` 也会看到改变。这种两个名字指向同一份存储的关系，通常称为别名关系。

[PyTorch 的原生声明](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8370)在这一小段里同时列出三个入口。`Tensor(a!)` 中的字母用来关联别名集合，感叹号标记可被修改。指定输出的版本把它写在 `out` 上，原地版本把它写在 `self` 上。在这一组声明里，两种常用写法还通过 `structured_delegate` 指向 `index_add.out` 的结构化实现。此处的结构化指生成代码可以共享输出规格处理、调用包装等机制。

![图 4-9　同样四行结果，三条箭头分别写到新表、指定缓冲区和原表。右边那位旧读者在哪一条路上会看见变化？](figures/aliases.svg)

[实际检查](lab/README.md#data-ops-json)记录了三个版本的数值与关键别名关系。再把原始输入设为需要梯度的叶子，试图在普通求导环境直接写它，PyTorch 会拒绝。使用指定输出版本处理需要梯度的输入，本章版本也明确报错。普通函数式版本却可以参与后面的梯度计算。

因此，一句“把分配都换成预分配输出”后面至少欠两项核查。调用者还持有哪些旧值，训练中谁需要沿着结果继续求导？没有把这两项放进测试，三份前向值完全一致仍不足以批准替换。

<a id="s4-3-3"></a>

### 4.3.3　先预测 116 号事件什么时候消失

第三章的 CPU 事件树里，`index_add_` 的下一个重要子项是 `scatter_add_`。当时消息表为 $[256,16]$，索引只有 $[256]$。为什么下一行的索引记录却是 $[256,16]$？

请沿 [index_add_cpu_out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1151-L1198) 往下读。它先检查输出是否就是输入，必要时复制旧值，取得连续索引。随后会为某些输入选择一条利用 `scatter_add_` 的路径。本例多维结果、更新第 0 轴、索引为 Long、`alpha` 等于 1，类型和其余各轴也符合判断。

在[构造扩展索引的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1203-L1230)，沿被更新轴取索引步幅 1，其他轴设为 0，然后调用 `as_strided`。这次用一个视图让同一个编号在所有通道上重复可见。改用本章小表表示，编号 2 出现在第 0 条消息上，两通道都得去第 2 行。让索引看起来有两列，并不要求真的把每个编号复制两遍。

![图 4-10　从五个下标到两列逻辑索引。右列的存储步幅为零，每行的两项仍读同一个数。](figures/expand.svg)

现在可以在试验以前给出一个可被推翻的判断。只改 `alpha` 或只把索引换成 INT32，这个分支的一个条件就不再成立。若运行时仍然看到同一个子项，需要重新检查版本、调用入口和其他路径。

我们用 [CPU 事件探针](lab/ops.py)让四种输入走同一份 `index_add_` 代码，每次输出另与独立 FP64 逐条回放对照，保留父子与形状。

| 索引 | 缩放 | `index_add_` | `scatter_add_` | `select` |
|---|---:|---:|---:|---:|
| INT64 | 1 | 1 | 1 | 0 |
| INT64 | 2 | 1 | 0 | 2 |
| INT32 | 1 | 1 | 0 | 2 |
| INT32 | 2 | 1 | 0 | 2 |

最后一列出现了两次 `select`。再看[后续分支](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1229-L1260)，它先给输出和消息各取一个切片，建立迭代信息，随后按索引移动指向各切片的访问位置。五份消息不要求有五次独立的 Python 切片调用。表里的事件条数也不能当成处理过几条消息的凭据。

![图 4-11　用两个开关做最小对照。把同一条源码判断与四份 CPU 事件并排，观察哪条路径只在一格出现。](figures/dispatch.svg)

<details>
<summary>对照例题 · 查两项条件会把路径带到哪里</summary>

**索引 INT64，把 α 设成 2 关**

audit → aten::index\_add\_ · aten::index\_add\_ → aten::as\_strided · aten::index\_add\_ → aten::scatter\_add\_ · CPU 实际记录，显示与分支有关的事件。第 0 行结果为 \[17, 22\]。

**索引 INT32，把 α 设成 2 关**

audit → aten::index\_add\_ · aten::index\_add\_ → aten::select · aten::select → aten::as\_strided · aten::index\_add\_ → aten::select · aten::select → aten::as\_strided · CPU 实际记录，显示与分支有关的事件。第 0 行结果为 \[17, 22\]。

**索引 INT64，把 α 设成 2 开**

audit → aten::index\_add\_ · aten::index\_add\_ → aten::select · aten::select → aten::as\_strided · aten::index\_add\_ → aten::select · aten::select → aten::as\_strided · CPU 实际记录，显示与分支有关的事件。第 0 行结果为 \[24, 24\]。

</details>

现在能给上章的事件一个更精确的名字了。在这份 CPU 构建和这些输入条件下，`scatter_add_` 是完成原请求的一种内部实现。若把 114 与 116 当成两个独立的上层算子，分别向两支团队派发适配任务，已经可能重复了一次工作。

<a id="s4-3-4"></a>

### 4.3.4　到 CUDA 路线上再找一遍

回到前面的声明。不妨沿 `CUDA: index_add_cuda_out` 找到 [CUDA 端的调用入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459)，再跳到 [index_add_cuda_impl](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1169)。同样先有输出和原状态的处理。接下来的选择已经不同。

第一项值得停下来看的是确定性要求。所查代码在启用确定性算法的分支构造索引列表，将 `source * alpha` 交给采用累加语义的 `index_put_`，随后返回。这说明确定性选项可能改变整条调用路径。性能报告若只留了形状、类型，却没有写这一项，两人运行的程序就可能不一样。

沿另一条分支，源码取到每个索引对应的切片大小、源元素总数、索引长度和当前 CUDA 流。在[可以采用 32 位地址计算的路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1196-L1252)里，还能看到以 `numIndex <= 16` 分开小、大索引实现的判断。小索引路径有让线程迭代索引的安排，另一侧还会判断索引访问和切片读取如何组织。

这里的“32 位”又是一个容易写错的字段。输入表中每个目的编号采用 INT32 还是 INT64，是索引值本身的类型。某个张量在现有形状和步幅下能否使用较窄的偏移计算，是寻址范围问题。第一个条件不能直接替代第二个。

![图 4-12　将 CPU 与 CUDA 置于同一份声明下面。左侧有本次 CPU 事件，右侧画出静态读到的条件，不给尚未运行的设备标记耗时。](figures/cuda.svg)

于是去 NVIDIA 设备上补证时，可以先固定其他条件，将目的编号数量在 16 与 17 附近切换，再单独调整切片宽度、连续性与确定性选项。验证数值与重复地址上的误差后，才去看实际任务与完整等待。这个 16 只存在于所查提交的一条实现分支，不能带到别的库里当作通用的切换阈值。

到这里，立即执行的两条路线已经足够说明，表面上一个同名调用在不同后端会进入不同的程序。下一步连这个调用本身也可能消失，因为用户把它交给了图编译器。

<a id="s4-4"></a>

## 4.4　为什么编译器收到的工作会变样

<a id="s4-4-1"></a>

### 4.4.1　先拿到后端真正收到的程序

假设你在一款设备上接手 PyTorch 图模式适配。模型作者说他写的是 `index_add_`，同事却只在转换器目录找到 `index_add`。在判断是否确实少一个转换器以前，最便宜的动作是拿到**交接处实际出现的图**。

先在 CPU 上装一个极简后端。它接收捕获到的图模块和一份示例输入，打印其中的调用项，再把图模块已有的执行方法交回去。这个后端不生成新核，适合把“前端交来了什么”与“真正优化后怎样执行”拆成两个问题。

```python
def local(base, dst, src):
    t = base.clone()
    t.index_add_(0, dst, src)
    return t

def inspect_backend(gm, example_inputs):
    for node in gm.graph.nodes:
        if node.op.startswith("call_"):
            print(node.op, node.target)
    return gm.forward

f = torch.compile(local, backend=inspect_backend, fullgraph=True)
answer = f(base, dst, src)
```

保持上一节的三份输入。第一次调用输出两个方法名，`clone` 与 `index_add_`。再把接收编号从 `[2,0,2,2,0]` 改成 `[0,2,2,2,0]`。两条消息换了去处，结果中第 0 行从 $(17,22)$ 变为 $(16,17)$。第 2 行从 $(2,8)$ 变为 $(3,13)$。本次[原始记录](lab/README.md#data-graphs-json)中只记到一次后端回调，两次返回都与逐条参照相符。

这项结果很重要。第二次没有再交一张图给这个后端，并不意味着目的编号仍然和第一次相同。**可复用的计算程序与可复用的连接内容有不同的有效期。** 第二章曾从业务角度发现这个问题，现在我们在编译接口上看到了一个实例。

这里的 `fullgraph=True` 用来要求这份小程序完整捕获。它既没有要求后端将全部工作合成一个设备核，也没有保证换一个后端就不再发生分解。更复杂的模型还可能在进入这个函数以前就已经分成若干部分。

<a id="s4-4-2"></a>

### 4.4.2　改变一个持有者，图里就多了一次写回

刚才的 `local` 先复制原表，随后修改副本。若图中没有其他使用者需要看见这个临时变量被原地写入，可以把它改成“计算出新值，让以后的消费者都读新值”。PyTorch 把这类变换称为[函数化](https://docs.pytorch.org/docs/2.10/generated/torch.func.functionalize.html)。我们先独立调用这个变换，观察它如何处理两份很短的代码。

```python
from torch.fx.experimental.proxy_tensor import make_fx
from torch.func import functionalize

def external(base, dst, src):
    base.index_add_(0, dst, src)
    return base

for fn in (local, external):
    graph = make_fx(functionalize(fn))(base.clone(), dst, src)
    print([str(n.target) for n in graph.graph.nodes
           if n.op == "call_function"])
```

上面给每次跟踪都传入新副本。因为第二份程序的原始语义需要把调用者传入的那张表改掉，不能让前一次的改动污染下一次试验。

[随书程序](lab/graphs.py)同时保存了变换之前的操作序列，运行得到的图并检查交回的数值、原表是否变化及返回值是否仍与原表共享底层存储。

| 程序与观察点 | 本次可见的 ATen 操作，省略前缀 | 原表被改 | 结果与原表同一存储 |
|---|---|---|---|
| 局部副本，原图 | `clone → index_add_` | 否 | 否 |
| 局部副本，函数化 | `clone → index_add` | 否 | 否 |
| 修改外部输入，原图 | `index_add_` | 是 | 是 |
| 修改外部输入，函数化 | `index_add → copy_` | 是 | 否 |

![图 4-13　两份程序都要计算相同的新数组。外部仍有一位读者拿着原数组，最下面一条路径必须让他也看到变化。](figures/fixup.svg)

<details>
<summary>对照例题 · 让调用者持有一份输入视图</summary>

| 条件 | 结果与判断 |
|---|---|
| 要求修改外部输入 关，执行函数化 关 | aten.clone.default → aten.index\_add\_.default · 原表保持原值。返回值与原输入不共享存储。 |
| 要求修改外部输入 开，执行函数化 关 | aten.index\_add\_.default · 原表已被更新。返回值与原输入共享存储。 |
| 要求修改外部输入 关，执行函数化 开 | aten.clone.default → aten.index\_add.default · 原表保持原值。返回值与原输入不共享存储。 |
| 要求修改外部输入 开，执行函数化 开 | aten.index\_add.default → aten.copy\_.default · 原表已被更新。返回值与原输入不共享存储。 |

</details>

最后一行最值得拿笔圈起来。这里算出了新结果，再把内容写回原表，满足了调用后查看原输入的要求。但是在这份直接跟踪回放中，返回值与原表的存储基址已经不同。若外部代码还要通过返回值继续修改原输入，光测这一刻两边数值相同就可能遗漏契约。一个成熟的编译系统还可能在图外有处理输入修改与返回别名的包装，完整程序要另验。

这里我们在两个入口分别做实验。前一小节观察的是 Dynamo 交给自定义后端的图，本小节主动选取 `functionalize` 和 `make_fx` 查看一次 ATen 表达。不能把两份调查记录强行串成任何生产后端必经的连续步骤。

还有一份独立测试。将 `local` 的结果逐分量平方求和再除以二，让 `torch.compile` 使用 `aot_eager` 路线，并在 CPU 上实际计算对初值表与消息的梯度。得到损失 503。第 4.7 节将核对 503 是怎么来的。该试验能证明特定输入的这一种图捕获与求导组合可以运行，尚未触及设备编译器的调优效果。

<a id="s4-4-3"></a>

### 4.4.3　在 JAX 里从另一端读同一份合同

有些团队从 [JAX](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html) 和 [XLA](https://openxla.org/xla/architecture) 开始。若你习惯去 PyTorch 分派表里寻找 ATen 名字，第一次接触这条路线时，应该从哪里查？

先保持数学约定不变。将初值和消息设为 FP32，接收编号用 INT32，目标是交还一张新表。用 JAX 的数组更新和[分阶段编译接口](https://docs.jax.dev/en/latest/aot.html)，可以把函数、编译器表示和已执行结果分别拿到手。

```python
import jax
import jax.numpy as jnp

def reduce_rows(a, i, s):
    return a.at[i].add(s)

a = jnp.asarray(base.numpy())
i = jnp.asarray(dst.numpy(), dtype=jnp.int32)
s = jnp.asarray(src.numpy())
lowered = jax.jit(reduce_rows).lower(a, i, s)
ir = str(lowered.compiler_ir(dialect="stablehlo"))
run = lowered.compile()
out = run(a, i, s).block_until_ready()
```

这里 `.at[i].add` 表达的是将各份贡献加到对应行。调用者得到一个新的逻辑值。编译器可以依据生命周期安排物理缓冲区。源代码里没有下划线，不能据此推断硬件一定为它申请一次新存储。

打开[实测中间表示](lab/README.md#data-xla-json)中的 `ir`。当前版本为 JAX 与 jaxlib 0.5.3，后端为 CPU。只选三处对照本章的样本。

第一，输入有一张 $[4,2]$ 初始表、一列 $[5]$ 编号和一张 $[5,2]$ 更新表。编号被组织成 $[5,1]$，每条消息需要一个整数来定位接收行。

第二，`stablehlo.scatter` 的更新区域中可以看到 `stablehlo.add`。归并点到这里已经不再叫 `index_add`，加法的含义却仍然找得到。

第三，`unique_indices = false` 与 `indices_are_sorted = false`。这一份图没有向编译器承诺编号唯一或者已排序。我们的小例确实同时存在重复与乱序。看到标志为假，只能说没有作出这种保证，不能据此断言每次传入的数据都一定乱序。

![图 4-14　左侧从 PyTorch 函数追到 FX 与 ATen，右侧从 JAX 函数追到 StableHLO。用目的行、重复加法与返回值三项在两边对齐。](figures/lowering.svg)

[读者程序](lab/xla.py)真正编译并执行了这个小函数，核对全部输出，还对同一目标作了一阶和方向上的二阶检查。最有用的对照并非两边打印出的图有多少节点，而是两边是否愿意接收同样的输入。

<a id="s4-4-4"></a>

### 4.4.4　越过约定的一个下标

给长度为 4 的零向量两条消息，编号为 $-1$ 和 4，更新值为 7 和 9。按本章的跨框架约定，这份输入应该在入口被拒绝。若调用者没有检查，直接交给本次 JAX 的 `.at` 表达式，会得到什么？

我们的 CPU 试验得到 $(0,0,0,7)$。负下标按该接口的约定从尾部理解，另一份超出范围的更新在本次默认执行里没有出现在输出中。查看这份图，还可以在 scatter 之前找到比较负值、加上维长和选择结果的操作。越界更新的处理受到接口约定与模式影响，不应把这次观测改写成所有后端共有的异常处理标准。

![图 4-15　合法输入的结果可以逐项对齐，超出公共范围时却可能出现不同解释。先检查下标，再让不同后端处理同一份合法工作。](figures/bounds.svg)

为什么在工业适配中要刻意保留这样的输入？想象上游用 $-1$ 表示缺测。如果有人把缺测编码直接交给一个会解释负下标的后端，就可能把一份无效消息加到最后一行。程序仍然交出完整张量，甚至所有值都有限。单靠“没有异常”的验收，会把这份错误标成绿色。

到目前为止，我们已有两种框架表达、几种捕获位置和一份共同验收表。现在可以沿着昇腾的两条入口分别检查。

<a id="s4-5"></a>

## 4.5　在昇腾栈逐层核实同一条请求

<a id="s4-5-1"></a>

### 4.5.1　第一次检索从本地版本开始

现在接手一台环境已经装好的机器。用户说装的是“PyTorch 2.10”，搜索结果中排在最前面的却是仓库最新的主分支。两份代码里即使都能找到 `index_add`，你也还不知道自己正在读哪一版。

本次试验先在单独进程中关闭设备扩展的自动加载，然后导入 PyTorch，记录基础版本与后台登记。接下来显式导入 `torch_npu`，再读一次登记并保存构建修订。用同一个进程前后比较，可以分清扩展导入以前就存在的表项和导入之后才出现的表项。普通读者运行 CPU 实验不需要安装这套扩展。

| 这次锁定的对象 | 这份记录中怎样找它 |
|---|---|
| PyTorch 2.10.0+cpu | `torch.version.git_version`，提交 `449b1768…` |
| torch_npu 2.10.0.post7 | `torch_npu.version.git_version`，提交 `3363ea59…` |
| op-plugin | 上述主仓库的 `third_party/op-plugin`，提交 `79a42714…` |
| TorchAir | 同一主仓库的 `third_party/torchair/torchair`，提交 `05552ce1…` |
| 本地 CANN | 9.2.1 工具包中的 `include/aclnnop/aclnn_index_add.h` |

查[扩展仓库的子模块声明](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/.gitmodules#L1-L12)可以知道上游地址和路径。真正锁住子模块提交的是主仓库对应修订的 Git 树。树里一个模式为 `160000` 的条目指向另一个仓库中的提交。随书的[两条子模块记录](lab/README.md#data-links-json)保留了路径、完整修订号和原树入口。若已有对应的本地仓库，直接对那次修订执行 `git ls-tree` 也可以核对。只记配置中写的分支名，时间一久，同一名字可能已经挪到别处。

![图 4-16　从已安装扩展的修订出发，沿两条子模块记录取文件，再与安装目录中的同名文件核对摘要。](figures/version.svg)

这次核对还发生了一件真实的小事。按一个独立公开分支的提交，可以查到 [GitHub 上的转换文件](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L28-L61)。它的文件摘要与安装包不相同。按扩展自己的子模块地址回到 [GitCode 对应修订](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L1-L62)，`index_add.py` 的 SHA-256 与安装包逐字节核对一致。另一份 `npu_fx_compiler.py` 也一致。

摘要不同只能提示重新查验。两份文件即使只是换行与排版不同，也会得到不同的摘要。两边的函数式入口都能看到索引转换和先移动输入再调用原语的主要逻辑。真正要下结论时，把当前安装包的执行记录交给同一份源码来解释。

<a id="s4-5-2"></a>

### 4.5.2　没有直接注册时，再问一个问题

PyTorch 中，同一个操作名可以按输入设备与参与的功能层选择不同实现。可以先把**分派键**理解为选择路径时使用的一类标记。`PrivateUse1` 是 PyTorch 为外部设备后端保留的接入位置之一，本次安装的昇腾扩展使用了这个位置。有关注册和默认实现的原理，可对照 [PyTorch 的分派器说明](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/)与 [PrivateUse1 教程](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)。

先给[版本探针](lab/ascend.py)中的两个查询分工。它们以下划线开头，适合固定版本诊断，不建议让产品逻辑长期依赖。

```python
def lookup(name):
    direct = torch._C._dispatch_has_kernel_for_dispatch_key(
        name, "PrivateUse1")
    table = torch._C._dispatch_dump_table(name)
    entry = [line for line in table.splitlines()
             if line.startswith("PrivateUse1:")]
    return direct, entry
```

第一个问题是“在这个键上有没有单独登记的实现”。第二个问题是“展开默认项和回退等选择以后，这个键的位置上究竟能读到什么”。下面摘自[本机导入前后的登记](lab/README.md#data-ascend-json)，只取 `PrivateUse1` 这一个位置。实际入口还可能先经过求导、视图等其他分派层。

| 架构师希望了解的操作 | 导入前直接登记 | 导入后直接登记 | 导入后的有效表项 |
|---|---|---|---|
| `aten::index_add` | 否 | 是 | `RegisterNPU.cpp` 的专用条目 |
| `aten::index_add_` | 否 | 否 | `CompositeExplicitAutogradNonFunctional` 的默认条目 |
| `aten::index_add.out` | 否 | 是 | `RegisterNPU.cpp` 的专用条目 |
| `aten::segment_reduce` | 否 | 否 | 后端回退条目 |
| `aten::_segment_reduce_backward` | 否 | 否 | 后端回退条目 |

这五行里有两个最值得比较的“否”。一种没有直接登记，但有默认组合路径。另一种在所查位置只能找到后端回退。若只把第一份布尔结果写进电子表格，这两种后续工作会被误派到同一个人手里。

![图 4-17　三种表项来自同一份已加载的扩展。沿空心箭头继续查默认实现或回退入口，不能在这里宣称目标机已经执行。](figures/table.svg)

<details>
<summary>对照例题 · 在本章实际注册表里查询</summary>

**操作 aten::index\_add，回到显式导入扩展之前 关**

直接注册 true · aten::index\_add(Tensor self, int dim, Tensor index, Tensor source, \*, Scalar alpha=1) -&gt; Tensor · PrivateUse1: registered at ../torch\_npu/csrc/aten/RegisterNPU.cpp:34993 \[kernel\] · 表项本身没有设备时间。

**操作 aten::index\_add\_，回到显式导入扩展之前 关**

直接注册 false · aten::index\_add\_(Tensor(a!) self, int dim, Tensor index, Tensor source, \*, Scalar alpha=1) -&gt; Tensor(a!) · PrivateUse1: registered at /pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutogradNonFunctional\_0.cpp:11811 \[default backend kernel\] · 表项本身没有设备时间。

**操作 aten::index\_add，回到显式导入扩展之前 开**

直接注册 false · aten::index\_add(Tensor self, int dim, Tensor index, Tensor source, \*, Scalar alpha=1) -&gt; Tensor · PrivateUse1: registered at /pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutogradNonFunctional\_0.cpp:11811 \[default backend kernel\] · 表项本身没有设备时间。

</details>

先追第二行。前面读过 `structured_delegate: index_add.out`。这时打开 [torchgen 所查生成逻辑](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L763-L781)。在这一类结构化操作上，可以利用 out 入口为函数式和原地形式生成默认实现。继续看[默认实现怎样准备调用](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L926-L953)，它会取得对应的 out 签名，把已准备的参数交给该入口。再查第三行，out 恰好有直接登记。

于是已经有一条合理的追查路径。原地版虽然没有单独实现，也可能借助默认包装到达已有的指定输出实现。下一步应检查对应构建生成物和目标机调用，确认传入的输出缓冲区是否就是原表，有没有附加格式转换。直接申请重写一个原地设备核，证据还不够。

再看第四、五行。所查扩展在 [VariableFallbackKernel.cpp](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268)给 `PrivateUse1` 放置了通用回退。若请求实际到达这条路径，会先进行[是否允许 CPU 回退的检查](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35)。允许时可以继续进入 CPU 回退，禁止时会报错。另一种图模式也可能提前分解了它，根本不经过这个立即执行入口。

本机没有用 NPU 张量触发这条路径。给负责部署的同事留下的待验项应该是“保留真实输入与回退配置，检查首次告警、主机与设备传输和实际任务，分别验证前向与反向”。仅从这份表不能声称应用发生了几次回退。

<a id="s4-5-3"></a>

### 4.5.3　沿 op-plugin 读到 CANN 的两次调用

现在选一个确实有直接登记的入口，固定为函数式 `aten::index_add`。从 [op-plugin 的操作清单](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2706)可以找到函数式与指定输出的声明，以及 `acl_op` 和 `op_api` 两类配置。配置告诉我们哪些源文件值得打开。具体执行哪条仍受版本、构建、选项与运行环境影响。

沿 [OpAPI 路径](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L76)先看指定输出。程序有兼容性处理，检查除指定维之外的尺寸、输出张量等条件。在结果和原表不同的情形中，可见把旧值复制到结果张量的操作。再往下才出现 `aclnnIndexAdd`。函数式路径也会为返回值取得独立结果并准备初值。这里别忘了接收者 1 与 3。即使没有消息，它们也必须得到原先的值。看到一次复制就建议删掉，可能先把这两行弄丢了。

另一条 [acl_op 路径](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L24-L75)能看到准备 INT32 索引、广播形状、构造 `InplaceIndexAdd` 命令和处理某些格式的代码。这个文件不是前一个文件每次执行的下一站。它是另一种可以单独追查的实现。

![图 4-18　以指定输出重载为例。先检查原状态怎样进入结果表，再从构建与实际记录辨别 OpAPI 和兼容命令。两支不能按串行相加。](figures/plugin.svg)

最后把目光从 C++ 包装移动到设备库接口。当前 CANN 9.2.1 安装目录下的 `include/aclnnop/aclnn_index_add.h` 给了两份声明。其名称和文件摘要保存在[本地探针记录](lab/README.md#data-ascend-json)里。这里把参数按责任写出来，省略 C 类型细节。

```text
aclnnIndexAddGetWorkspaceSize
    读入  self, dim, index, source, alpha, out
    取得  workspaceSize, executor

aclnnIndexAdd
    提交  workspace, workspaceSize, executor, stream
```

第一段需要这份具体调用的描述，回答临时工作区需要多大，并准备执行器。第二段把可使用的临时空间、执行器与设备流交给实际执行入口。这种分工让框架有机会负责内存分配与流管理。只找到头文件时，还不知道该输入所需的工作区大小，甚至没有证明运行库能接受该组合。先用[设备库说明](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnIndexAdd.md)确认接口含义，产品中再以匹配的版本与设备实测为准。

还要问一个寿命问题。第二次调用返回，代表主机从接口返回。若提交的设备任务仍在执行，复用工作区必须满足相应的流和内存管理约定。第三章画过的最后一位读者，现在不仅可能读输入张量，还可能读这块库内部需要的临时空间。

<a id="s4-5-4"></a>

### 4.5.4　把同一份输入交给 TorchAir 的转换入口

回到 `torch.compile`。在[昇腾图模式](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/TorchAir/docs/en/overview.md)的一个入口上，TorchAir 提供可交给前端的后端函数。[对应提交的 get_npu_backend](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1070)准备配置和分解规则，返回绑定这些条件的后端。再看[编译阶段](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1118-L1146)，可以找到前向、反向与分解选项。不同配置并非只有一条固定路线。

本次先把问题缩窄到一个可独立验证的接口。假定图来到转换器时仍有 `aten.index_add.default`。给它三份元数据，分别为 $[4,2]$ 的 FP32 原表、长度 5 的 INT64 编号和 $[5,2]$ 的 FP32 消息，令 `dim=0`。我们用安装包随附的转换器构造 GE 图。这里的 GE 指 Graph Engine，这一步产生图的描述，没有为这些输入分配 NPU 数据。

[转换文件](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L4-L62)与[实跑的图记录](lab/README.md#data-ascend-json)可以逐项对照。请在记录中找到最后一个 `InplaceIndexAdd`，逆着它的四个输入读。

| 原语接到的输入 | 从哪里来 | 使用这一项时还应该检查什么 |
|---|---|---|
| `TensorMove:0` | 从原表准备的对象 | 用户要求保留旧值，最终编译有没有改变缓冲区安排 |
| `Cast:0` | 本次 INT64 目的编号 | 转成 INT32 后每个编号是否仍能表示 |
| `BroadcastTo:0` | 消息表配合构造出的目标尺寸 | 当前形状下能否折叠，是否真的展开 |
| `Const:0` | 经类型处理的缩放量 | 缩放与原表类型，非默认值是否正确 |

![图 4-19　从真实离线结果抽出的 GE 依赖。两处 Shape 与 Gather 形成尺寸支路。着色节点提醒我们继续检查所有权、编号范围与中间量。](figures/ge.svg)

为什么一个功能式操作最后落成了名字带 Inplace 的原语？看第一项输入。转换器专门先对原表构造 `TensorMove`。图的表达可以让后面的原地操作以另一个对象为起点。最终会不会在设备上真的复制一次，能否靠其他分析消除，还需要看优化后的图与设备活动。不能从这张小图直接统计搬运次数。

做三次单因素变化。第一次把索引类型换成 INT32，其他条件不动。初始子图从 15 个节点变成 14 个，消失的是那项 `Cast`。第二次给二维原表传 `dim=-2`，这次转换后的轴属性仍为 0。第三次让调用者指定输出缓冲区，直接调用[对应 out 转换入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L65-L77)，得到这条错误。

```text
torch.ops.aten.index_add.out ge_converter is not supported!
```

这个结果值得与第 4.5.2 节放在一起。指定输出的版本有直接设备注册，在这份单算子转换入口却明确被拒绝。没有矛盾。两项检查问的是不同的软件接口。若完整编译路径在这之前已经把指定输出改成函数式调用并处理写回，就不一定会真正访问这个报错入口。

![图 4-20　三次改单一条件的结果。最下面是一份直接调用转换器的失败，尚未定位到某个真实模型的失败点。](figures/gecheck.svg)

<details>
<summary>对照例题 · 追到最后一项 GE 节点</summary>

**输入条件 INT64，轴 0**

共 15 个节点。 0 Data ← 输入或常量 · 1 Data\_1 ← 输入或常量 · 2 Data\_2 ← 输入或常量 · 3 Const ← 输入或常量 · 4 Shape ← Data\_1:0 · 5 Shape\_1 ← Data:0 · 6 Cast ← Data\_1:0 · 7 Const\_1 ← 输入或常量 · 8 Gather ← Shape:0, Const\_1:0 · 9 Const\_2 ← 输入或常量 · 10 Gather\_1 ← Shape\_1:0, Const\_2:0 · 11 Pack ← Gather:0, Gather\_1:0 · 12 BroadcastTo ← Data\_2:0, Pack:0 · 13 TensorMove ← Data:0 · 14 InplaceIndexAdd ← TensorMove:0, Cast:0, BroadcastTo:0, Const:0 · 末节点轴属性 i: 0

**输入条件 INT32，轴 0**

共 14 个节点。 0 Data ← 输入或常量 · 1 Data\_1 ← 输入或常量 · 2 Data\_2 ← 输入或常量 · 3 Const ← 输入或常量 · 4 Shape ← Data\_1:0 · 5 Shape\_1 ← Data:0 · 6 Const\_1 ← 输入或常量 · 7 Gather ← Shape:0, Const\_1:0 · 8 Const\_2 ← 输入或常量 · 9 Gather\_1 ← Shape\_1:0, Const\_2:0 · 10 Pack ← Gather:0, Gather\_1:0 · 11 BroadcastTo ← Data\_2:0, Pack:0 · 12 TensorMove ← Data:0 · 13 InplaceIndexAdd ← TensorMove:0, Data\_1:0, BroadcastTo:0, Const:0 · 末节点轴属性 i: 0

</details>

<a id="s4-5-5"></a>

### 4.5.5　先做一份几乎不花设备时间的反例

看到 64 位到 32 位的转换，可以马上请求所有团队把编号提前改成 INT32 吗？先问“编号”到底是谁的编号。

我们的小例只有四个接收者。假如某个应用还保留全局编号，分区后一个节点的全局号可能是 $2^{32}+7$，另一个是 7。两者只看低 32 位时完全相同。即使每张卡只处理几千行，这张卡上流动的**全局身份**也未必能直接写入 32 位。反过来，若已经建立了经过证明的一一对应的局部编号，参与局部收集的下标可以单独检查范围，稳定的全局身份则另行保留。

这并不要求建立一张超过四十亿行的教学输入。先把两个全局号交给映射表，验证在转换前不存在不同身份落入同一局部位置。接着检查最终送入算子的非负下标是否小于目标的第 0 维，且能被该类型表达。若图分区或重编号改变，重新签发这份检查结果。转换器能构造出一个 Cast 节点，只说明图里表达了转换，不能担保未来任意业务输入都能无损通过。

这就是本章第一份有明确边界的投入建议。先让框架适配层保存具体重载、索引范围与图模式交接记录。如果真实模型进入了未支持的 out 路径，就在这条入口上做功能化、别名与输出写回的最小对照。若怀疑是额外复制，再请求优化后的图和目标机时间线。走到这里，仍没有充分依据为所有索引加重新造一套内核。

<a id="s4-6"></a>

## 4.6　现成库能替我们做多少工作

<a id="s4-6-1"></a>

### 4.6.1　两个形状相同的 FFT 输入

做完索引加的调查，先让我们暂停这份工单。有人希望把刚才的技术路线推广到所有 AI4S 工作。他提议平台提供一份“操作名称、类型、输入长度”三列清单，模型开跑以前统一找到相应的库，把准备工作一次做完。

换一个频域任务试试。第一章里，原版 FourCastNet 在空间变换之后混合频率上的通道。假设今天只研究一次实数快速傅里叶变换，简称 FFT。它要把一条信号换写成不同频率的系数。我们有两个批次，每批两条信号，每条 8 个 FP64 采样点。两批数值完全一致，第一条都是 0 到 7，第二条都是 8 到 15。

```python
x = torch.arange(16, dtype=torch.float64).view(2, 8)
storage = torch.full((2, 16), -17., dtype=x.dtype)
storage[:, ::2] = x
spaced = storage[:, ::2]
print(x.shape, x.stride())
print(spaced.shape, spaced.stride())
```

两个形状都是 `[2,8]`。第一份步幅为 $(8,1)$，第二份却为 $(16,2)$。第二张物理表在每两个有效值之间夹了一项 −17。这些填充值是特意挑来抓错误的。如果按照第一份布局去读第二张表，最早的八个位置会读成 $(0,-17,1,-17,2,-17,3,-17)$。

![图 4-21　同样的两个批次、同样的八项有效信号。按步幅 2 前进才能避开第二份输入里的橙色填充值。](figures/stride.svg)

<details>
<summary>对照例题 · 数据和步幅要一起交付</summary>

| 条件 | 结果与判断 |
|---|---|
| 忽略填充，强行按连续布局取数 关，另查逆变换原长 原长 8 | 第一条 8 点信号读成 \[0, 1, 2, 3, 4, 5, 6, 7\]，零频系数 28。 另一次原长为 8，半谱长 5，不指明原长时恢复出 8 个位置。 |
| 忽略填充，强行按连续布局取数 开，另查逆变换原长 原长 8 | 第一条 8 点信号读成 \[0, -17, 1, -17, 2, -17, 3, -17\]，零频系数 -62。 另一次原长为 8，半谱长 5，不指明原长时恢复出 8 个位置。 |
| 忽略填充，强行按连续布局取数 关，另查逆变换原长 原长 9 | 第一条 8 点信号读成 \[0, 1, 2, 3, 4, 5, 6, 7\]，零频系数 28。 另一次原长为 9，半谱长 5，不指明原长时恢复出 8 个位置。 |

</details>

这里不需要懂完整的傅里叶分析也能做一次检查。按缺省正向归一化，零频系数就是所有采样值的和。正确的第一条信号求和为 28。错误的那一条却为 $0+1+2+3-4\times17=-62$。只核对这个位置就能拒绝错误布局。真正给 PyTorch 传入带步幅的视图，它能知道怎样取数，不能将人为误读的结果说成库本身的行为。

[CPU 试验](lab/library.py)分别用两种布局计算实数 FFT，对照 NumPy 的结果，再显式传回原长做逆变换。两种 8 点输入的往返最大绝对差都约为 $2.22\times10^{-16}$。额外把第二张表故意解释成紧凑排列，全部频率和两条信号里的最大绝对差达到 138。第一条的零频差是 90，最大差发生在另一条上。只看输出的形状无法捕获这个问题。

还有一个更便宜的反例。对一条长度为 $n$ 的实数信号，常用的半谱存法只交出 $\lfloor n/2\rfloor+1$ 个复数。原长是 8，得到 5 个。原长是 9，仍然得到 5 个。看下面两行。

```python
odd = torch.arange(9, dtype=torch.float64)
spectrum = torch.fft.rfft(odd)
print(torch.fft.irfft(spectrum).numel())       # 8
print(torch.fft.irfft(spectrum, n=9).numel())  # 9
```

我们知道这份系数来自 9 个点，库却无法从 5 这个数字唯一推断原长。若上层运行时只留下了频谱张量，下一层可能还没开始算就已经失去了交付正确结果所需的信息。

<a id="s4-6-2"></a>

### 4.6.2　计划、工作区和可复用的范围

像 [NVIDIA cuFFT](https://docs.nvidia.com/cuda/cufft/index.html) 这样的库会让调用方为给定的变换准备一份**计划**。可以把它理解为针对一类问题准备好的执行安排。真正计算时再送入当前数据。频率值每天都在改变，并不要求每天重新设计这条变换。但输入如何排列、变换沿哪些轴做、一次有多少条、用什么精度，都可能改变原先准备的条件。

顺着 PyTorch 的 [CuFFTParams](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L29-L59)看，当前实现的计划键包含信号维数、带批量信息的尺寸、输入输出步幅、变换种类和数值类型。再看[布局准备](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L283-L297)，程序会检查步幅能否由目标布局表达，有的输入可能需要先复制。[计划构造与工作量查询处](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L324-L347)还会保存工作区大小。

工作区是实际执行中要用到的临时空间。计划可以跨很多次调用保留，工作区却要服从当前执行是否结束的限制。两个操作在同一流上顺序执行与在两条流上重叠时，能否安全使用同一地址，需要分别确认。还要查计划对象自身的并发使用条件。把“命中计划”直接等同于“不需要额外内存”，就把上一章最该检查的那一刀漏掉了。

![图 4-22　问题规格匹配一份已有计划，当前输入驱动这一次运行。两条并行任务不能仅凭“计划一样”判断能否覆盖对方的临时空间。](figures/plan.svg)

再查所取 op-plugin 提交里的 [FFTMixCache](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L24-L52)。这段代码根据键寻找缓存项，命中时更新位置，未命中时还有不同的构造分支。看[获取计划或句柄的位置](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L106-L120)，其中一条路线给计划填写问题规模、方向、模式和类型等参数。

这时常有一个很快的错误判断，“这一段没写步幅，移植时忘记处理了”。还需要先查调用者有没有提前转成某种固定布局、该分支实际能收到哪些输入、另一个分支怎样准备参数。两套库在不同边界上接手工作，缓存键不必长得一样。把问题还原成一次可验证的调用才有用。固定信号值，只改步幅，分别观察复制、计划命中、工作区、逆变换原长与往返误差。

<a id="s4-6-3"></a>

### 4.6.3　为什么有些模型要在矩阵上再加一份说明

现在切换到材料组。假设他们交来两张各有四列的特征表。第一列是一个旋转时不变的标量，后面三列是一支向量的三个分量。两张表各取一行，分别写成 $(s,\mathbf u)$ 和 $(t,\mathbf v)$。需要的输出也是一个标量，要求两支向量一起旋转时它保持不变。

可以先找两份满足要求的贡献。标量相乘的 $st$ 显然可以。两支向量的点积 $\mathbf u\cdot\mathbf v$ 也可以，因为同时旋转不会改变它们的长度和夹角。若不加处理就把第一张表的标量与第二张表向量的第一个分量相乘，整体转动以后这个值通常会改变。

这段分析在接口上留下了一件东西。原来总长度为 4 的一行，逻辑上有两个**表示段**，一段长度为 1，一段长度为 3。计算时只选某几组段参与指定输出，配合相应系数完成组合。每一组从输入段到输出段的组合就是这里要观察的一条耦合路径。

![图 4-23　两份四通道输入都拆成标量段和向量段。目标是旋转不变的标量。连接到结果的两条路分别来自标量乘积与向量点积。](figures/segments.svg)

用 [NVIDIA cuEquivariance 的分段张量积接口](https://docs.nvidia.com/cuda/cuequivariance/tutorials/stp.html)可以把段、路径和系数显式交给后端。我们实际调用本机 `cuequivariance 0.14.0` 包中的描述构造与 CPU 求值接口，输入取 `0e+1o`，输出取 `0e`。这里先把 `0e` 读成普通标量，`1o` 读成极向量。之后讨论几何模型时再分别核对镜像、基底和通道重复的排列。

```python
import cuequivariance as cue
import numpy as np

spec = [cue.Irreps("O3", text) for text in ("0e+1o", "0e+1o", "0e")]
desc = cue.descriptors.fully_connected_tensor_product(*spec)
feat_a = np.array([[2., 1., 2., 3.]])
feat_b = np.array([[5., 1., 2., 3.]])
weights = np.array([[1., 2.]])
print(desc(weights, feat_a, feat_b)[0])
```

请查[描述记录中的 paths](lab/README.md#data-library-json)。第一条路径只包含一个非零系数，约为 0.707107。第二条路径在两个三分量轴的对应位置有三个非零系数，约为 0.408248。它们分别对应本次构造约定下的 $1/\sqrt{2}$ 和 $1/\sqrt{6}$。把两份外部权重 1、2 代进去，就可以不用运行库，直接算出

$$
1\times\frac{2\times5}{\sqrt{2}}
+2\times\frac{1\times1+2\times2+3\times3}{\sqrt{6}}
\approx18.502020 .
$$

这两个系数属于给定描述与归一化约定，不能把它们当成任意标量、点积都该携带的常数。

先让两支向量都绕第三轴转 90 度，即把 $(1,2,3)$ 变成 $(-2,1,3)$，输出仍为 18.502020。接着故意在生产端把标量与向量的第一项换位，再把同样四个数交给原接口。转动前得到约 19.486528，转动后得到约 19.158359。输入宽度没有变，操作也没有报错，但是旋转规则已经被破坏。

![图 4-24　正确排列下，两次输出落在同一位置。跨段换位以后，单独测试一组输入可能仍觉得数值合理，同时旋转就暴露了问题。](figures/rotation.svg)

<details>
<summary>对照例题 · 第一次检查只看四个通道，第二次让它们一起转</summary>

| 条件 | 结果与判断 |
|---|---|
| 误把标量和向量第一项交换 关 | 输入长度仍为 4。 转动前 18.502020，转动后 18.502020。 符合不变性。 |
| 误把标量和向量第一项交换 开 | 输入长度仍为 4。 转动前 19.486528，转动后 19.158359。 不符合不变性。 |

</details>

通用矩阵运算当然可以实现这些计算。领域库额外保留了“哪些位置属于同一组”“哪些乘积可能有贡献”和“它们用什么系数组合”等信息。它因此有机会提供更贴近工作负载的实现与检查。若上游提前把所有贡献都展开成稠密中间表，算术内核可能仍然很好，部分可以避免的准备工作却已经付过了。是否值得为昇腾保留一份同样丰富的描述，要检查会用到它的模型、实际路径分布和收益空间。本章只验证描述与数值，没有运行 CUDA 加速实现。

<a id="s4-6-4"></a>

### 4.6.4　另一个经常被混用的“归约”

材料组说他们需要把一批贡献求和，分布式团队推荐了 AllReduce。只看“求和”两个字，很容易以为事情已经结束。

先假定两位进程都持有按全局行号对齐的两行局部贡献。第一位为 $(2,3)$，第二位为 $(5,7)$。对对应位置求和的 AllReduce 可以让两位都取得 $(7,10)$。再看我们的五份消息。若它们连“应该去第 0 行还是第 2 行”都还没决定，同一元素位置上放的未必是同一对象的贡献。这时要先建立目的端映射，再决定是不是应该让每一位都拿到完整结果。

![图 4-25　左边的索引加解决消息写到哪里。右边的全归约要求对应位置已经有一致的含义。若每个接收者另有唯一所有者，还要先查谁真正需要结果。](figures/collective.svg)

[NCCL 的集合操作说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2276/user-guide/docs/usage/collectives.html)和 [torch_npu 中 ProcessGroupHCCL 的对应入口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp#L5270-L5310)可以帮助核对参与进程、元素数、数据类型、归约方式、通信域与流。在第五篇，我们还会研究只有切口附近的少数对象需要交换时，怎样避免把整张全局表交给每个进程。

这三份调查已经给出三类不同的复用条件。数学库需要知道这次变换的规格，领域库需要知道通道背后的结构，通信库需要知道参与者如何共同解释位置。选库时先写下调用者能提供哪些条件。对方还没拿到的那一项，就是我们下一步该补的接口或验证。

<a id="s4-7"></a>

## 4.7　当用户把推理改成训练

<a id="s4-7-1"></a>

### 4.7.1　第二份实现，先按接收者排成段

回到本章的五条消息。第一份候选使用 PyTorch 的函数式 `index_add`。第二份候选来自一个很自然的观察。网格不变时，接收者经常重复。能否把发往同一目的行的消息排在一起，交给一个专门做连续分段归约的接口？

在第 4.3 节的例子里，原来的目的编号为 `[2,0,2,2,0]`。把它们按目的行稳定排序，先去取消息 1 和 4，它们发给 0。再取 0、2、3，它们发给 2。排序后的原始位置清单就是 `[1,4,0,2,3]`。然后为所有接收者各写一个段长，得到 `[2,0,3,0]`。这里两个零不能丢，输出中仍有两位没有收到消息的接收者。

![图 4-26　先把目的编号分组，再按同一份顺序取消息。两条空段仍然占据各自的输出行。](figures/packed.svg)

```python
order = dst.argsort(stable=True)
lengths = torch.bincount(dst, minlength=base.size(0))
packed = src.index_select(0, order)
sums = torch.segment_reduce(packed, "sum", lengths=lengths)
candidate = base + sums
torch.testing.assert_close(candidate, y)
```

这里的 `base,dst,src,y` 均使用第 4.3.1 节的原值。保持 `alpha=1` 才可以直接写成最后这行相加。对于一般的缩放，要把 `alpha` 乘在 `sums` 上，再同原表相加。

注意查[这份版本的分段入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L386-L410)。尽管函数声明中可以看到 `indices`，实现会检查它是否传入，并在当前路径拒绝按索引归约，要求使用 `lengths` 或 `offsets`。如果只读接口名字就计划让它直接吃原来的目的编号，第一步已经走错了。

[两份原型](lab/ops.py)均核对了普通输入、每隔一列取值的消息视图和发送端使用零步幅的展开视图。全部为空的消息也做了检查。分段候选在没有任何消息时单独返回原状态与零贡献的和，这里没有证明某个设备实现支持所有零长输入。核对一次模型路径时，连这种入口分支都要记录。

<a id="s4-7-2"></a>

### 4.7.2　把前两条消息换个目的地

有一项改善正在诱惑我们，只在第一次计算出 `order` 和 `lengths`，后续直接复用。天气组的网格可能长期不变。材料组也表示大多数时间边的总数没有变化。

还记得第 4.4 节换过一次目的地吗？新列表是 `[0,2,2,2,0]`。再取一次每行的消息数，仍为 `[2,0,3,0]`。这一次连每一行的长度都一模一样。照旧复用上次的位置清单，会将消息 1 和 4 加给 0。现在真正应该加给 0 的是消息 0 和 4。

| 结果行 | 沿用旧的位置清单 | 使用新清单 |
|---|---|---|
| 0 | 17，22 | 16，17 |
| 2 | 2，8 | 3，13 |

![图 4-27　两个接收清单共享完全相同的段长。只看段长，根本无法发现两条消息已经换组。](figures/stale.svg)

变化的甚至不一定是实际几何连接。上游只是换了枚举同一组边的次序，消息表也跟着重排，新的数组下标就已经需要配一份新的 `order`。若输入生产端能始终直接交出按目的行分组的消息，也许可以完全省去这次搬移。对应的验收条件是它每次都履行这项排列约定。

所以现在要拆成两个对象登记。段长描述每行应收几份，取数顺序描述这些贡献现在放在哪里。第一份可以命中时，第二份未必可以。已经编译好的计算图还可能完全不受这次变化影响。把三份对象装进同一个形状缓存里，会同时掩盖三种不同的有效期。

<a id="s4-7-3"></a>

### 4.7.3　给两份实现送回同一个梯度

假设两支团队都已经在 CPU 上用五条消息验过了前向。材料团队提出新要求，后面要把这个计算放进训练。我们先不进入完整的训练系统，用一个容易独立复核的标量目标就能把问题暴露出来。

把输出表的八个数各自平方，相加再除以 2。沿用未缩放时的输出，这个目标为

$$
L=\frac{17^2+22^2+4^2+8^2+2^2+8^2+7^2+6^2}{2}=503 .
$$

平方除以 2 的好处是，损失对每个输出的导数正好是这个输出本身。于是从损失送回的一张表就等于刚才那张 $Y$。原表里的每个分量原样加进了对应的结果，所以对原表的梯度也等于 $Y$。至于第 0 条消息，因为它投给了第 2 行，它接到的两个数就是 $(2,8)$。第 1 条投给了第 0 行，收到的就是 $(17,22)$。

五条消息最终分别拿到

$$
(2,8),\quad(17,22),\quad(2,8),\quad(2,8),\quad(17,22).
$$

![图 4-28　把前向箭头逆着走。发给同一行的每条消息都拿到那一行的梯度，重复地址上的前向求和变成反向按行读取。](figures/vjp.svg)

在 [PyTorch 的导数定义](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860)里能找到对原表直接使用 `grad`、对消息按编号 `index_select` 后处理缩放，以及把整数索引列为不可导的信息。对本章规则，若 `alpha=2`，消息梯度就要乘 2，而且前向值也因缩放改变。第 0 条消息对应的新结果行为 $(3,14)$，收到的梯度为 $(6,28)$。保留这项变化，可以防止一个把 1 写死的原型在单例中蒙混过关。

此时索引加与分段求和通过了全部一阶检查。第二份实现经排序先给连续段求和，梯度再沿取数操作回到消息原来的位置。无论排列多么不同，最后要交给同一位使用者的数都能对齐。

<a id="s4-7-4"></a>

### 4.7.4　再问一个会改变技术选型的问题

材料团队说，预测力本身可能已经来自一次求导，后面还要根据力的误差训练。于是要检查刚才那份导数能否继续成为新的求导对象。先做一次最小的方向测试。

假设给所有消息的所有分量同时加上一个很小的数 $h$。第 2 个接收者有三条入边，每个输出分量就增大 $3h$。当 `alpha=1` 时，每条发给它的消息所收到的梯度也增大 $3h$。第 0 个接收者只有两条入边，对应增加的是 $2h$。所以对刚才那五条梯度沿这个方向再问一次，期待得到的第一列为 $(3,2,3,3,2)$，另一列相同。

这一次程序用 `create_graph=True` 记录第一次求导。将消息梯度所有分量相加，再对消息求导，就能在这份二次目标中取到想检查的方向结果。对本例，还可以直接给每个消息元素加上和减去 $1/1024$，只用逐条参照算出两侧的一阶结果，做中心差分。

```python
m = src.double().clone().requires_grad_()
z = torch.index_add(base.double(), 0, dst, m)
loss = z.square().sum() / 2
g, = torch.autograd.grad(loss, m, create_graph=True)
direction, = torch.autograd.grad(g.sum(), m)
print(direction[:, 0].tolist())
```

把前向这句换成分段版本，仍然允许第一份梯度通过。然后在本机 PyTorch 2.10.0+cpu 构建里，第二次请求收到下面的错误。

```text
derivative for aten::_segment_reduce_backward is not implemented
```

[分段求导定义](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2998-L3001)给出了如何调用 `_segment_reduce_backward` 取得第一次梯度。现在需要的是继续对这个反向操作求导。能找到前者，不能保证后者也可用。实际触发失败的位置已经被缩小到一个用四个接收者就能复现的请求。

| 固定版本的 CPU 路径 | 前向 | 对原表与消息求导 | 指定方向再次求导 |
|---|---|---|---|
| PyTorch 函数式索引加 | 通过 | 通过 | 与独立扰动吻合 |
| 先排列再用 `segment_reduce` | 通过 | 通过 | 当前试验触发缺少导数规则 |
| JAX 更新表达 | 通过 | 通过 | 合法样本结果一致 |

![图 4-29　三份程序交付同一个 503。再沿导数路径走一层，第二份才显示出适用边界。图中所有数值均来自 CPU。](figures/higher.svg)

<details>
<summary>对照例题 · 只改求导要求，观察哪一份证据过期</summary>

| 条件 | 结果与判断 |
|---|---|
| 路线 PyTorch 索引加，需求 方向二阶，改为 α = 2 关 | 损失 503。 消息 0 的梯度为 \[2, 8\]。 方向导数第一列为 \[3, 2, 3, 3, 2\]。 |
| 路线 提前排列后分段，需求 方向二阶，改为 α = 2 关 | 损失 503。 消息 0 的梯度为 \[2, 8\]。 derivative for aten::\_segment\_reduce\_backward is not implemented |
| 路线 PyTorch 索引加，需求 前向，改为 α = 2 关 | 损失 503。 |
| 路线 PyTorch 索引加，需求 方向二阶，改为 α = 2 开 | 损失 761。 消息 0 的梯度为 \[6, 28\]。 方向导数第一列为 \[12, 8, 12, 12, 8\]。 |

</details>

这里的测试没有覆盖完整的力训练，也不能保证所有混合导数都通过。向某一类需求投入前，它先帮我们淘汰了一条未经补充就不能直接采用的路线。对完全不需要反向的静态预报推理，第二份候选仍有竞争资格。对需要这条高阶路径的请求，可以继续保留原生索引加，或者研究一种能被再次求导的分解，并让它重新参加相同的数值验收。

现在该问速度了。已经知道哪里可以算对、哪些连接可以复用、哪些用户不在适用范围内，计时表才有了明确的读者。

<a id="s4-8"></a>

## 4.8　怎样决定下一笔研发投入

<a id="s4-8-1"></a>

### 4.8.1　先把两个用户的付费范围写清楚

下面换一组更大、能做交错计时的人工消息。固定 512 个目的行、4,096 条有向消息和 24 个 FP32 通道。每行恰好接收 8 份贡献。一次请求包含八帧，每帧都用给定原表与本帧消息独立求和，要求保留全部八个输出。这项测试只改变归并工作，没有把每一帧算成下一帧的输入。

设计两份工作。静态组在八帧里共享完全相同的目的编号序列，但消息值不断变化。变化组每帧重新排列目的编号，接收者的数量和每个接收者收到的条数都没有改变。前者近似一类可复用关系，后者专门让按位置复用旧清单的办法失效。它们都不声称覆盖一套真实天气或材料模拟器。

先不测时间，在两组上都强行沿用第一帧的排序清单。静态组通过了八帧逐项对照。变化组只有第 0 帧通过，后面七帧都错了。至此没有理由再给变化组里的这种错误用法排一个速度名次。

![图 4-30　上行整份请求只准备一次排列，下行每一帧都得重新确认顺序。最下方复用旧清单的负例从第 1 帧开始出错，首帧编号为 0。](figures/sequence.svg)

[主试验](lab/compare.py)在同一个 CPU 进程中比较以下实现。

- 原生版直接按当前的目的编号调用索引加，不提前重排。
- 每帧整理版在每帧计算排序清单与段长，再将消息按该顺序排入，分段归约后加回原表。
- 静态复用版在这次请求的第一帧支付准备成本，余下七帧复用清单。每帧仍得按清单搬移新的消息。

三路都从主机已有原始表开始，直到生成并保留八份结果。版本身份由合成输入的生成者保证，没有计入识别任意未知数据能否共享的费用。单独做的 FP64 逐条参照也不在热路径。输入值用小的二进制分数，确保本例每项结果都可以直接核对。这里用单线程 PyTorch CPU，主要想观察什么时候值得给结构做准备。

<a id="s4-8-2"></a>

### 4.8.2　一次重新启动改变了结论

每条候选在正式交错前先记一笔调用，再核对结果并额外预热 5 次。先前为了核对错误清单已经执行过相关操作，所以这笔首次观察不代表冷进程的完整启动。随后做 21 轮，每轮随机排列候选，每个计时块连续运行 3 份完整请求。下表给出每份八帧请求的中位数，单位为微秒。两列来自[原始进程](lab/README.md#data-timing-json)和[重启后的进程](lab/README.md#data-timing-json)。

| 数据 | 候选 | 第一轮 | 第二轮 |
|---|---|---:|---:|
| 静态 | 原生索引加 | 1,648.95 | 1,667.80 |
| 静态 | 每帧整理后分段 | 2,366.96 | 2,301.44 |
| 静态 | 只准备一次后分段 | 1,043.69 | 1,032.47 |
| 变化 | 原生索引加 | 1,413.20 | 4,064.83 |
| 变化 | 每帧整理后分段 | 2,776.61 | 2,769.39 |

静态输入给出了一份相当清楚的线索。沿用同一清单时，分段候选在两轮里都更快。若每帧都重新整理，同一份静态数据上两次都更慢。两条路线中的分段操作相同，变化的是准备工作由谁支付、支付几次。

变化组的第二轮非常不寻常。若只看第一轮，应该保留原生接口。若只看第二轮，反过来应该改用每帧分段。先打开 `changing.raw_us.native`。在第二个进程里，开始两轮约为 1,630 和 1,666 微秒，随后进入三四千微秒的另一段范围，期间仍有波动。此时只说“测量有噪声”，就丢掉了一项重要线索，整组记录可能经历过执行条件的变化。

![图 4-31　按真实轮次画两次进程的变化组原始记录。第二轮原生路径中连续多笔偏离首轮，不能只删除最慢的一点就宣布已恢复。](figures/noise.svg)

我们没有同步采到这一段的操作系统调度、处理器频率和缓存活动。哪一项环境变化导致差异，仍然未知。把全部偏离点清掉再算一次，会得到一份缺少理由的好看报告。比较负责任的下一步，是保留这两组原始数据，增加独立进程，并在新试验中多放入一条能帮助归因的路线。

<a id="s4-8-3"></a>

### 4.8.3　把“排得好”与“归约得好”分开调查

假如提前排列这件事本身改善了访存，那么把消息排好以后继续调用原生索引加，也可能足够好。我们给[补充试验](lab/replicate.py)增加了这样一项候选。为免把两种取数方式混为一种，两条需要整理的路线统一用 `index_select` 读取消息。它们使用相同的清单构造函数。原生有序版另外需要得到排好序的目的编号，分段版要消费段长。

前一版探索代码曾在一条路上使用高级索引，另一条使用 `index_select`。这会把两个因素同时改变。下面只统计统一了消息取数方式以后新开的五个独立进程。三种候选在每个进程中交错运行 15 轮，每个计时块重复 3 次，保留相同的输出与预热要求。静态组每份请求准备一次，变化组每帧都准备。

| 独立进程 | 静态组，原生减分段 | 变化组，原生减分段 |
|---|---:|---:|
| 1 | +272.45 µs | −1,148.87 µs |
| 2 | +610.98 µs | −1,159.35 µs |
| 3 | +345.94 µs | +3.56 µs |
| 4 | +604.89 µs | −1,186.19 µs |
| 5 | +597.54 µs | −1,127.79 µs |

每一行先按同轮相减，再取中位数。正值表示按当前条件分段更快。[完整补测记录](lab/README.md#data-repeats-json)还可以查出，静态组里“整理以后再做原生索引加”的单组中位数介于约 1,817 到 2,142 微秒，五次都比对应的直接原生路径慢。这条具体写法没有拿到同样的收益。

![图 4-32　五个进程的同轮配对差中位数。方向稳定的是静态复用组。变化组还有一笔十分接近零，未形成全局优势。](figures/repeats.svg)

<details>
<summary>对照例题 · 按进程复查原始中位数</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 1，每帧改变目的序列 关 | 第 1 个进程，每次 8 帧，单位 µs。原生 1343.83 · 先整理再索引 1816.97 · 分段 1070.59 · 原生减分段的同轮配对差中位数为 272.45 µs。 |
| 进程 5，每帧改变目的序列 关 | 第 5 个进程，每次 8 帧，单位 µs。原生 1664.22 · 先整理再索引 2120.24 · 分段 1067.07 · 原生减分段的同轮配对差中位数为 597.54 µs。 |
| 进程 1，每帧改变目的序列 开 | 第 1 个进程，每次 8 帧，单位 µs。原生 1664.37 · 先整理再索引 3899.13 · 分段 2811.53 · 原生减分段的同轮配对差中位数为 -1148.87 µs。 |

</details>

这里还不能把两条整理路线的全部时间差归到两个末尾算子上。一条要同时整理编号和消息，另一条要使用段长。主机准备、调用边界和实际计算都记录在总时间里。补测排除了“只要在当前写法中加个排序就足够”的简单解释，仍需另采阶段记录才能决定后端团队应该改哪一份工作。

这也是一次需要克制的项目判断。静态组值得保留一个按条件进入的候选。对经常变化的输入，现有证据不足以让所有请求承担分段准备成本。原生版在独立进程间的变化仍值得查。即使两份 CPU 结果从此完全稳定，尚未确认的昇腾回退与实际归约效率依然足以改变部署选择。

<a id="s4-8-4"></a>

### 4.8.4　把支持表改写成可追溯的能力表

现在可以给立项申请补上两行。开篇说的“先补齐图归约”，至少应拆成下面两种具体选择。

| 问题 | 甲，原生索引加 | 乙，提前排列后分段 |
|---|---|---|
| 已实测可做 | CPU 前向、原表和消息一阶、指定二阶方向。合法样本与 JAX 结果相符 | CPU 前向与一阶通过，静态排列可在八帧内复用 |
| 已发现条件不符 | 所试 `out=` 无法直接用于需要梯度的请求。当前的直接 out 转换器报错 | 当前 CPU 路径继续求导失败。换序后沿用原清单会错七帧 |
| 昇腾已查到的入口 | 函数式与指定输出有直接登记。所试函数式转换生成 GE 子图 | 所查后端表中，前向和一次反向原语都指向通用回退项 |
| 尚未验证 | 目标机的实际分派与任务、复制能否消除、同业务精度与时间 | 实际能否进入合法目标路径、是否回退、含准备和交付后的收益 |
| 最便宜的下一项证伪 | 保存实际转换入口的重载和别名要求，先过五消息对照 | 先换一帧目的编号，再尝试用户所需的最高求导层次。失败就缩小范围 |

把这张表送到评审会上，算法、编译和设备库团队可以分别接手其中的一格。若同事只问“什么时候支持 segment_reduce”，先请他选定是要固定图纯推理、普通一阶训练，还是涉及力误差的高阶路径。三笔工作能共享很多材料，却不能共用一个完成日期。

<a id="s4-8-5"></a>

### 4.8.5　如果第一笔预算只有一个去处

我会先把这笔预算交给**框架接入与验证**。目标是让当前用户的具体重载、输入布局、索引范围、前向与梯度请求、图边界以及设备上的真实去处能对起来。已有的原生入口先作为基线。对某个模式切换后无法运行的请求，要保留能在几十行里复现的最小输入和失败位置。这样无论最后要修的是模型、图转换、已有算子还是新核，下一组都不会从模型名重新猜一次。

在这项工作里可以分出三个不同的交付。

**第一，直接复用。** 保留现有输入与调度模块能提供的成员身份、工作项和完成记录。用现成索引加、现有框架选择开关以及匹配的数学库作为对照。这里的“复用”是指已有实现与接口进入验证基线，尚未拿到的目标机结论保持空白。

**第二，有条件地适配。** 如果目标模型在评审时确实保留指定输出形式，能够证明外部所有者与写回条件，便可在图层试一份合法改写。若用户输入本来有稳定的分组顺序，且仅需这版能支持的求值路径，就将生产端的段信息送到候选入口。任何失效条件触发时回到可验证的通用路线。若原生路径在指定设备上也未验收，就要拒绝发布，不能把未经测试的实现叫作安全回退。

**第三，保留研究方向。** 若多份网格和几何模型都在真实交付的关键段反复做相同归并，已有组合、库和编译路径都跑过，主要成本仍集中在共同的读写模式上，才有理由投入跨模型的归约原语。它还要说明能否承接长行、空行、不同编号宽度、反向和工作区寿命。第 20 到 26 章会把这份候选送到更具体的实现评审。

![图 4-33　从第一项失败开始分配下一份开发任务。模型改写、转换、现有设备调用与新增原语各有不同的进入条件。](figures/invest.svg)

什么会让我改变第一笔预算的去处？如果目标机记录已经证明调用路径完整且满足质量要求，复制和等待都不足以解释延迟，接收端的少数长行却连续出现在关键路径上，而且多个用户共享这份困难，那么原先排在后面的库或算子研究就应提前。反过来，如果主要时间还在输入准备与成员分配，优先让运行时团队处理，会更接近用户的等待。

从一张写着“为科学计算增加一套后端”的申请，到一份能被证据改变的顺序表，这才是这张产业地图给工程师带来的价值。

<a id="s4-9"></a>

## 4.9　实验课　评审一项声称已经覆盖的能力

<a id="s4-9-1"></a>

### 4.9.1　从最少的程序开始

随书程序分成三组。常规 CPU 复现不需要下载气象模型或申请加速卡。下面的命令从仓库中的 `ch04` 目录执行，依赖和可选步骤见[实验手册](lab/README.md)。应当选一个新目录放结果，保留出版记录供复查。

```bash
python lab/run.py lab/quick --quick
python lab/run.py lab/run01
python lab/run.py lab/run02 --repeat
```

第一组是快速检查，执行 PyTorch 的两种归约、图捕获、求导与 CPU 设备入口。第二组增加 JAX、FFT、几何描述和八帧计时。第三条命令额外启动五个独立子进程，复查上节的顺序和归约。为了避免扩展导入改变注册状态，昇腾注册及离线 GE 探针在另一个匹配的环境单独运行。上游 Earth2Studio 工作项试验还需要指定固定版本的 `work.py`，程序会先核对摘要。

第一次复查可以从下表选一行，不必一次把所有试验都跑完。

| 待核主张 | 最少的材料 | 第一项检查 |
|---|---|---|
| 原地索引加缺失 | [登记记录](lab/README.md#data-ascend-json)与[版本关系](lab/README.md#data-links-json) | `post` 中直接登记布尔值与实际条目是否给了同一种解释 |
| 函数式版本没有写入 | [图捕获](lab/README.md#data-graphs-json) | `external_functional` 有没有写回，返回对象是否与原输入同存储 |
| 两套框架输出一致就够了 | [JAX 文件](lab/README.md#data-xla-json)与[PyTorch 文件](lab/README.md#data-ops-json) | 先对齐合法输入，再确认越界、空行和继续求导的约定 |
| 排好序以后就能一直复用 | [主程序](lab/compare.py)与[复测](lab/README.md#data-repeats-json) | 持有的到底是段长、具体取数顺序，还是排序后的消息值 |

[设备最小检查](lab/device.py)还会在每次调用之前写一行标记。它分别检查函数式和修改局部副本的写法，分别使用 INT64、INT32，按前向、第一次回传与指定方向的第二次回传报告进度。本章的 [CPU 试跑记录](lab/README.md#data-device-jsonl)可以作为接口范例。设备报告需要连同版本、目标机任务与回退记录一起解释。只在日志里看见四份数值通过，还不能确认它们都在期望的设备上完成。

<a id="s4-9-2"></a>

### 4.9.2　练习

**1　同名操作。** 一位同事拿到 CPU 的 `index_add_ → scatter_add_` 事件，建议在 CUDA 和昇腾上各找一个同名的 scatter 核作为唯一排查入口。给出一个不换设备也能推翻他推理的试验，再指出两个设备团队分别应该查看哪一份材料。

**2　三种绿色对勾。** 某操作在 `PrivateUse1` 上没有直接登记。甲看到了默认组合条目，乙看到后端回退，丙直接调用某个转换器成功生成一张图。三人分别能证明什么？若任务要求禁止主机回退，怎样设计目标机上的最小补证？

**3　谁看到了旧值。** 上层程序把传入的状态表既交给归并函数，又在函数返回后通过另一份视图读取它。若合同要求更新原表，把原地版本改成返回新结果但不写回会怎样？若合同恰好要求保留原状态，能否把原表直接送到原地设备原语？

**4　从部署转向训练。** 让五条消息的缩放变成 2。只看原目的序列。求结果的第 2 行、损失、消息 0 的一阶梯度，再求所有消息一起沿全一方向变化时，消息 0 的梯度变化率。若实现能过前三项、最后一项报错，怎样写适用条件？

**5　原长度丢了。** 一个接口只交回每行六个复数的实数 FFT 半谱。输入最后一轴可能是哪两种长度？若计划缓存只用这个六作键，还可能漏掉哪些条件？写一个用单个非零值检查步幅和变换方向的办法。

**6　单项工作不再独立。** 应用把成员 7 从单独执行改为和成员 3 同组，仍使用同一个基础种子。要求重启后保留原轨迹。仅看工作清单与成员编号能否签字？若产品只要求统计分布，该怎样调整对照？

**7　把分段计划装进缓存。** 对一份固定输入，原生归并每帧 180 微秒，计划构造一次 240 微秒，准备好以后每帧还要 110 微秒完成取消息和分段。单份计划每帧校验版本需要 10 微秒。忽略重叠，多少帧以后有严格正收益？若每四帧就可能换序，应该先查什么？

**8　提出一个可以撤回的项目。** 一位用户的预报图编译后速度变慢。另一位用户在训练中报缺少反向规则。两边都用了按目的行累加。写出可以共享的最小输入、必须分开的两条验收路径，以及一项能让你打消“先开发公共设备核”念头的新证据。

<a id="s4-9-3"></a>

### 4.9.3　解答与评分依据

**1**　保持输入值不动，把索引改成 INT32，或把 `alpha` 换成 2，观察所查 CPU 子事件是否仍出现。在本次版本中，两项改动各自都能让 `scatter_add_` 离开这条路径。CUDA 团队可从 `index_add_cuda_impl` 的确定性、切片和长度选择入手。昇腾团队先查具体重载和生成实现，再对齐 op-plugin、实际分派与设备任务。不能把另一个设备的内部函数名当成共同接口。

**2**　默认组合条目说明存在一条可继续查的包装路径，接下来要检查它调用的下层操作。后端回退说明在所查位置还有通用处理逻辑，能否使用及实际是否进入要另证。转换器成功只证明给定元数据能在该入口获得图。选择一份合法且可独立复核的小输入，在目标版本禁止非预期回退的条件下，分开跑立即执行与实际编译路径。先查输出和错误，再看主机、传输与设备轨道，标明哪些必要操作完成在目标设备上。禁用一类回退并不自动排除程序主动调用的主机逻辑。

**3**　若合同要求更新原表，旧视图仍会读到更新前的值。把返回值另存并不能替代写回。若合同要求保留旧值，直接在原表上归并同样不合格。可以给原语准备一份独立副本，或在完整图中证明没有任何旧值使用者且接口允许放弃输入。返回对象本身的别名要求也要单独检查。

**4**　第 2 行的新值为 $(1,2)+2(1,6)=(3,14)$，第 0 行为 $(24,24)$，其余两行不变。损失是 $(24^2+24^2+4^2+8^2+3^2+14^2+7^2+6^2)/2=761$。消息 0 收到 $2(3,14)=(6,28)$。所有消息都变动 $h$ 时，这一行的每一分量先因三份消息与缩放改变 $6h$，回到每条消息再乘 2，梯度变化率为 $(12,12)$。若最后一项失败，目前只应放行已核过的推理与对应一阶请求，给需要继续求导的程序保留其他实现。不能扩大成“一切训练都失败”。

**5**　$\lfloor n/2\rfloor+1=6$ 给出 $n=10$ 或 11。还须保留方向、精度、输入与输出布局、批间距以及目标库约定的其他参数。给其中一行的位置 1 放一个单位脉冲，其余有效位置清零，填充位置放另一明显不同的数。先查零频系数是否为 1，再与带正确变换符号和归一化的直接求和或可信参照比较非零频点的复数值。只查幅值不够，改变相位方向时幅值可能没有变化。

**6**　要先确认运行器实际用来设置随机流的输入，以及模型是否按成员单独取随机数。若以首员设定整组初始流，组宽与排序就可能进入恢复条件。逐轨迹复现应按同一时刻、成员和步号比较必要状态，再做打断恢复。若只要求统计分布，需在足够的独立样本和一致的时效下比较约定的分布指标，保留样本数和波动，仍要防止漏成员和重复成员。

**7**　原生费用为 $180R$，候选为 $240+(110+10)R$。令前者严格较大，得 $R>4$，最少五帧。若每四帧重建一次，按本题费用只能持平。先检查实际失效频率、是否已有稳定顺序的生产接口，再查版本证明与首次构造是否进入用户的等待。不能为了跨过五帧门槛继续使用已经过期的计划。

**8**　共用四个目的行、五条消息、两个通道，保留非零初值、两条空行和重复编号。第一路保留优化前后图、每个重载、索引类型、复制与执行时间线，按完整预报验收。第二路对齐消息梯度和用户还需要的高阶导数，找到第一项失败。如果第一路主要成本来自写回一份本可在图层消除的中间值，第二路又在求导规则处就已中断，就没有证据表明一个新设备核能一起解决两份工单。

本题最重要的一分留给“出现什么结果会放弃自己的提议”。一个无法说明自己在哪些输入上不该启用的实现，很难成为别人敢放心调用的公共接口。

<a id="s4-10"></a>

## 4.10　本章总括　给每一条箭头写上责任

<a id="s4-10-1"></a>

### 4.10.1　回到那份立项申请

我们从“为科学计算增加一套后端”出发，查了相同的五条消息。它们在不同的地方有不同的名字。在一份模型里，叫作发往接收者的消息。在 PyTorch 的一次 CPU 运行中，可以看见里面的 `scatter_add_`。在一份 JAX 降低结果中，能读到带加法更新的 `scatter`。在 TorchAir 的一次转换里，函数式的外表下面甚至出现了带 Inplace 名字的原语。

仅把这些名字贴到白板上，仍然回答不了要不要开发新核。现在再把以下三项写上去，判断才开始变得具体。

第一，**谁交给谁**。哪一段知道真实的连接，哪一段决定批次，哪一段只拿到平铺的两个张量，哪一段还必须把结果写回原有的地址？

第二，**交接时许下了什么承诺**。空行要不要保留旧值？编号是否真的能缩窄？排列在下一帧是否有效？今天的输出会不会在明天的训练中再被求一次导？

第三，**哪份证据能证明这次履约**。一条注册、一份中间图、一项设备活动和用户收到的结果分别承担哪些证明？若其中一格未知，下一项试验能否把它变成明确的通过或拒绝？

![图 4-34　把两支团队的请求交到同一个归并接口，再分别沿自己的验收路径走出去。入口可以共用，验收不会因为入口同名就自动合并。](figures/recall.svg)

第一笔投入因此有了着落。先把缺少的那份交接与对照做出来，保留能复用的实现，给有条件的适配写下适用范围。若共同的性能困难在目标机上仍然成立，再把它提炼成一项库或硬件问题。

<a id="s4-10-2"></a>

### 4.10.2　下一次，假设收到一张新的库清单

一家新供应商交来一张表，写着已经支持某种变换，给出了很高的峰值速度。把它想成我们从未读过的另一套生态。你不必先在脑海里为它配上一个熟悉的厂商名称。

先取自己最关心的一份输入，保留原长度、步幅和精度。让它经过实际承诺的调用入口，再换一次布局。若用户还要训练，送回一份能手算的梯度。若它要跨多个成员复用，改变一次身份和生存期。最后再把这些工作放回上一章那张有明确终点的时间线。

这张调查路线现在可以随着读者进入第二篇。接下来我们会在 PyTorch 里面待得更久，看看一次科学请求从 Python 对象进入框架以后，哪些信息仍然在，哪些已经被转换成另一些约定。以后需要补充任何接口时，你都可以先问下一位接手者还缺什么。

**能沿一条真实请求，指出谁保留了必要的信息、谁必须兑现结果、哪一次试验能改变投入方向，你就已经读懂了这张软件栈地图。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [全景与工作负载](../README.md) · [上一章](../ch03/README.md) · [篇末综合课](../capstone/README.md)
