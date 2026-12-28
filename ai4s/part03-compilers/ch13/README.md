# 第 13 章　TorchDynamo、FX 与动态图捕获

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch12/README.md) · [下一章](../ch14/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [13.1 谁有权决定输出有几行](#s13-1)
- [13.2 同一个最大编号，四种程序](#s13-2)
- [13.3 后半张图一字不差，为什么还要再编](#s13-3)
- [13.4 一个还不知道值的整数，能走多远](#s13-4)
- [13.5 第一种修法　让检查结果和网格一起换版](#s13-5)
- [13.6 第二种修法　把决定留在图里](#s13-6)
- [13.7 第三种修法　把已经实现的工作交给一次外部调用](#s13-7)
- [13.8 把校验放在哪一层，值得花多少钱](#s13-8)
- [13.9 带着故障单去看另一个系统](#s13-9)
- [13.10 实验课　把三份申请改成一份可复查的决定](#s13-10)
- [13.11 本章总括　把手指停在第一个等答案的人那里](#s13-11)

</details>

一个网格模拟小组把更新节点状态的代码交给你。开着整图编译，第一步就停在检查边界的那一行。同事去掉检查，又把输出长度改成按最大编号推断，拿到了一张完整的图。可他把输出交给求解器时，四个节点只剩三个。另一位同事保留了检查，允许分段，结果正确，却在同样大小的输入上反复看见编译日志。

你负责昇腾上的框架适配。三个人希望你分别补一个算子、打开一个编译开关、把检查放进一个快速的自定义核。**假如你只能先拿到一台 CPU 机器和十行模型代码，你能退回其中哪些需求？又需要留住哪些证据，才有资格把剩下的问题转给后端？**

本章要一起交一份可以在别人的机器上复查的故障单。我们从调用它的模型反推正确答案，用字节码和日志确认追踪停在哪里，再分别动输入接口、图中的控制流和算子边界。最后改变一次网格更新的频率，看你愿不愿意收回刚提出的优化。读完应当能在一段陌生程序里圈出**第一次非得知道那个数才走得下去的地方**。

<a id="s13-1"></a>

## 13.1　谁有权决定输出有几行

![图 13-1　三份报告来自同一处取值。沿着数值的去向，先写下三种不同的验收办法](figures/report.svg)

<a id="s13-1-1"></a>

### 13.1.1　从下一位消费者倒着读两行代码

先别读报错。假设你拿到一个新写的消息汇聚函数，返回一个二维张量。怎样确定第一维多长？最可靠的线索在它的调用者手里。

在 [MeshGraphNets](https://arxiv.org/abs/2010.03409) 一类模拟器中，网格节点保存状态，一条有向边给终点送来一份消息。把到达同一节点的消息相加，得到该点这一步收到的增量。节点即使这次没有收到消息，也可能有旧状态、边界条件或下一步的任务。这里有两张编号表。一张给消息编号，另一张给节点编号。我们要从前者回到后者。

顺着 NVIDIA PhysicsNeMo 的一条具体路径读。[节点块](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/mesh_node_block.py#L84-L91)先调用 `aggregate_and_concat`，再用节点网络的结果加上原节点特征。[分派处](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L337-L346)在分布式对象上先取本地图，接着进 PyG 分支。[真正做汇聚的三行](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L296-L304)取目的编号 `dst`，调用 `torch_scatter.scatter`，把 `dim_size` 明写成 `nfeat.shape[0]`，随后沿特征维拼接结果与 `nfeat`。

把光标停在拼接处。两张表可以各有不同的列数，每一行却必须指向同一个节点。即便全球网格有一千万个点，当前路径要对齐的也是传进来的这张目标表。**下一个按行对齐的操作，给上一个归约规定了行的身份和数量。** 这就是我们从真实实现拿走的约束。下面的微型程序另用原生 `index_add` 表达求和，方便拆开前端行为。开头的故障是我们构造的对照。

![图 13-2　从右往左看拼接的两路输入。挖去最后一个接收者会让哪两行无法对齐](figures/consumer.svg)

<a id="s13-1-2"></a>

### 13.1.2　用三条消息算出三个都说得通的整数

接收者编号是 0、1、2、3。消息 `x` 有三行，每行两个 FP32 数。向量 `i` 的第 $e$ 个整数写着第 $e$ 条消息送往谁。为便于稍后独立验证，我们规定消息已按目的行排序，还拿到一张起点表 `p`。从 `p[r]` 起，读到 `p[r+1]` 之前，就是第 $r$ 行的消息。末尾多放一个终点，恰好等于消息数。普通无序归约无需这项排序约定。

|消息编号|消息的两个分量|目的行|
|---|---|---|
|0|$(2,-1)$|0|
|1|$(3,4)$|2|
|2|$(-1,2)$|2|

现在 `p = [0,1,1,3,3]`。拿手指遮住消息内容，从相邻起点相减就能读出各行分别收到 1、0、2、0 条。行 2 需要两次加法累积，得到 $(2,6)$。空行从零开始，也停在零。先预测如下三道提问。

- 有几个接收者这一步收到了消息？数正的差，得到 2。若只交这两行，必须同时交回编号 $[0,2]$。
- 从第 0 行开始，要容得下出现过的最大编号，至少开几行？最大是 2，所以至少开 3 行。内部的空行 1 还在。
- 旧状态有几行等着更新？起点表长 5，约定每行占一个区间，所以有 4 行。即使最后两项相等，最后一个区间仍然存在。

![图 13-3　把两条重合的终点线分开读。结果 2、3、4 各回答一个问题](figures/interval.svg)

<details>
<summary>对照例题 · 先猜结果，再换编号</summary>

| 条件 | 结果与判断 |
|---|---|
| 消息样本 tail | 编号 \[0, 2, 2\]，边界 \[0, 1, 1, 3, 3\]。 活跃 2 行，最小 3 行，完整 4 行。 按原编号交付 \[2, -1\] \[0, 0\] \[2, 6\] \[0, 0\] |
| 消息样本 last | 编号 \[0, 2, 3\]，边界 \[0, 1, 1, 2, 3\]。 活跃 3 行，最小 4 行，完整 4 行。 按原编号交付 \[2, -1\] \[0, 0\] \[3, 4\] \[-1, 2\] |

</details>

`x.shape[0]` 也碰巧等于 3。把三条消息全送到 0 号，它仍是 3，刚才三个答案却成了 1、1、4。把消息全部撤掉，三个答案又变成 0、0、4。最后这种输入需要单独约定最小长度为 0，直接对空整数向量取最大值会失败。

<a id="s13-1-3"></a>

### 13.1.3　把社区接口当成一组对照

试一下 PyTorch Geometric 2.7.0 自带的工具。它和上文 PhysicsNeMo 调用的扩展包入口不同。这里明确对第 0 维求和。代码中的 `batch` 来自[输入夹具](lab/sample.py)，每个小程序均可在把 `lab` 加入模块搜索路径后单独运行。

```python
from sample import batch
from torch_geometric.utils import scatter

for key in ("tail", "last", "one", "empty"):
    x, i, p = batch(key)
    a = scatter(x, i, dim=0, reduce="sum")
    b = scatter(x, i, dim=0, dim_size=p.size(0)-1, reduce="sum")
    print(key, len(a), len(b))
    assert a.equal(b[:len(a)])
```

[实跑记录](lab/README.md#data-context-json)给出的两列依次为 $(3,4)$、$(4,4)$、$(1,4)$、$(0,4)$。第一列的前缀全对，最后一行收到消息的 `last` 甚至全表都对。只在这份样本上验收，接口歧义就消失在测试里了。

读[尺寸推断和求和实现](https://github.com/pyg-team/pytorch_geometric/blob/76ff9c2ce18c8cebf52122b57e2aeadce9793d10/torch_geometric/utils/_scatter.py#L47-L70)。省略 `dim_size` 时它对非空编号取最大值加一，对空输入单列零长分支。随后按选定大小分配零表，广播编号，调用 `scatter_add_`。第一次选择已经决定了尾行是否存在。后面即使能把每一次加法都做得更快、更准，也找不回那一行。[PyG 对节点总数的提醒](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.data.Data.html)还有一层细微区别。用整张边表数节点会漏掉孤立节点。只用目的端，连有出边却没有入边的节点也可能漏掉。

<a id="s13-1-4"></a>

### 13.1.4　把失踪的零行放回时间里

我们把网络读出简化成一次状态更新 $Q_{t+1}=0.5Q_t+Y_t$。初始第 3 行是 $(8,-4)$，三步都没有消息，末态仍是 $(1,-0.5)$。若先把状态和消息表一起截到三行，代码甚至不会报拼接错误，却失去了这个可验证的预报。请保留最后一个节点的第一分量作日志，并对照整张表。

```python
from sample import Q, batch, oracle
import torch
q = torch.tensor(Q)
y = torch.tensor(oracle(*batch("tail")))
end = q/8 + y*(1+.5+.25)
assert end.tolist() == [[3.75,-1.75], [0.,.5], [3.25,10.75], [1.,-.5]]
```

打开[作业原型](lab/workload.py)的 `record` 与 `rollout`。我们把读入、校验、求和、更新和日志分别用 `job13/` 下的范围标出。沿 CPU 事件的父链向上走到最近的范围，只数当前范围实际承担的工作。`plan_0` 只在起步验一次，`redundant_0` 在已经验过后仍在求和内重复取最大编号，`recheck_0` 则每步完整重验。后缀 0 代表三步共用拓扑，1 代表每步换版。

![图 13-4　沿父范围区分一次作业中两种取标量。关掉日志只会删掉最右的一次](figures/job.svg)

<details>
<summary>对照例题 · 把取数放回父事件</summary>

| 条件 | 结果与判断 |
|---|---|
| 检查方式 冗余取值，每步换版 关 | 验证 1 次。求和内读取 3 次，日志内读取 1 次。 三步末态的最后一行是 \[1, -0.5\]。 |
| 检查方式 每版复用，每步换版 关 | 验证 1 次。求和内读取 0 次，日志内读取 1 次。 三步末态的最后一行是 \[1, -0.5\]。 |
| 检查方式 冗余取值，每步换版 开 | 验证 3 次。求和内读取 3 次，日志内读取 1 次。 三步末态的最后一行是 \[0.5, 0.5\]。 |

</details>

看[三步事件原件](lab/README.md#data-job-json)。`redundant_0` 有四个 `aten::item`，三个在求和内，一个在日志内。`plan_0` 只剩日志那一个，三个 `index_add` 都还在。若一百万步只在结尾记一次数，投入一个月改日志前至少该问一次它占多少时间。反过来，一次校验如果恰好发生在每步都换版的求解器里，放到名叫“初始化”的函数里并不能少做一次。

到这里可以给工单补上第一条验收条件。**要完整交付所有接收者的下一步状态。** 正确答案由调用者给定，值得追的取值由它在作业中实际出现的位置决定。下一节保留一处反复发生的取值，拆掉其余工作。

<a id="s13-2"></a>

## 13.2　同一个最大编号，四种程序

<a id="s13-2-1"></a>

### 13.2.1　缩小现场时，什么不能丢

先复现那位得到正确答案的同事的问题。他在求和前取出最大编号，检查它有没有越过目标域。把程序缩到[原件第 7–11 行](lab/front.py)的五行。请注意两个不同位置的 `rows` 和 `p.size(0)-1`。

```python
def guarded(x,i,p):
    rows=i.max().item()+1
    if rows>p.size(0)-1:
        raise ValueError('beyond domain')
    return x.new_zeros((p.size(0)-1,x.size(1))).index_add(0,i,x)
```

`rows` 是最低容量。它只参与上界检查，分配仍取目标域全长。我们先只给它已独立验过的非空合法输入。空输入没有最大值，负数未必改变最大值，起点表内部的谎言更不会写在最大值里。**这个函数只用来重现故障，不能担任生产输入的校验器。**

`x` 的形状是 $[3,2]$，步幅 $(5,2)$，元素偏移 1。第 1 行第 1 列在底层第 $1+1\times5+1\times2=8$ 号位置。`i` 为 int64，步幅 2，偏移 1。两者都从更宽的缓冲区切来。先保留这些条件，稍后单独去掉。否则一个把输入改连续才消失的错误，很容易被错归给你同时改掉的那行 Python。

![图 13-5　按元素偏移手算真实取数位置。把填充单元里的数读进最大值，会制造另一件故障](figures/strides.svg)

再构造四次请求。`tail` 目的编号 $[0,2,2]$，`last` 改成 $[0,2,3]$，再回到 `tail`，最后 `one` 取 $[0,0,0]$。每次起点表也随之改对。形状、步幅、类型全部一样。故意把第一个样本再送一次，可以区分“每次重做”和“见过这个值就可以复用”。

<a id="s13-2-2"></a>

### 13.2.2　在前端和后端之间装一个计数器

第 12 章已经把捕获到的 FX 图和实际执行分开。现在要利用这道边界。`torch.compile` 的自定义后端收到一个 `GraphModule` 和示例输入，须返回能执行图的函数。第一次走到后端，给图编一个号。真正调用返回的函数时，再记一次号。下面的程序只在执行成功后记第二笔。

```python
import torch
from front import guarded
from sample import batch, oracle
graphs, calls = [], []
def backend(gm, examples):
    gid = len(graphs)
    graphs.append(gm)
    def execute(*args):
        result = gm.forward(*args)
        calls.append(gid)
        return result
    return execute
torch._dynamo.reset()
f = torch.compile(guarded, backend=backend, fullgraph=False, dynamic=False)
for name in ("tail","last","tail","one"):
    args = batch(name)
    assert f(*args).tolist() == oracle(*args)
assert len(graphs) == 4 and calls == [0,1,0,2,0,1,0,3]
```

第一次请求进入 0、1。第二次又进 0，随后却进了新图 2。第三次把 1 找回来了。第四次出现 3。图号在每组独立试验内从零开始，`4` 是这个后端接单次数，`8` 是区域成功执行次数，用户只调了 4 次。这个后端原样调用 `gm.forward`，仍然会做真实张量运算。它移除了后端代码生成，保留了捕获、恢复和执行。计数器本身也要花时间，测速要拆掉它。

![图 13-6　横向读完一次调用，竖向找复用。后段的三个图号仍有可能执行相同的运算](figures/calls.svg)

<details>
<summary>对照例题 · 把四次调用按顺序送进计数器</summary>

| 条件 | 结果与判断 |
|---|---|
| 第几次 2 | 第 2 次为 last。执行 图 0（复用） → 图 2（新）。 截至此时共收到 3 图，执行 4 次。 |
| 第几次 4 | 第 4 次为 one。执行 图 0（复用） → 图 3（新）。 截至此时共收到 4 图，执行 8 次。 |

</details>

<a id="s13-2-3"></a>

### 13.2.3　让错误在最早能暴露的地方出现

把同一份输入分三次交出去。先用[立即执行](lab/README.md#data-eager-json)检查题目，再接[计数后端](lab/README.md#data-capture-json)，最后让同一个计数器把图转交给 [CPU Inductor](lab/README.md#data-inductor-json)。[记录程序](lab/capture.py)每换一组函数和配置都重置 Dynamo 状态。固定 PyTorch 2.10.0+cpu，主表显式设置 `dynamic=False`，首列采用默认的允许分段模式。最后两列先看能否整图交付，再看四次输出有几次满足四行要求。

|只改最大值的用途|允许分段时的接单／执行|要求整图时的首个结果|整图输出合格次数|
|---|---|---|---|
|`inferred` 用标量分配，删去判断|4／8|1 图，执行 4 次|1／4|
|`guarded` 标量进 Python 判断|4／8|第 9 行，UserError|无输出|
|`tensor_if` 直接判断最大值张量是否 ≥ 4|2／8|第 14 行，Unsupported|无输出|
|`declared` 只从起点表长度分配|1／4|1 图，执行 4 次|4／4|

这张表在两种后端入口的读数相同。中间两行整图时后端接单次数均为零。只换后端并保留这套前端配置，无从修理一个从未收到的图。看错误里自己的第一行程序。第 9 行报 `Could not guard on data-dependent expression u0 + 1 > 4`，第 14 行报 `Data-dependent branching`。前者已经有一个符号整数，后者直接要从张量决定跳转。二者有亲缘关系，但定位时请把两份路径分开。

![图 13-7　把停止点标在后端回调的两侧。没有人接到图和接到一张错误的图，要查两套证据](figures/gate.svg)

<details>
<summary>对照例题 · 哪一条路径能走到后端</summary>

| 条件 | 结果与判断 |
|---|---|
| 程序 guarded，要求整图 关，CPU Inductor 关 | 收到 4 图，成功进入并返回 8 次。 合格 4 / 4。各次交付行数 \[4, 4, 4, 4\] |
| 程序 tensor\_if，要求整图 关，CPU Inductor 关 | 收到 2 图，成功进入并返回 8 次。 合格 4 / 4。各次交付行数 \[4, 4, 4, 4\] |
| 程序 guarded，要求整图 开，CPU Inductor 关 | 收到 0 图，成功进入并返回 0 次。 UserError。Consider annotating your code using torch.\_check\*(). Could not guard on data-dependent expression u0 + 1 &gt; 4 |

</details>

一个容易错过的变量藏在 `fullgraph` 中。按 [2.10 接口定义](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/__init__.py#L2577-L2585)，它既要求单图，又默认启用标量和动态输出形状的捕获能力。对照 [Tensor.item 的判断](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/tensor.py#L1028-L1046)，要在非单图且没有打开标量捕获时才会进入这里报告的中断。于是原来会切开的取值，在整图试验中可以继续往下走。**打开整图后，首错可以向后移动。** 看见新的报错行，先查两轮是否真的只相差“遇错是否退出”。

<a id="s13-2-4"></a>

### 13.2.4　把两段 FX 拼回原程序

从计数器的 `graphs[0].graph.nodes` 开始。`placeholder` 表示调用者交进来的实参，一条计算节点记录调用的目标和参数，`output` 记录交出去的对象。方法调用常写成 `call_method`，普通函数调用写成 `call_function`。读图时把每个节点的使用者也标出来，尤其留心最后一路值被谁取走。

|来源|进入图的值|图中做了什么|出去的值|
|---|---|---|---|
|`guarded` 图 0|`L_i_` 就是 `i`|调用 `max` 方法|只有零维整数张量|
|`guarded` 图 1|`L_x_` 与 `L_i_`|`new_zeros((4,2))`，随后 `index_add`|四行结果|
|`tensor_if` 图 0|`L_i_`|`max` 后以函数节点 `ge` 比较 4|零维布尔张量|

第一个图没有返回 Python 整数，第二个图没有接收比较结果。原始程序明明检查过上界，这次跨越两张图的分支必须到图外找。再看 `p`，它在两段参数表里都消失了，常量 4 却在分配里。固定形状下前端已经能从长度算出 4。假如只改 `p` 的中间一项，这两段计算没有任何机会觉察。后面会把这条线索变成一项专门的拒收测试。

![图 13-8　请用铅笔接上没有画进 FX 的一段。最大值、布尔值和完整结果穿过的是不同出口](figures/fragments.svg)

也可以回到第一节的公共接口核查。[工具包对照](lab/context13.py)用前三个请求重跑。最小长度版本允许分段时接到 3 图，进入 6 次，要求整图时接到 1 图。明写目标域，两组都是 1 图。主线的现象由几行原生操作就能再现。

我们现在知道了该去哪里找丢失的控制流。还有一个更费解的问题。后半张图既然总是开四行，连最大值都没有接收，为什么每遇到一个新的最大值，还要多一次编译？

<a id="s13-3"></a>

## 13.3　后半张图一字不差，为什么还要再编

<a id="s13-3-1"></a>

### 13.3.1　一行 Python 有几个能停下来的地方

先做个预测。第一次输入的最大编号是 2。若编译器在 `rows` 赋值完成后才停，恢复时应该带回什么整数？应该是 3。假如日志里出现的是 2，就要往赋值之前查。用运行脚本的同一套 Python 反汇编，不要借用另一版解释器的偏移量。

```python
from front import guarded
from dis import get_instructions
for op in get_instructions(guarded):
    if op.positions.lineno in (8,9):
        print(op.opname, op.argrepr)
```

[本次的指令记录](lab/README.md#data-extra-json)中，第 8 行有两个 `CALL`。第一个把 `i.max()` 留在求值栈顶，是个零维张量。第二个调用 `item`，留下一个 Python 整数。接下来才有 `LOAD_CONST 1`、`BINARY_OP +`、`STORE_FAST rows`。第 9 行另有一次读取长度的调用、一次减法、`COMPARE_OP >` 和 `POP_JUMP_IF_FALSE`。按顺序在纸上写下栈顶，很快就能把“取出数”和“用这个数选择走哪条路”分开。

![图 13-9　从左到右逐条执行。若在第二次调用后交接，栈顶是整数 2，局部变量 rows 还没有值](figures/bytecode.svg)

这正是 Dynamo 能深入到行内的原因。[编译包装的入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/eval_frame.py#L946-L953)在调用原函数前设置帧求值回调。这里的帧保存一次 Python 调用的局部变量、下一条指令等状态。[一次转换尝试](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/convert_frame.py#L1335-L1348)把代码对象交给变换，取回新的字节码和追踪结果。沿[符号解释器的单步入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L1291-L1317)走，可以找到当前指令、下一位置和跟踪栈。这里模拟各条指令对程序状态的作用，能表达为图计算的部分才逐步留下 FX 记录。

读这几处源码时，分清两支笔。一支写将来给后端的张量程序，另一支写负责调用它、维护原程序语义、继续执行后续指令的 Python 字节码。[Dynamo 的机制说明](https://docs.pytorch.org/docs/main/torch.compiler_dynamo_deepdive.html)也从这两类产物解释执行。若只保存前一支笔的输出，恰好会丢掉当前最需要解释的行为。

<a id="s13-3-2"></a>

### 13.3.2　追一个看似凭空冒出来的变量

允许分段时，取标量的调用触发中断。请读[保留调用并接上恢复指令的代码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L967-L988)。变换保留必须执行的操作，重新接到下一条指令。再跟到 [create_call_resume_at 的输入约定](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L2902-L2925)。原来不支持的那条指令已经执行，恢复函数要接住的是它执行**之后**的栈。

怎样把尚未命名的栈值传给另一个函数？可以临时给它取个参数名。[恢复代码构造参数表](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/resume_execution.py#L362-L377)时使用 `___stack{i}`。这次只有一个这样的值要追。把下面的文字当作对日志的解释图，实际生成的字节码还要维护原来的调用环境。

```text
第一段图(i)             → 零维张量，里面是 2
Python 调用 item        → 整数 2
恢复处接 ___stack0 = 2  → 加 1，存到 rows，做比较
第二段图(x, i)          → 在 4 × 2 的表里汇聚
```

![图 13-10　把图接口画在内圈，把恢复函数画在外圈。外圈用过的参数可以不进内圈](figures/resume.svg)

编译好的程序有适用条件，常称为**守卫**。可以把它理解成允许重用上次判断的一张清单。只要将来调用仍满足清单，运行时就能使用对应版本。否则要再找别的可用版本，必要时重新追踪。[CheckFunctionManager](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/guards.py#L3563-L3587)从输出状态接取这些条件。它是沿日志找检查管理逻辑的入口。追问整数为何被当作常量，还要看[特化配置的说明](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/config.py#L95-L100)。本实验关闭动态形状，传进恢复处的 Python 整数会按具体值特化。

<a id="s13-3-3"></a>

### 13.3.3　用两条互相排斥的解释读日志

一种解释是消息张量布局变了。另一种是布局没变，恢复处假定的某个值变了。用 [TORCH_LOGS](https://docs.pytorch.org/docs/2.10/logging.html) 同时打开 `graph_breaks`、`guards` 和 `recompiles`。前者告诉我们为什么切开，中间一项列出重用条件，最后一项告诉我们旧版本为何失配。[抽取脚本](lab/diagnose.py)与[筛选后的记录](lab/README.md#data-logs-json)可以用于课后逐条核对。

```python
import json
from pathlib import Path
rows = json.loads(Path("work/first/logs.json").read_text())["guarded-False"]
for line in rows:
    if "___stack0" in line or "Recompiling function" in line:
        print(line.split("#")[0].strip())
```

沿 `TENSOR_MATCH` 看，`i` 仍然是大小 3、步幅 2 的 int64，`p` 仍然是大小 5、步幅 1 的 int64。出现重编译的函数名却带着 `resume_in_guarded_at_8`。把三条 `EQUALS_MATCH` 和两次失配按先后放回输入流。

|请求|恢复时栈顶|先前哪些条件不合|执行的后半段|
|---|---|---|---|
|`tail`|2|初次建立条件|1|
|`last`|3|等于 2|2|
|`tail`|2|已有可用版本|1|
|`one`|0|等于 2 与等于 3 都不合|3|

手里明明只有一个分支结果，三个数加一都没有超过 4。可是**一个整数等于 2**比**一个整数加一不超过 4**严格得多。前者一旦被采用，前端即使最终走到同一行，也可以产生三份不同的重用条件。[记录](lab/README.md#data-capture-json)里后半段三份 `code` 文本逐字相等。是否共用更低层的编译缓存、目标代码是否也生成三遍，还得继续取证。

![图 13-11　把允许通过的整数涂出来。值相等和比较结果相等给出的可重用范围相差很大](figures/equality.svg)

<details>
<summary>对照例题 · 模拟恢复参数的适用范围</summary>

| 条件 | 结果与判断 |
|---|---|
| 栈顶整数 2 | 栈顶 2，rows 为 3。比较结果允许继续。 命中已有等值条件，对应图 1。 此处只按条件推演。 |
| 栈顶整数 5 | 栈顶 5，rows 为 6。本应走越界处理。 在记录的三个等值条件中均无匹配。 此处只按条件推演。 |

</details>

守卫也有管不到的事。`p` 的长度和步幅都对，并不保证它从零开始或逐项不减。命中缓存只说明某个编译版本还适用。数据生产者交来的表是否一致，依然需要单独的业务校验。

<a id="s13-3-4"></a>

### 13.3.4　换一个切口，验证刚才的推理

先不改 `fullgraph=False`，局部启用 `capture_scalar_outputs`，只送前两次请求。若反复特化来自取数后的恢复参数，那么把取数和比较留在前段，后段就有机会共用。

```python
import torch
from front import guarded, inferred
from capture import record
with torch._dynamo.config.patch(capture_scalar_outputs=True):
    for fn in (inferred, guarded):
        run = record(fn, ["tail","last"])
        print([g["ops"] for g in run["graphs"]])
        print([c["id"] for c in run["calls"]])
```

`inferred` 只交出一张图，仍少交一行。`guarded` 前段现在完整保留 `max → item → add → gt`，两次都走 0、1。取数处的障碍解除了，跳转处仍会切开。源码上，[符号布尔条件求值失败时](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L797-L815)允许部分编译就转向分段。直接把张量交给 Python 时，另有[允许切开时的路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L730-L740)以及[无法处理跳转的诊断](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L829-L838)。这能解释上一节的两种首错。

再把 `q*.5+guarded(...)` 放回三步推进。分别编译单步、编译含循环的外层函数。固定同一份输入，[两个允许分段的试验](lab/README.md#data-extra-json)都交出乘、取最大值、归约、加四个区域，顺序重复三次，共进入十二次。整图两边都停在同一处判断。把边界移到循环外面，不能让内部突然知道一个尚未读到的数。

![图 13-12　先改取值开关，再改循环包围范围。横着比较断在哪里，竖着数一份作业跨过几次](figures/loop.svg)

查重复编译时，先在失配信息里找出**哪个函数的哪个假设**过期。上例是恢复处记住了一个具体整数。下一步我们索性让这个整数留在图里，看看它能走多远。

<a id="s13-4"></a>

## 13.4　一个还不知道值的整数，能走多远

<a id="s13-4-1"></a>

### 13.4.1　只给你一份张量说明书

把两份目的编号分别装进不透明的盒子。外面都写着 CPU、int64、长度 3、步幅 2、偏移 1。能否写出对整个张量求最大值后，结果张量长什么样？能。两份结果都是同类型的零维张量。能否提前写下最大值是多少？两盒分别装着 `tail` 和 `last`，这恰好是说明书没有回答的事。

[FakeTensor](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_fake_tensor.html) 允许追踪过程在没有这份实际载荷的情况下继续推演元数据。下面直接搭一套形状环境，故意把所有输入尺寸固定住，单独观察整数从何而来。这是版本相关的内部调试接口。

```python
from context13 import fake
from sample import batch
a, b = [fake(batch(k)) for k in ("tail","last")]
assert a == b
print(a["index"], a["scalar"], a["unbacked"], a["comparison"])
```

进入 [fake 的实现](lab/context13.py)看四步。`from_tensor` 保留输入布局。`z.max()` 的形状和步幅都变成空列表，表示秩零，里头依然应该有一个元素。`hi.item()` 在允许捕获标量的形状环境里给出类型 `SymInt`、显示名 `u0`。计算 `number+1>4` 可以构造出一个表达式，真正要求它变成 Python 的真或假时，得到 `GuardOnDataDependentSymNode`。两次各自创建的环境都从 0 编号，两个 `u0` 不因此具有相同的运行值。

![图 13-13　上排是只读元数据的推演，下排是真实运行。用手遮住下排，看看上排哪一步还缺条件](figures/fake.svg)

对照[取标量的假实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_impls.py#L663-L683)。先查这个对象是否已有记录。如果没有能表达标量的环境，就报告数据依赖。如果允许，按类型创建符号。整数走 [create_unbacked_symint](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/experimental/symbolic_shapes.py#L4933-L4950)，它会建符号、登记取值范围和产生位置。这里没有从盒子里取出一个示范答案。

<a id="s13-4-2"></a>

### 13.4.2　区分“可以晚一点知道”和“现在就请选路”

把三种信息源排在一条时间线上。

|信息|本例最早可得时刻|追踪时能怎么用|
|---|---|---|
|固定布局下的 `p.size(0)`|读到输入描述时|写入常数 5，并维护相应适用条件|
|把同一维当成可变输入尺寸|实际调用的入口|用带示例值的符号表示，例如先看到 5，按需要建立范围或等式条件|
|由 `i.max()` 产生的整数|读过真正的目的编号后|先保留符号关系，能否继续取决于使用者及可证明的约束|

第二类在编译器文献里常叫 backed symbol，有来自输入的具体提示值。第三类这里是 unbacked symbol，不能借一个提示值替当前 Python 分支作决定。[开发者讨论](https://dev-discuss.pytorch.org/t/backed-to-unbacked-from-guardable-to-guardless-shapes-in-pytorch/3333)介绍了这两类表示的取舍。不要用变量名判定能力。若已有约束足以证明命题，缺一个具体值也未必妨碍判断。眼下没有提供“所有编号都在合法范围”这件事实。

`inferred` 用 `u0+1` 写下未来要分配的行数。只要后续能表达这个大小、在运行时绑定并检查它，就可以继续记录。`guarded` 却要立刻决定是否追踪 `raise` 后面的正常路径。[从跳转到 evaluate_expr](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/variables/tensor.py#L1512-L1523)，求值需要建立条件，内部异常在本配置下转成用户看到的 `UserError`。给输入尺寸更多自由，仍不会把目的编号的内容印到盒子上。

![图 13-14　同一符号交给两个使用者。分配器能收到一份稍后兑现的表达式，Python 跳转此刻就要选下一条指令](figures/when.svg)

用[额外试验](lab/README.md#data-extra-json)挑战这个解释。把输入改连续，整图仍停在 `u0+1>4`。恢复原始步幅，只改 `dynamic=True`，诊断里能看到尚未代入提示值的 `u0+1 > s7-1`。右边多了一个尺寸变量，左边的数依然未知。对于长度变化本身造成的版本增多，动态尺寸当然有用。这里卡的是另一项信息。

<a id="s13-4-3"></a>

### 13.4.3　图里已经有断言，为什么仍然放过错答案

打开 `inferred` 的整图记录。在 `max` 和 `item` 之后第一次出现比较 `item >= -1`，旁边带着 `aten._assert_scalar`。接下来 `sym_sum` 表示 $1+u_0$，再检查 $0\leq 1+u_0$，随后才有 `new_zeros`。把两条不等式都写到纸上，发现就这份图而言它们表达了同一条非负尺寸要求。它们既没要求行数等于 4，也没检查所有目的编号非负。

设最大值为 2。第一条 $2\geq -1$，第二条 $0\leq3$，都成立，放心地开三行。设最大值为 4，两条也成立，按表达式会开五行。两种情形都不符合节点更新要求。**尺寸可构造、每个地址可访问、结果对齐目标域，是三种需要各自证明的性质。**

看看生成的程序如何把未知量变回一个数。[降低实验](lab/lower.py)保存了变换后的图、包装函数、生成的 C++ 片段以及预热后的事件。只取 `inferred` 的第一份程序。序号为相对于包装函数开头的行号。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/lower.json").read_text())
for k in ("inferred","plain"):
    for line, statement in z[k]["programs"][0]["lines"]:
        print(k, line, statement)
```

第 6 行开一份零维整数缓冲，第 7 行调用 `cpp_fused_max_0`，第 8 行出现 `u0 = buf0.item()`。两次条件检查之后，第 17 行才按 `(1+u0, 2)` 分配，接着是合并清零和求和的调用。再从[同一份运行记录](lab/README.md#data-lower-json)找 `tail`。最大值区域之后有 `aten::item`，其下有 `aten::_local_scalar_dense`，然后才到求和区域。换成已给定行数的 `plain`，包装中直接开 $4\times2$ 的表，随后调一次生成的求和实现。

![图 13-15　把 FX 节点对上包装函数中的调用，再对上事件。完整的图中仍有一次先算出数再决定分配的依赖](figures/wrapper.svg)

<details>
<summary>对照例题 · 沿程序包装找一次真实读取</summary>

| 条件 | 结果与判断 |
|---|---|
| 程序 推断行数 | 第 8 行 u0 = buf0.item() · tail 内部的 aten::item 事件有 1 个。提交时读状态另计。 |
| 程序 已知行数 | 该包装未见 .item() · tail 内部的 aten::item 事件有 0 个。提交时读状态另计。 |

</details>

最初切开的地方确实可以连上。然而若执行时分配仍在主机，决定大小的结果还在加速器，究竟在哪一层等待、是否由容量复用避掉等待，要用目标后端产物和时间线回答。这里看到的是 CPU 包装中的信息依赖。不能把它直接换算成一次 NPU 同步或若干微秒。

<a id="s13-4-4"></a>

### 13.4.4　日志建议加检查，应该照抄吗

仔细读报错第一行，它建议考虑 `torch._check`。假如上界是调用者承诺的前提，越界必须使本次计算失败，图里的运行时断言可能刚好符合委托。先拆出一个**只有计数、没有地址使用者**的试验，避免让错误编号流进实际归约。

```python
import torch
from front import checked_size
from sample import batch
f = torch.compile(checked_size, backend="eager", fullgraph=True, dynamic=False)
assert f(*batch("tail")) == 3
try:
    f(*batch("past"))
except RuntimeError as exc:
    print(str(exc).splitlines()[0])
else:
    raise AssertionError("accepted a count outside the domain")
```

[函数](lab/front.py)只算 `count = i.max().item()+1`，执行 `torch._check(count<=p.shape[0]-1)`，再返回计数。对照[接口的异常语义](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/__init__.py#L1717-L1734)和实际 FX，可见 `item <= 3` 对应的运行时断言。[Inductor 的越界记录](lab/README.md#data-lower-json)也在 `past` 上报 `u0 <= 3`。它让一个可失败的前提进入程序。它没有把 3 补成 4，没有证明所有元素合法，也没有保留原来上层若想捕获的 `ValueError` 类型。

![图 13-16　先写坏样本到达时应当发生什么。报错退出、退回状态和继续执行另一路会产生不同的程序](figures/check.svg)

若系统应把坏样本退给调度器、同时继续下一份请求，用异常结束本次计算还需要额外的恢复协议。若系统要走另一条计算路径，断言更不能充当那条路径。接下来我们把委托补全。有效消息必须产生四行结果，非法输入不能产生一次危险访存，拒收时旧状态必须保持原样。先看能在进入计算之前完成哪些证明。

<a id="s13-5"></a>

## 13.5　第一种修法　让检查结果和网格一起换版

<a id="s13-5-1"></a>

### 13.5.1　删掉一次多余取值，差点删掉谁的责任

假如网格划分器在主机上产生边表，每隔一百步才重新划分一次。每步消息不同，接收者及消息的排列不变。能否把已经验证过的目的编号交给一段没有判断的张量程序？先把最内层写出来。

```python
from routes import reduce_rows
from sample import batch
x,i,p = batch("wrong")
print(reduce_rows(x,i,p).tolist())
print([x[a:b].sum(0).tolist() for a,b in zip(p[:-1],p[1:])])
```

`wrong` 的 `i=[0,2,3]`，`p=[0,1,1,3,3]`。第一行打印按编号投递的结果，节点 2 收到 $(3,4)$，节点 3 收到 $(-1,2)$。第二行按区间把两条消息都交给节点 2。两条实现都只碰合法地址，行数都恰好为 4，整表各列的总和都一样。哪一条对？输入内部互相矛盾。倘若前向按编号、另一条路径按区间，我们可能把两个互不相容的操作当成等价实现。

![图 13-17　第三条消息在两份描述中被分给了不同的行。用总和、最大值或输出尺寸都找不回这个错误](figures/membership.svg)

<details>
<summary>对照例题 · 只改第三条消息的去向</summary>

| 条件 | 结果与判断 |
|---|---|
| 目的行 3 | 原值 3，查表使用 3。范围 \[3, 3)。 编号合法，但消息 2 不属于该区间，拒收。 |
| 目的行 4 | 原值 4，查表使用 3。范围 \[3, 3)。 原编号越界，拒收。 |

</details>

因此第一项设计决定是**谁说了算**。若接口只承诺无序消息和编号，就删掉多余的分段表，只检查地址及相应形状。若求解器另一处依赖按行切片，要求两张表描述同一份排序，就必须证明它们一致。本实验选择后一份委托。这样保留两种表示才有价值，也给日后把一种归约替换成另一种留出了证据。

<a id="s13-5-2"></a>

### 13.5.2　按什么顺序检查才不会先出事

令外部状态有 $N\geq1$ 行、消息有 $E$ 条。主机从状态表拿到 $N$，独立于提交过来的 `p`。先检查设备、类型、秩、消息宽度为正、两份消息维相等和 `len(p)==N+1`。这个次序保证下一步读首末元素有意义。再检查以下命题。

1. 第一个起点是 0，最后一个是 $E$。相邻位置按原有 int64 次序不减。因此每一个边界都在 $[0,E]$，允许相等。
2. 每个目的编号都落入 $[0,N)$。这一关排除负数，也排除过大的数。用全表的最大值做不了下界检查。
3. 对第 $r$ 行，检查半开区间 $[p_r,p_{r+1})$ 内的每个编号都等于 $r$。第一关保证全部区间恰好把消息分完，不会遗漏表外的消息。

[参考校验器](lab/sample.py)在 CPU 上把数据取成列表，逐区间查。[另一个实现](lab/routes.py)的 `validate_owned` 可选择 NumPy。先比较端点和相邻元素，再作差，以各行长度为重复次数，生成期望编号并逐项比对。例子中把 $[0,1,2,3]$ 分别重复 $[1,0,2,0]$ 次，得到 $[0,2,2]$。这条路径消除了逐元素进入 Python 的成本，却引入一份长度 $E$ 的暂存。

为什么不一上来就用 `diff` 和 `repeat`？若伪造的中间边界是极大的正整数，按它申请重复数组会先付出代价。对带符号整数，先作差再判正负还可能遇到溢出。通过端点与顺序后，差值才被约束在 $[0,E]$，总长才保证是 $E$。同样地，先把编号降成窄整数再检验，$2^{32}+2$ 可能冒充 2。[边界集](lab/README.md#data-boundary-json)专门带了宽整数、最小有符号整数和异常中间边界。

![图 13-18　从上到下，每一关给下一次读表或分配提供一个前提。交换顺序前先指出丢掉的前提](figures/sequence.svg)

<a id="s13-5-3"></a>

### 13.5.3　一份验证结果到底能用到什么时候

现在有一条真实的性能机会。校验只依赖整数表及其与状态、消息的布局约定。让数据生产者给每一版拓扑分配一个编号，固定该版的**消息顺序和接收者身份**。把验证过的两个整数张量放在同一个对象里，计算只接收这一版的消息。下面试着从外面改坏它。

```python
from sample import batch
from routes import Layout
x, i, p = batch()
plan = Layout(x,i,p,4,1)
old = plan.apply(x,1)
i[-1], p[-2] = 3, 2
copy_i, copy_p = plan.inputs()
copy_i[0] = 3
assert plan.apply(x,1).equal(old)
new = Layout(x,i,p,4,2)
assert not new.apply(x,2).equal(old)
try:
    plan.apply(x,2)
except ValueError as e:
    assert str(e) == "stale revision"
else:
    raise AssertionError("old plan ran on the new revision")
```

[Layout](lab/routes.py)构造时先复制整数表，在自己持有的副本上验证。`inputs` 交出去的仍是拷贝。`apply` 拒收版本不符的调用，复核消息布局，再核对内部张量版本计数，最后调用受信任的同步执行函数。[实跑的版本交替](lab/README.md#data-repair-eager-json)保留旧结果和新结果。新版本节点 3 收到原来发往节点 2 的最后一条消息。旧对象没有跟着外部写入悄悄变义。

![图 13-19　值可以每步变化，身份要维持到本版最后一次使用。新拓扑先验证，再切换可用对象](figures/revision.svg)

三条限制关系到能否把原型搬到线上。第一，若同形的 `x` 被重新排序，生产者却仍然报旧版本，接收者无法从一对浮点数认出它本来的身份。排序变化也必须换版，或者随消息给出可验证的映射。第二，`_version` 是这里的辅助诊断，原型要求发布期间没有并发写，执行器也不能改收到的表。绕开版本计数的外部写入、异步复制尚未完成、其他流还在使用旧内存，都不由这个 Python 对象解决。第三，若消息在设备上生成且每步重连，把整张表拿回主机验证再传回去可能比原来的读标量更贵。

为异步实现画出必需的四个事件。生产者结束写入，校验对已完成的数据生效，使用者等到对应版本就绪，最后一个使用者完成后才可回收。能保住这条顺序，才有资格把每步的验证移到每版一次。若做不到，宁愿保留更窄的有效期。

<a id="s13-5-4"></a>

### 13.5.4　用比手写样例更密的一圈反例试它

[输入审计](lab/audit_inputs.py)做了两个方向相反的试验。固定 $p=[0,1,1,3,3]$，让三个编号分别在 $-1,0,1,2,3,4$ 中独立选，$6^3=216$ 种组合只有 $[0,2,2]$ 被接受。换个方向，先为 1 至 5 个节点、0 至 4 条消息枚举全部非降编号，依照每行计数造出必定正确的 `p`，然后每次把一个内部起点单独加一。

```python
from math import comb
counts = [sum(comb(n+e-1,e) for e in range(5)) for n in range(1,6)]
print(counts)
assert sum(counts) == 251
assert sum((n-1)*c for n,c in enumerate(counts,1)) == 799
```

这个计数可以手算。把 $E$ 个相同的点与 $N-1$ 个隔板排成一排，隔板之间的点数就是每行的消息数，任选点的位置即可。每份合法表又有 $N-1$ 个内部起点能各改一次。两种主机验证、后面要介绍的张量判据、掩码实现与选择实现，在这批立即执行检查中都通过 251 份正例，拒绝 799 份破坏。合法表里有 126 份不满足“按最大值推出的长度等于域长”。这个比例来自特意枚举的集合，不能当作真实网格出错率。

![图 13-20　先造必然正确的排序，再逐个移动内边界。相邻行原来都空也值得试](figures/enumerate.svg)

<details>
<summary>对照例题 · 独立重算第一个穷举试验</summary>

| 条件 | 结果与判断 |
|---|---|
| 接收者数 4 | 4 行，0 至 4 条消息各有 \[1, 4, 10, 20, 35\] 份排序。 合法表 70 份，每份可以破坏 3 个内边界，共 210 份负例。 |
| 接收者数 5 | 5 行，0 至 4 条消息各有 \[1, 5, 15, 35, 70\] 份排序。 合法表 126 份，每份可以破坏 4 个内边界，共 504 份负例。 |

</details>

这项改法值得优先交给拥有网格版本的输入层。可以同时消除一个标量依赖和许多重复检查。它的成本包括复制、验证、换版和持有旧对象。如果拓扑每步都更新，或者合法性只能在设备算完后知道，上一节的未知数就回来了。下一节把决定留在图内。

<a id="s13-6"></a>

## 13.6　第二种修法　把决定留在图里

<a id="s13-6-1"></a>

### 13.6.1　先让尚未通过检查的输入也有安全的读法

现在换成每一步重建邻接关系的求解器。下一版拓扑仍在设备上生成，除非读回整张表，主机事先不知道哪些目的编号有效。这个时候可以把校验也写成张量计算。外部依然负责设备与类型、维数、容量、$N\geq1$ 和 `p` 长度等元数据约定，返回接口改成一个零维布尔张量 `ok` 和一张固定大小的结果表。

上节从每行区间查向消息。为了一次平行检查所有消息，换个方向，从第 $e$ 条消息倒查它声称的行 $i_e$。应当满足

$$
0\le i_e<N,\qquad p_{i_e}\le e<p_{i_e+1}.
$$

先停一停。若把这两项写成张量表达式，再用按位与连起来，右边查表时就已经需要左边成立了。张量的 `&` 没有逐项短路这项保证。给非法编号 4 查 `p[5]`，错误发生在我们刚开始检查错误的时候。

![图 13-21　原编号走判定路径，限幅后的副本走地址路径。沿编号 4 走一遍，右端最多读到 p[4]](figures/address.svg)

[valid_slots](lab/routes.py)另造一份地址 $s_e=\min(\max(i_e,0),N-1)$。用 $s_e$ 和 $s_e+1$ 去取两个边界，读出的边界只作比较值，绝不再拿它们去寻址。**是否可信仍用原来的 $i_e$ 判定。** 如果编号合法，限幅没有改变地址。如果非法，读取是安全的，判据一定为假。再与起点、终点及单调检查相交，才得到整份输入的状态。

```python
from sample import batch
from routes import validity, bad_but_safe
x,i,p = batch("past")
ok,safe = validity(i,p)
assert not bool(ok) and safe.tolist() == [0,2,3]
assert bad_but_safe(x,i,p)[3].tolist() == [-1.,2.]
```

最后一行展示了一种特别难抓的错误修复。把 4 限到 3，归约就能执行，输出形状也对，最后一个节点却凭空收到一条消息。限幅只授予程序一次安全读写的能力。它没有授予程序把该结果交出去的权利。

<a id="s13-6-2"></a>

### 13.6.2　把两个可能的未来都交给编译器

如果输入有效，求和。否则，返回零表并拒收。用 [torch.cond](https://docs.pytorch.org/docs/2.10/generated/torch.cond.html) 表达这项决定，把条件、两个分支函数和它们的操作数一并交出去。先用两个都返回同形、同类型、独立新张量的纯函数，避开分支里的外部副作用。对照 Python 的 `if`，这次记录程序时能把两条可能的路径都保留下来，执行时再选择。

```python
import torch
from routes import conditional, finish
from sample import batch, oracle
f = torch.compile(conditional, backend="eager", fullgraph=True, dynamic=False)
args = batch("tail")
assert finish(f(*args)).tolist() == oracle(*args)
ok,z = f(*batch("past"))
assert not bool(ok) and not z.count_nonzero()
```

打开[计数后端原件](lab/README.md#data-repair-capture-json)的 `cond.graphs[0]`。外层有 29 个调用类节点，展开 `children`，真分支是分配和累加，假分支只有分配。记录两条分支是否意味着运行两遍？请翻到[生成的程序](lab/README.md#data-lower-json)中 `cond` 的包装函数第 16 行。这里实际写着 `if buf2.item()`。`tail` 的事件末尾出现带 `index_add` 的生成函数，`past` 则进入只产生零表的一支。两组事件中都能找到 `aten::item`。

![图 13-22　左侧画捕获到的两个子图，右侧分两次记录真正执行的分支。别漏读中间的判断](figures/conditional.svg)

<details>
<summary>对照例题 · 切换真正执行的条件分支</summary>

| 条件 | 结果与判断 |
|---|---|
| 交入编号 4 关 | 状态 true。最后进入 cpp\_fused\_clamp\_index\_add\_new\_zeros\_1。 交回最后一行 \[0, 0\]。可以推进。 |
| 交入编号 4 开 | 状态 false。最后进入 cpp\_fused\_clamp\_new\_zeros\_2。 交回最后一行 \[0, 0\]。不得推进。 |

</details>

这里有两件可分别验收的工作。第一件已做到，分支可以穿过 Dynamo 交给后端。第二件要到具体实现上看，运行时判断能否停留在目标设备中。当前 CPU 产物把决定放回了包装程序。这个版本的条件操作仍有限制，换后端后应先验证两支的返回类型、布局、梯度和实际执行位置。

<a id="s13-6-3"></a>

### 13.6.3　把选择提前到写入之前，还是推迟到两边都算完

如果目标后端没有合适的条件控制流，改写成选择值常常更容易。请特别留意 `torch.where` 接收的实参。

```python
from routes import validity, yes, no
from sample import batch
import torch
x,i,p = batch("past")
ok,safe = validity(i,p)
y = yes(x,safe,p)
z = no(x,safe,p)
assert y[-1].tolist() == [-1.,2.]
assert not torch.where(ok,y,z).count_nonzero()
```

在立即执行里，`where` 看到的是已经算好的两份候选值。写在一行里也不能给它一个会越界的真分支。图编译后是否省掉某些计算要看产物。这里 `where` 的第一份包装里只有一次长名字的生成调用。进它的 C++ 循环看，先有对 `out_ptr2` 的累加，再由 `blendv` 在向量上选择。坏样本同样进入该函数。一次进入可以包含多个循环和一张用完即弃的表。

![图 13-23　两条路在选择之前就已相遇。画出坏输入下实际做了却没有交付的加法](figures/where.svg)

还有一种需求。节点数不变，消息数会在 0 到 4 之间跳动，希望同一份固定布局多用几次。把消息容量设为 $K=4$，另传一个**有效前缀长度** $c$。先检查 $0\le c\le K$ 和 $p_N=c$，每个槽位的活跃条件为 $e<c$。仅对活跃槽位要求编号与区间一致。把无效槽的消息选成零，所有地址先做安全变换，再归约。这样选择发生在累加之前。

```python
from sample import batch, oracle
from routes import pack, bucket
for name in ("tail","empty"):
    args = batch(name)
    x,i,p,c = pack(*args,4,4)
    assert i[-1].item() == -1 and x[-1,0].item() == 777
    ok,y = bucket(x,i,p,c)
    assert bool(ok) and y.tolist() == oracle(*args)
    assert not bool(bucket(x,i,p,c+1)[0])
```

[装桶程序](lab/routes.py)故意在补位槽填上 777 和 −1。若填零和合法编号，一份忘记清除补位贡献的代码也可能通过。空输入的四个槽全都不活跃，`p` 五项全零，返回合法的零表。前缀长度由入口实际装入的条数产生，不能从可能有错的 `p[-1]` 自己复制一份来作证。本例假定有效槽紧密排列，若存在中间空洞，需另交掩码与相应的编号映射。

![图 13-24　把有效前缀从 3 拨到 0。容量、消息数和接收者总数中，只有一项必须跟着改变](figures/bucket.svg)

<details>
<summary>对照例题 · 在容量 4 里模拟装入有效前缀</summary>

| 条件 | 结果与判断 |
|---|---|
| 有效槽 3，谎报多了一项 关 | 装入 \[0, 2, 2\]，边界 \[0, 1, 1, 3, 3\]，申报 3 项。 合法。仍有 1 个补位槽，需安全地址和零贡献。 |
| 有效槽 4，谎报多了一项 关 | 装入 \[0, 2, 2, 3\]，边界 \[0, 1, 1, 3, 4\]，申报 4 项。 合法。仍有 0 个补位槽，需安全地址和零贡献。 |
| 有效槽 3，谎报多了一项 开 | 装入 \[0, 2, 2\]，边界 \[0, 1, 1, 3, 3\]，申报 4 项。 与终点不符，拒收。 |

</details>

在[同一组正反例及梯度试验](lab/README.md#data-repair-inductor-json)中，固定形状策略下 `where` 的四份图分别覆盖非空、空与两种求导状态的组合。固定四槽后只用两份，但每份外层调用节点从 31 增至 38。实际仍要打包，补位也可能发起零值累加。[NVIDIA 在 CUDA Graph 动态模式中的做法](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/handling-dynamic-patterns.html)同样值得对照，尤其是固定容量、缓冲区与有效范围。CUDA Graph 对设备工作重放的要求和 Dynamo 捕获 Python 的约束各有自己的验收点。这里观察到的两份 FX 图没有证明任何设备重放已经成立。

<a id="s13-6-4"></a>

### 13.6.4　拒绝一份更新，为什么不能只把增量清零

看一眼最初的递推。坏样本若只返回 $Y=0$，调用者照常执行，旧状态仍会乘上 $0.5$。节点 3 的第一分量会从 8 变成 4。**保持原状的要求是在提交时兑现的。** [作业](lab/workload.py)在 `status` 范围内先调用 `finish`，由主机读取状态，拒收时在更新之前抛出异常。它把读取从图中移到了调用者，等待成本没有因名字变化而消失。

也可以把未通过的整步在图里选回旧状态。调度器若还要推进时间、替换邻接表、更新优化器或扣除一步预算，所有这些副作用都受同一个成功条件约束。先列清谁会看见结果，再决定在哪里消费那一个布尔值。若下一步无条件依赖这次成功，延迟读取的自由度很小。若多个请求彼此独立，就有机会合并状态读取。

第一种修法利用信息已经提前可得。第二种修法把断言、条件、选择和掩码分开，明确哪些工作必须在知道真值之前也安全。还剩最后一条路。如果校验与汇聚在同一个已有库中完成，能否只把一次调用留下来？

<a id="s13-7"></a>

## 13.7　第三种修法　把已经实现的工作交给一次外部调用

<a id="s13-7-1"></a>

### 13.7.1　跨过前端需要一份什么样的接口

你手里如果已有一个经过验证的分段库，重写它的每一条判断可能得不偿失。让编译器看见一次有明确语义的调用，是值得尝试的。代价是要自己负责界面两边的约定，前端也失去直接观察内部操作的机会。[自定义操作教程](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)和[关于不同注册边界的开发者讨论](https://dev-discuss.pytorch.org/t/custom-ops-under-torch-compile-autograd-function-vs-torch-library-custom-op/3338)可用于区分两个动机。给已有张量组合另写反向，和要求编译器把整个实现视作外部操作，牵涉的职责不同。

[随书程序](lab/routes.py)用 `torch.library.custom_op` 注册 `course13::checked_sum`。仅提供 CPU 实现，故意继续使用主机列表检查，好让你在图中找不到这些操作时仍知道它们去了哪里。输入为消息和两份整数表，声明不修改实参，返回两个新张量。第一个是按域长开好的结果，第二个是零维布尔状态。薄薄一层 `custom` 把它们换回本章统一的 $(ok,Y)$ 顺序。

为什么还要一份 fake 实现？追踪时外部实现读不到表内整数，但后面的操作必须知道两份返回值的设备、类型和布局。这里可以从 `p` 长度和 `x` 宽度推出 $[N,F]$，可以用整数表的设备生成布尔标量。fake 只给出这些承诺，不能假定 `ok` 为真，更不能为方便把未知行数伪造为常量。若产品要求只交非空行，这份 fake 接口就得改。

![图 13-25　沿三个时刻读一个注册。追踪要输出描述，运行要实际值，训练还要知道怎样把上游信号送回去](figures/opaque.svg)

在[只记录的结果](lab/README.md#data-repair-capture-json)中，`custom` 外层仅三个调用，一次外部操作和两次取元组成员。[CPU 程序](lab/README.md#data-lower-json)的包装确实调用 `torch.ops.course13.checked_sum.default`。进入事件树继续找，仍会见到 `course13::checked_sum` 下面的实际操作。问“31 个调用能否减到 3 个”容易，问“能否跨这个外部边界把前一段生成消息的计算和归约合起来”更值得答。若没有进一步分解或专门的后端规则，下游只能按接口使用结果。把原来可见的张量组合藏起来之前，应先列出希望保住的融合机会。

<a id="s13-7-2"></a>

### 13.7.2　不要让一组全为 1 的梯度替你验收

把输出的四行分别交给一个不同的上游权重。第一条消息只贡献给节点 0，后两条都贡献给节点 2。所以反向应把节点 0 的权重抄一遍，把节点 2 的权重抄两遍。这里无需求额外的高阶导数，只需要弄清写入和读取的行号是否互相对应。

```python
from sample import batch, UP
from routes import custom
import torch
x,i,p = batch()
x.requires_grad_()
ok,y = custom(x,i,p)
assert bool(ok)
dx, = torch.autograd.grad(y,x,torch.tensor(UP))
assert dx.tolist() == [[1.,-1.],[-2.,4.],[-2.,4.]]
```

[反向注册](lab/routes.py)把布尔状态标为不可微，保存它和编号以及行数，按安全编号读取 `g_y`，失败时选回零。两份整数输入没有梯度。全 1 权重会让把目的行读错的实现也拿到全 1。不同且带符号的行能区分这些情况。随书[三路测试驱动](lab/test_routes.py)对每种候选分别重复五份合法结果、五份坏输入和五份合法一阶反向。对这些合成的二进制可精确表示的小数可以直接比较。它没有给不同加法顺序下的任意浮点网格规定逐位一致。

![图 13-26　正向两条消息写同一行，反向从那一行读两次。若交换消息 0 和 1 的目的行，哪项梯度检查会漏报](figures/backward.svg)

还有一个工程插曲。最先注册的[状态在前版本](lab/first_status.py)通过直接求导，却在 `opcheck` 的 `test_aot_dispatch_dynamic` 收到浮点结果不能写入长整数的异常。按错误类型去改消息精度很诱人。先把模型、图和库实现一起拿掉。

```python
import torch
def probe(seq):
    sm = 0
    for t in seq:
        sm += t.sum().abs()
    return sm
flag, y = torch.tensor(True), torch.ones(4,2)
assert probe([y,flag]).item() == 9
try:
    probe([flag,y])
except RuntimeError as exc:
    print(exc)
else:
    raise AssertionError("expected the diagnostic in this build")
```

对照[测试器构造标量损失的循环](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/aot_autograd.py#L116-L131)。布尔张量先求和，`sm` 首先成为整数张量。随后用 `+=` 原地加上浮点张量触发类型限制。把浮点结果放前，在外面恢复原来的接口顺序，[重跑结果](lab/README.md#data-repair-eager-json)四项通过。原失败与最小算例一起保留。这里只能解释该项检查为何随结果次序变化，梯度是否正确仍要靠前面的独立读行试题。第 14 章还会追踪编译出的反向真正使用哪些保存值。

<a id="s13-7-3"></a>

### 13.7.3　到昇腾这一站，先分清三道门

面对一份“图模式不支持最大值”的报告，给三个位置各立一个可以单独复查的证据点。

**第一道门在 Dynamo 回调。** `guarded` 整图时零次进入后端。在这里补一项 GE 转换规则，不能让 Python 走过未知的条件。

**第二道门在后端接收和改写的图。** 从配套 TorchAir 的 [get_npu_backend](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1072) 能看到默认分解、自定义分解和补丁如何合并。前端一个 `call_method` 可能会变成若干 ATen 重载。要找转换规则，先确定到达这里的具体重载。再读 [parse_node](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1761-L1787)，打开某些记录功能时有另一条检查及构造模拟节点的路径。[图输出处理](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1616-L1626)还会整理输出关系。只看一份可视化记录，尚不能保证每个节点都有真正的转换和实现。

**第三道门才是目标栈的编译、执行与交付。** 设备接受的类型和布局、生成的任务、状态读取、异步完成和数值都要在对应环境验证。若上一道门还有问题，可以先做更窄的实验。

![图 13-27　把探针画在它实际接入的位置。旁路试验只回答某个重载直接调用转换规则会发生什么](figures/doors.svg)

[离线探针](lab/air.py)随 `torch_npu 2.10.0.post7` 的安装版运行。先在 CPU 用 `make_fx` 得到候选的 ATen 程序，标量例使用符号模式，其余使用实值模式，把每份程序回放与原函数对齐。随后在内存里构造 GE 数据节点，按顺序单独调用所遇到的直接转换器，记录每次加入的操作，首个失败处停下。成功才接 `NetOutput`。所用编译器入口、分派文件和转换器共 26 个文件，[逐项定位](references.md)与[安装文件指纹、图边、错误](lab/README.md#data-air-json)可核对。这条旁路没有运行完整的后端分解和优化过程，也没有启动 NPU。

<a id="s13-7-4"></a>

### 13.7.4　沿失败处做减法，再决定是否报给算子组

|旁路的输入|已处理的调用数|操作记录数|第一处需要继续查的地方|
|---|---|---|---|
|只取最大值|1|4|已接输出|
|最大值再取标量|1|3|`_local_scalar_dense.default` 直接抛错|
|最大值与上界作张量比较|2|7|已接输出|
|固定行数求和|2|20|已接输出|
|仅合法性与安全编号|27|59|已接输出|
|再接 `cond`|27|59|在该入口未找到直接转换属性|
|改用 `where`|31|81|已接输出|
|固定容量桶|38|90|已接输出|
|自定义调用|0|3|未给这个教学操作提供转换|
|取非空行号|5|30|`nonzero.default` 直接抛错|

操作记录包含输入、常量和成功时的输出。两个 59 正好提醒我们，右端连完没有，比单数节点更重要。只求最大值走[对应规则](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/max.py#L11-L17)，有 `Data、Const、ReduceMax、NetOutput`。接上取数，失败落在[取标量重载](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_local_scalar_dense.py#L4-L7)。换成张量比较，又能接完。这三份输入足以退回“先给 max 写个加速核”的泛化结论。

![图 13-28　沿最大值的三个消费者核对最后一项。停止点恰好在新增的操作上，尚未走到设备执行](figures/converter.svg)

<details>
<summary>对照例题 · 检查直接转换后留下的最后一个操作</summary>

| 条件 | 结果与判断 |
|---|---|
| 试题 max\_only | 已处理 1 个调用，GE 记录 4 项。末项 NetOutput。 已接输出，仍待完整后端与设备核验。 |
| 试题 scalar | 已处理 1 个调用，GE 记录 3 项。末项 ReduceMax。 停在 aten.\_local\_scalar\_dense.default，NotImplementedError。 |

</details>

再读[该版 index_add 的转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L5-L62)。固定域这份记录里有 `Fill`、`BroadcastTo`、`TensorMove` 和 `InplaceIndexAdd`。这里能提一个值得继续查的 CANN 问题。若在完整图优化后仍保留中间搬运，其字节量、生命周期和在关键路径上的占比各是多少？去掉一份复制是否仍满足函数式接口对旧值和别名的要求？先用[图记录入口](https://www.hiascend.com/document/detail/zh/Pytorch/2600/modthirdparty/torchairuseguide/docs/zh/ascend_ir/features/basic/debug_save.md)对上实际下传的图，再拿设备任务与内存时间线核验。降低前的一项 `TensorMove` 不能直接记成一次硬件拷贝。

优先级现在变得具体。稳定拓扑优先试已校验的固定域。若真要设备内判定，先以能直接接完的选择路径作参照，核查完整后端是否有专门的条件路径。已有高质量实现且能提供注册、转换、反向和维护者时，才考虑封装。只因为外层图短就新增一个算子，会把待做的工作从编译器移到每一个需要支持它的后端。

<a id="s13-8"></a>

## 13.8　把校验放在哪一层，值得花多少钱

<a id="s13-8-1"></a>

### 13.8.1　先写出会让自己改主意的条件

现在要给小组排期。输入同事认为只验一次一定合算，编译器同事主张把一切收进图，另有人提出定制算子。先在白板上写下两个数。一次请求推进 $S$ 步，期间需要接纳 $V$ 版拓扑。固定网格 $V=1$，每步都换则 $V=S$。权且把代价分成几笔，暂不考虑并行重叠。

$$
T_{\rm host} \approx V H + S R + L,\qquad
T_{\rm graph} \approx S(G+B) + L.
$$

$H$ 是主机每版复制、验证和建立对象的代价。$R$ 是每步使用对象、归约和更新的代价。$G$ 是每步走图内校验、归约和更新的代价，$B$ 是交付前读取状态等额外代价。共同的收尾日志记作 $L$。式子只用来设计试验。把两边除以步数，比较的是 $(V/S)H$ 和 $G+B-R$。拓扑活多久，直接改变了前者。若 $G+B$ 连 $R$ 都不到，单靠多复用几步也救不了这条主机路径。

![图 13-29　画八格时间，标出哪几格该付建立费用。只改变换版次数，就可能改变每步分摊](figures/amortize.svg)

这里有个常见的不公平比较。把主机方案写成 Python 循环，图内方案交给代码生成，然后宣布校验应该一律下沉。我们加上向量主机实现，再让每步重验、只在入口检查和冗余检查使用相同归约。尽量只改变一件事。

|标签|完整请求中由谁校验|归约路径或要隔离的因素|
|---|---|---|
|`eager`|每版主机列表|立即执行，保留朴素参照|
|`plan`|每版主机列表|固定域编译，观察单换执行器的收益|
|`vector`|每版主机向量|同一个固定域执行器，提高对手水平|
|`recheck`|逐步主机列表|同一个执行器，刻意不复用|
|`redundant`|每版主机列表|内部又取最大值，允许分段|
|`cond`|图中判定|条件子图，返回状态|
|`where`|图中判定|两份候选值，返回状态|
|`bucket`|装桶后图中判定|容量为覆盖消息数的二次幂，含打包|
|`custom`|CPU 外部操作内列表|含注册边界和状态返回|

只在前五条里选最快的主机列表基线，和只在后四条里选节点最少的图，都会错过值得比较的实现。还缺哪些强对照？例如向量主机验证配立即执行、用原生 C++ 实现的输入检查、按整个推进段编译。这份实验能排除若干投入理由，不能证明已经找到全局最优。

<a id="s13-8-2"></a>

### 13.8.2　把秒表放到失败也能说清楚的地方

[测量程序](lab/measure.py)固定一个 aarch64 CPU 核，PyTorch 单线程。小例仍为三条消息、四个节点、两列且输入有间隙。大例为 256 个节点、765 条连续消息、八列，每个非空节点三条，一行空。换版时在两种拓扑间交替，空行从尾部移到头部再移回。版本号逐次增加，每次都按新到达的数据重新确认。若运行时能可信地辨认回到旧版，另可测试版本缓存。

把读入的张量和帧序列事先准备好。从请求进入 `rollout` 开始计时，包含第一版建立、每一步需要的检查和打包、执行、读取状态、更新以及最后一次读日志。每个新请求都重新持有自己的方案对象。停表后逐项核对整张末态和日志。没有把制造数据、安装软件、正确性参照、诊断器或设备传输混进来。这批计时用的是合法前向请求，未量异常恢复和训练。

每组保留各路径第一次进入的时间，再预热四轮。每轮打乱九条路径的先后，测 41 轮。换进程和随机种子重来。可打开[第一份](lab/README.md#data-clock-json)和[第二份](lab/README.md#data-clock-json)的 `first`、`order`、`us` 逐条复算。首次进入和独立进程冷启动要分开看。第一份小例单步先跑 `bucket`，记录约 4.65 秒。轮到 `plan` 首次调用约 622 毫秒，`vector` 约 308 微秒，`recheck` 约 104 微秒。这三者共用一份已包装的归约。第二进程先由 `recheck` 进入这份函数，轮到 `plan` 仅约 167 微秒。拿这些数直接算各自编译成本，结论会被调用顺序支配。

![图 13-30　先读第一次进入的顺序，另取稳态轮次作配对。共享编译对象会影响第一次进入](figures/order.svg)

对于只执行一次就退出的程序，秒级的首次进入已经足以使人暂缓复杂改写。若要算多少请求才能摊平，各方案需各起全新进程，分别控制磁盘缓存、初始化、编译和设备就绪条件。设额外冷成本为 $C$，每请求稳定节约 $d>0$，至少要有约 $C/d$ 次请求才可能持平。这里没有独立量到那个 $C$，因此不报一个虚假的回本次数。

<a id="s13-8-3"></a>

### 13.8.3　先看配对，再读排名

下表为第一进程每份完整请求的中位时间，单位微秒。八步列没有再除以八。为方便对照只列出四种情况，另两种和第二进程都在文中记录里。

|路径|小例一步|小例八步同版|大例八步同版|大例八步换八版|
|---|---|---|---|---|
|`eager`|51.14|184.36|400.64|1369.07|
|`plan`|65.12|279.77|425.76|1414.05|
|`vector`|120.28|359.83|385.40|811.01|
|`recheck`|65.34|408.61|1432.84|1409.49|
|`redundant`|86.60|408.52|558.05|1563.87|
|`cond`|63.04|346.84|426.61|433.10|
|`where`|52.79|298.39|379.62|387.79|
|`bucket`|87.15|516.70|607.20|622.17|
|`custom`|111.74|695.72|1797.28|1799.50|

第一问，究竟省在了哪里？固定大网格，`recheck` 与 `plan` 使用同一个执行器。先在同一轮相减，再取差值的中位数。这样保留了共同运行环境里的局部变化。两列中位数分开算再减，会把不一定在同一轮发生的两个值配到一起。

```python
import json, statistics
from pathlib import Path
for folder in ("first","second"):
    runs = json.loads(Path(f"lab/{folder}/clock.json").read_text())["runs"]
    for z in runs[4:]:
        for a,b in (("recheck","plan"), ("vector","where")):
            d = [x-y for x,y in zip(z["us"][a],z["us"][b])]
            print(folder,z["changing"],a,b,round(statistics.median(d),2),
                  sum(x < 0 for x in d))
```

同一版八步，少做七次建表和检查，`recheck−plan` 分别为 990.29、1002.53 微秒。换八版后两者本来就都得重建，分别为 −5.58、−1.85 微秒，第一份 41 轮有 24 轮为负。刚才约一毫秒的差距消失了。这项反事实比“少了多少图”更能支持复用验证结果的理由。它仍不能把复制、列表转换和校验本身各自占多少拆开。

![图 13-31　按相同轮次连起两个数再作差。大例中两种主机路径在换八版时重新靠近](figures/pairs.svg)

<details>
<summary>对照例题 · 从两列原始计时重算配对</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 第一次，对照 recheck − plan，每步换版 关，轮次 1 | 第 1 轮，1416.14 − 425.85 = 990.29 微秒。 41 个差的中位数为 990.29 微秒，0 轮为负。 |
| 进程 第二次，对照 recheck − plan，每步换版 关，轮次 1 | 第 1 轮，1422.48 − 450.65 = 971.83 微秒。 41 个差的中位数为 1002.53 微秒，0 轮为负。 |
| 进程 第一次，对照 vector − where，每步换版 关，轮次 1 | 第 1 轮，386.00 − 390.78 = -4.78 微秒。 41 个差的中位数为 1.49 微秒，16 轮为负。 |
| 进程 第一次，对照 recheck − plan，每步换版 开，轮次 1 | 第 1 轮，1415.89 − 1398.27 = 17.62 微秒。 41 个差的中位数为 -5.58 微秒，24 轮为负。 |
| 进程 第一次，对照 recheck − plan，每步换版 关，轮次 41 | 第 41 轮，1436.69 − 417.31 = 1019.38 微秒。 41 个差的中位数为 990.29 微秒，0 轮为负。 |

</details>

第二问，把主机对手加强以后呢？同一版八步，`vector−where` 两份分别为 1.49、11.48 微秒，前者有 16 轮是负值。第一份单看表格会算出 5.78 微秒，正好可以检验自己是否真的作了配对。换八版后两份差值为 421.06、427.29 微秒，82 个配对全是正值。此时图内检查值得进入下一轮。两次本机进程不能替代跨机器抽样，轮次也未假定统计独立。这里用符号数检查结论是否被少数轮支配。

<a id="s13-8-4"></a>

### 13.8.4　给工程组的排期意见

**小网格只在入口取一次值。** 保留可读的入口校验和立即执行作为基线。小例同版八步，直接换成编译归约两轮反而都多花约 95 微秒。若瓶颈还没进循环，暂缓改造它。下一项可以试增大编译区域，把状态更新一起纳入对照。

**大网格跨步复用。** 先解决谁持有版本，再把验证器写得足够好。向量路径和图内选择在此时靠得很近。若输入原本就在主机，用现成接口能满足吞吐与可靠性要求，保留版本校验有助于提供具体错误位置。没有足够理由立即维护新核。

**大网格每步变化。** 把张量判据与选择路径带到实际后端，比较整步设备时间、状态回读、所需临时存储和坏样本比例。若状态回读迫使每步等待，就把提交边界也列为待改位置。若消息长度变化不大，当前容量桶还需为 $1024-765=259$ 个空槽付费。只有实际版本抖动或重放受限时才优先试它。

![图 13-32　选择下一次试验。把输入驻留位置、每版步数和首个必须读状态的人都放回决策中](figures/decision.svg)

<details>
<summary>对照例题 · 练习 8 的预算推演</summary>

| 条件 | 结果与判断 |
|---|---|
| 24 步中的版本数 3 | 3 版，主机 1032 微秒，图内 1032 微秒。两者持平。 这是题设估算。 |
| 24 步中的版本数 24 | 24 版，主机 3552 微秒，图内 1032 微秒。图内少用 2520 微秒。 这是题设估算。 |

</details>

最后一张图最短的自定义路线在本机并没有带来时间优势。它封装的是主机逐项检查，结果可以否定“封装本身就有加速”的理由，无法否定一份尚未实现的专用设备算法。**评审时要让一个改法和能取代它的最强现有方案比，还要给出一个让收益消失的输入。** 刚才只换了网格寿命。下一次只换交付要求。

<a id="s13-9"></a>

## 13.9　带着故障单去看另一个系统

<a id="s13-9-1"></a>

### 13.9.1　让接手的人能推翻你的结论

[随书故障单](lab/README.md#data-ticket-json)可由[汇集程序](lab/ticket.py)从原件重建。试着只看 `trials.guarded`，不看我们给出的推荐。你可以读到版本、输入数值、步幅、偏移、四次请求次序和每项编译配置下后端的接单次数、区域调用次序、首个失败与输出对照。再查 `repairs`，才能知道一个改法是否也经过非法表和反向验证。位于不同机器上的同事至少能做以下三轮反驳。

**先反驳题目。** 只用[逐条参考程序](lab/sample.py)重建接收者域。若产品确认只要最小长度，`inferred` 少交尾空行的指控应撤回，仍需另处理空输入。若承诺完整状态，必须保留 `tail` 和 `one`，只跑 `last` 无法复查问题。

**再反驳归因。** 在新的进程里先运行不编译的函数，再接只记录后端，最后才换目标后端。保留失败前最后一个正确结果和第一条含自己文件名的栈。若新版本已经能把 `guarded` 整体交给后端，先保存新图，核对条件变成了约束、运行时分支，还是只对那份示例成立。旧版本的零次接单只能解释旧的失败。

**最后反驳收益。** 用同一张表分别驱动一版和八版请求，用相同提交条件比较。若新系统能在输入侧免费取得已验证的拓扑句柄，或者强制每步都要回到主机处理其他事件，原有计时代价要重估。诊断记录不参与这轮计时。

![图 13-33　给另一台机器留下三次停下来的机会。最先不同的那一栏，决定接下来要交换哪些原件](figures/ticket.svg)

接手人现在提出一个真正改变问题的事实。节点更新仍需要全表，可是训练采样只要收到过消息的点，最好连它们的原始行号一起返回。刚才那套固定域实现还能直接交差吗？

<a id="s13-9-2"></a>

### 13.9.2　从四行里取出两行，别拿值代替身份

对每个区间比较 `p[r+1]>p[r]`。条件成立表示至少有一条消息。这能在不读取浮点累加结果的情况下判定活跃性。先预测 `zero`，它和 `tail` 的消息目的完全一样，只把第三条消息改成第二条的相反数。

```python
from sample import batch
from front import compact, compressed_wrong
x,i,p = batch("zero")
ids,y = compact(x,i,p)
assert ids.tolist() == [0,2] and y[1].tolist() == [0.,0.]
assert compressed_wrong(x,i,p).tolist() == [0]
```

走错的实现把绝对值的行和交给 `nonzero`，节点 2 明明被访问两次，却消失了。若只交两行值而不交 `ids`，后续取坐标又会把第 1 个紧凑位置错认成原来的节点 1。**缩短一张表时要同时交代长度和每行的来处。**

![图 13-34　两个零向量分别来自相消和没有消息。沿区间而非数值着色，再写出紧凑位置到原编号的映射](figures/compact.svg)

<details>
<summary>对照例题 · 改变活跃行的定义</summary>

| 条件 | 结果与判断 |
|---|---|
| 样本 zero | 区间非空选得 \[0, 2\]。结果非零选得 \[0\]。 抵消使节点 2 消失。 |
| 样本 tail | 区间非空选得 \[0, 2\]。结果非零选得 \[0, 2\]。 这一次相同，试试 zero。 |

</details>

[紧凑版本](lab/front.py)仍在四次请求中只交一张完整 FX 图。展开 `compact` 的[生成包装](lab/README.md#data-lower-json)，`nonzero` 后取得新的大小 $u_0$，检查它落在 $[0,4]$。随后同时出现 $[4,2]$ 和 $[u_0,2]$ 两份分配。原来我们不知道最大编号，现在不知道布尔条件中有几个真值。给定 $N$ 只让上界变得明确。[PyTorch 对 nonzero 的说明](https://docs.pytorch.org/docs/2.10/generated/torch.nonzero.html)还指出 CUDA 输入会发生主机与设备同步。CPU 包装能显示这个依赖，但不能用它推断另一设备的同步次数。配套 TorchAir 的[直接转换入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/nonzero.py#L4-L7)在本次旁路试验中抛错，需要对照完整链路再确定改写位置。

<a id="s13-9-3"></a>

### 13.9.3　给求导框架换一份活跃点集

回到第 12 章里那种逐点求导的物理约束训练。把四个节点对应到坐标 $[-1,0,1,2]$。只在活跃点计算残差平方的**平均值**。使用很小的函数 $u(z)=a z^3+bz$，参数初值 $(0.5,2)$。残差取 $u''(z)+u(z)$。选它的理由是能独立算出编译前后都应该得到的答案，实际程序仍用两层 `torch.func.grad` 和 `vmap`。

在 $-1$ 与 $1$ 处，残差为 $-5.5$ 和 $5.5$，平均平方为 30.25。对参数 $a,b$ 的系数分别是 $(z^3+6z,z)$。两个点的贡献同号，平方求导的 2 又正好与平均时的 2 抵消，参数梯度为 $(77,11)$。若按四个节点求平均，得到一半的值，点上残差全对也没有用。若把 $-1$ 或 $1$ 误删一个，反而可能仍然得到正确的平均与梯度。**数值对照得带上实际选中的编号。**

再试 `last`，它多选中 $z=2$，新增残差 14，平均平方 $(30.25+30.25+196)/3=85.5$，梯度为 $(238,26)$。现在用[两条执行路径](lab/points.py)相互核对。

```python
import torch
from points import masked, gathered
from sample import batch
z = torch.tensor([-1.,0.,1.,2.])
for name in ("tail","last"):
    for fn in (masked,gathered):
        p = torch.tensor([.5,2.], requires_grad=True)
        ok,loss = fn(z,p,batch(name)[2])
        grad, = torch.autograd.grad(loss,p)
        print(name,fn.__name__,bool(ok),loss.item(),grad.tolist())
```

`masked` 对所有四个点求导，选出有效损失，除以活跃点数。`gathered` 先按行号压缩，再对紧凑点集求导。点函数彼此独立，坐标与中间量有限，因此允许补算一些没有贡献的点。若层里有跨点归一化、邻域相互作用或一个未选坐标会产生非有限导数，最后一道掩码未必能阻止污染。换模型时要重验这个前提。

![图 13-35　先算后选与先选后算。分母跟随活跃点数，求导变换实际收到的批长却不同](figures/points.svg)

<a id="s13-9-4"></a>

### 13.9.4　一个连分母保护都来不及用上的错误

空消息时，无点可用于这次训练。约定返回失败状态，调用者不提交训练步。两条程序都用 `count.clamp(min=1)` 保护分母，并另交真实的 `count>0`。在做除法之前，`gathered` 必须先对一个长度为零的批执行逐点变换。结果如何？

|路径|立即执行|计数后端|CPU Inductor|
|---|---|---|---|
|全长求导后掩码|拒收|拒收|拒收|
|压缩后两层求导|IndexError|RuntimeError|拒收|
|压缩后换成解析残差|拒收|拒收|拒收|
|压缩后补一个独立点再求导|拒收|拒收|拒收|

[第一次顺序试验](lab/README.md#data-points-json)里，第二行先在非空样本上成功。到空批，立即执行试图在长度为零的维度选第 0 项。计数后端已经接到一张图，在调用返回函数时出现与动态层栈有关的内部断言。这个错误发生的阶段与本章开头后端收不到图的错误不同。单看异常名还不能确定是哪个内部操作最先损坏了状态。

为排除上一次变换失败留下状态的可能，[复查脚本](lab/isolate.py)把压缩版及最后两项对照分散到九个新进程里，每次第一份就是空样本。[第二种顺序的原件](lab/README.md#data-empty-json)重现相同差异。单独保留动态压缩、把求导改成已知解析式，三路都可以处理。保留两层求导，额外接上一个有限的独立点 0，求导后切掉最后一项，分母仍用原数目，三路也都拒收空批并通过后续非空试题。

![图 13-36　从中间的失败试验分别撤掉两个条件。只靠这两次撤除，还不能把错误归结为某一行内部实现](figures/empty.svg)

<details>
<summary>对照例题 · 读九个全新进程的第一份样本</summary>

| 条件 | 结果与判断 |
|---|---|
| 点函数 压缩求导，执行方式 立即执行 | IndexError，该进程不再接收后续样本。 本进程共留下 1 份返回或异常。 |
| 点函数 解析残差，执行方式 立即执行 | 正常拒收空批。其后 tail 的参数梯度为 \[77, 11\]。 本进程共留下 5 份返回或异常。 |
| 点函数 压缩求导，执行方式 计数后端 | RuntimeError，该进程不再接收后续样本。 本进程共留下 1 份返回或异常。 |

</details>

可以向框架维护者提供一个更小的交集了。优先查空批进入逐点求导组合后的行为，连同两种顺序、后端是否接单、实际异常一起提交。不要把它扩大成“所有动态形状都不可用”，也不要因为某一路刚好能拒收就把它作为接口保证。若任务开销不大且满足点独立条件，先拿全长掩码交付。若压缩能省下大量工作，再量变换代价、额外点的影响及空批的实际频率。

一路追过来，最后仍在问最初那件事。谁先需要知道有几个点？若逐点变换能平安处理约定的容量，调度器在提交时才需要确切状态。若某一层连空批都无法接收，就得把这个决定前移，或重新约定它接到的输入。

<a id="s13-10"></a>

## 13.10　实验课　把三份申请改成一份可复查的决定

<a id="s13-10-1"></a>

### 13.10.1　独立交付的四张纸

按[实验手册](lab/README.md)准备环境。进入章节包的 `ch13`。选择一个还不存在的输出目录，先完成不用编译本地 C++ 的一轮。完整实验再换新目录。若只拿到读本，可在原件窗口直接查看两次实验留下的图和输入。

```bash
python lab/run.py trial

python lab/run.py full_trial --lower --timing
```

**第一张纸画输入。** 从 `tail` 出发，写出消息、起点、目的编号、偏移、步幅和三步结果。另造一个上界合法但归属错误的输入。只允许标注你能独立计算的答案。不要把某一条实现的输出当成共同标准。

**第二张纸画捕获。** 遮住[故障单](lab/README.md#data-ticket-json)的结果，依次预测四次请求的区域编号，再对照 `graphs` 和 `calls`。用恢复函数名、失配条件、相关源行和第一项后端输入支持自己的归因。将标量捕获和整图要求分两次单独调整。若实测不同，以自己的版本、第一处差异和最小重现为准。

**第三张纸画提交。** 从版本校验和图内判定各选一个实现。在 `past`、`wrong`、`empty`、`zero` 上分别标出第一个可能访问错误地址的位置、实际读取的编号、交回的状态、是否允许推进，以及有效时梯度应该去往哪几行。为新增的每一条图外操作写下谁支付这笔时间。

**第四张纸写决定。** 给出一份能让你改变意见的输入分布。用本机实测或随书原始轮次算成对差值。若建议昇腾后端投入，写清现在已走到哪一项转换、下一次必须取回哪份设备记录、观察到什么就撤回。把“能转”“能跑”“更快”“值得长期维护”各留一行，允许后几行空缺并写明原因。

<a id="s13-10-2"></a>

### 13.10.2　练习

**1　最大的节点在另一端。** 四个节点，边为 $3\to0,0\to2,1\to2$。分别从整张边表和目的端推断最小行数。删掉第一条边再比较。真实节点状态数不变。

**2　换一个栈值。** 依次把 `one,tail,one,last,tail` 送进刚重置的 `guarded`。沿用主表配置。若其他守卫均稳定，写出预计的图号序列、恢复处等值条件，以及能推翻这个预测的一条日志。

**3　知道长度等于五。** 同事说 `p` 已有长度守卫，所以可以直接把所有查表结果用于分段。构造两张长度都是 5、首尾正确的起点表，一张违反单调性，一张只违反与目的表的一致性。取目的序列 $[0,2,2]$。

**4　一条守卫是否够用。** 对整数编号只断言 `i.max()+1<=4`。试找两类它无法拒绝的错误。再解释为什么在空输入上追加这一断言还可能损害正确性。

**5　消失的中断。** 追踪记录中只有一张 FX 图。代码生成记录中有两次计算调用，中间是 `buf.item()`。能否分别推出单次设备发射、主机等待和一定要新增算子？给出进一步的检查位置。

**6　补位的梯度。** 容量 4，有效编号为 $[0,2,2]$，无效槽写着 −1。有人只把无效槽消息清零，保留原编号。另一个人只把编号限幅，保留填入的 777。各错在哪里？若把补位消息也视作可导变量，它应得到怎样的梯度？

**7　只看返回的零。** 输入合法但没有边、输入非法而返回零表，旧状态某个分量都是 8。对本章一次推进和物理约束训练，分别说明允许发生什么。

**8　把验证摊开。** 假设新的部署环境测得 $H=120$ 微秒，$R=28$ 微秒，$G+B=43$ 微秒，忽略共同收尾及重叠。二十四步的请求，在一版、三版、四版时各选什么？若有人只给出“每秒请求数”，还缺哪项分布？

**9　调换布尔状态。** 一份算子第一次注册时将布尔张量放前，实际梯度正确，注册测试里某项却报告类型转换失败。请给出三步复核办法。若交换输出以后检查通过，为什么仍要继续查反向？

**10　排队等一条转换。** 直接转换试验里，`predicate` 有 59 项，`cond` 也有 59 项。能否据此断言两图编译后成本一致？设计一个最小差分。若只剩直接转换报告，最稳妥的结论是什么？

**11　删掉零行。** `zero` 中到达节点 2 的两条消息相消。按行和非零选点，损失和参数梯度都可能恰好通过。给一个只改坐标的反例，使错误能从损失里看出来。

**12　迁移到变步长。** 一个求解器反复估计误差，误差超过阈值时重试，接受后才推进物理时间。有人把最大迭代步数写成固定值，并给拒收步的状态增量乘零。用本章的接口思路审查它，给出最小的验证轨迹与停止投入的条件。

<a id="s13-10-3"></a>

### 13.10.3　解答与复查

**1**　第一遍整表出现过编号 3，需要 4 行。目的端最高 2，只需要 3 行。删去第一条边后节点 3 不再出现，两种推法都得到 3。若还在维护四行状态，只有从外部传入完整目标域才同时满足两次委托。

**2**　前缀总为 0，按栈顶值 0、2、3 依次建立后缀 1、2、3。预计为 `0,1,0,2,0,1,0,3,0,2`。若看到 `capture_scalar_outputs` 已启用且中断落在条件跳转，恢复入口就可能不再携带那个具体整数。若有额外布局失配，也要重做预测。

**3**　$[0,2,1,3,3]$ 中从 2 退回 1。$[0,1,1,2,3]$ 合法地把最后一条放在节点 3 的区间里，但目的表说它属于 2。长度守卫对两者都没有意见。第二种若只查地址范围也会漏。

**4**　$[-1,2,2]$ 有负地址，$[0,2,3]$ 若配原始 `tail` 的起点表则归属不符。上界都能通过。对没有消息的合法输入，最大值操作本身缺少可归约的元素。应另定空集语义，或直接使用能处理空集合的逐槽检查与全称归约。

**5**　单图只能确认这次交给后端的区域。两次调用和依赖可以从包装程序得到。它们怎样映射到发射、结果是否已就绪还需设备时间线、主机读取栈和依赖关系。先查这个量是否本来就在输入元数据里，以及最后一次真正需要它的时刻。若可以直接传入，就没有理由先写新核。

**6**　值为零仍会送出一个非法地址。只做地址变换，777 会被算到节点 0。先将未选槽地址变为安全值，同时以活跃条件选择消息或零。对于没有被选择的那一项，输出不依赖它的原值，梯度为全零。若用其他归约，填充所需的单位元也要重新决定。

**7**　合法无边的推进仍然成功，分量变成 4。非法请求不得提交，分量保持 8。物理约束采样要求至少一个点，合法空网格也不能贡献这一次训练步，不应推进优化器。失败原因应分开记录，供调度器决定补样还是查错。

**8**　主机方案的三项时间为 $672+120=792$、$672+360=1032$、$672+480=1152$ 微秒，图内为 $24\times43=1032$ 微秒。一版主机占优，三版打平，四版图内占优。还需知道每份请求有几步、换几版，以及这些量与输入规模、驻留位置的联合分布。

**9**　先显式给 `grad_outputs`，手算读行结果。再把检查器按叶子构造损失的那几行独立运行，观察首个求和后的类型。最后调换输出并调整反向参数顺序，保持外部接口不变重跑。注册检查器的内部计算恢复可用，仍无法证明自己按正确编号传回了梯度，必须保留不同行权重和重复目的的试题。

**10**　前一条已接输出，后一条在条件操作处停止。先让同一份合法性计算单独返回状态和安全编号，再接条件子图，核对新加入操作与首个失败。旁路能报告该入口没找到相应直接转换。是否有其他分解、专门处理或不同版本实现，得沿完整后端另查。失败的前缀没有可比较的整图时间。

**11**　只把节点 2 的坐标从 1 改为 2。现在正确选择为 $-1,2$，残差分别是 $-5.5,14$，平均平方为 $113.125$。漏掉节点 2 则仍得 $30.25$。改变坐标可以使数值测试更有辨识度，直接核对原编号更便宜。

**12**　写下“拒绝、接受、拒绝、接受”的四次尝试。记录每次试探步长、误差、时间、状态、重试计数和终止标志。拒绝时需要保留提交前状态与物理时间，同时可能仍需缩短下一次步长。接受时用实际接受步长推进。补位尝试不能改已结束轨迹，超出容量又没有完成的请求必须有退出协议。逐项对照原始控制流，包括所有尝试都失败的情形。若重试极少、误差在主机本来就要读取，或固定上限制造的无效工作超过节省的等待，保留分段求解更适合。

<a id="s13-11"></a>

## 13.11　本章总括　把手指停在第一个等答案的人那里

合上日志，试着只画一条边。左端写“这个数从哪里来”，右端写“谁拿它作第一个决定”。

开头那张表少了一行。沿边往左找，节点表早就给出了四个身份，最大编号却只见过送达的消息。**问错了人，再顺利的编译也只能更忠实地交出三行。** 所以第一件事是让数据接口把调用者真正知道的量带进来。

第二位同事的图反复编译。沿边往右找，第一次要接住具体整数的是中断后的恢复函数。后面那个四行求和压根没有用它。等值条件换了，三份后缀仍然一字不差。修复可以发生在输入的版本寿命里，也可以发生在分支的表达方式里。要查的是第一次作决定时能得到的证据。

最后把这条边放回时间中。捕获时能先写 $u_0+1$，分配时要兑现。计算时能先交一份状态，提交前要兑现。校验能在一版网格上用许多次，换版时又要兑现。若只把那次读数移出了视野，或者把拒绝更新变成了更新一个零，原来的工程问题就还没有解决。

![图 13-37　从记忆中画一条取值到决定的边。拉远看一次作业经过它几次，拉近看谁在边上等待](figures/memory.svg)

现在把同一个问题带进训练。前向里出现一张重复索引，前向的用户只要一个损失值，真正拿它读行的却是反向。让反向自己再算一次，能否省下两次使用之间的存储？若把它提到前向，又会不会让一个本来只在求导时才会失败的输入提前失败？下一章把两端放进同一张图里，再决定从哪里切开。

**先找到第一个等答案的人。能早知道的，随输入交给他。必须晚知道的，让程序带着问题走到那里。最后回到整次作业，看这份等待到底少了几次。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch12/README.md) · [下一章](../ch14/README.md)
