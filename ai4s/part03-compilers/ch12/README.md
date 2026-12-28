# 第 12 章　AI4S 计算图的典型结构与编译挑战

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [篇首导读](../README.md) · [下一章](../ch13/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [12.1 从一份只有一次调用的报告开始](#s12-1)
- [12.2 写一个知道自己看见了什么的后端](#s12-2)
- [12.3 追到生成代码，找出还在搬运的那张表](#s12-3)
- [12.4 程序返回以后，还有一条看不见的边](#s12-4)
- [12.5 频域模型　库调用还在图里面吗](#s12-5)
- [12.6 物理约束训练　前向为何返回三项](#s12-6)
- [12.7 多步模拟　算过的值还需要留下来吗](#s12-7)
- [12.8 在昇腾侧再走一遍，哪一列必须等真机](#s12-8)
- [12.9 把改写意见写成一次可以重跑的评审](#s12-9)
- [12.10 实验课　交一张能复核的追踪表](#s12-10)
- [12.11 本章总括　当一个名字消失以后](#s12-11)

</details>

第二篇留下了一份编译报告。两步更新、一个末帧读数，还要交付它对初值和参数的梯度。把求力的过程写得更直接，输入程序从 82 项缩到 52 项。编译后，两边都只看见一次融合函数调用。两次独立重测，连哪边稍快也没能达成一致。

现在有人建议为反复出现的按行累加专门写一个设备算子。另一位同事却说，运行记录里已经找不到那几次 `index_add`，这个问题解决了。

![图 12-1　从左到右跟踪同一份请求。最后一格只有一次调用，能否据此划掉第一格中的重复下标？](figures/report.svg)

你要给这项投入写意见。先选一张可以判断**工作还在不在**的图，再补一项能判断**这项工作是否还让用户等待**的证据。本章会实际运行四类科学负载，从一行 Python 追到生成程序与执行记录。到最后，你应当能给出一个比“图上有几个点”更有用的答案。

<a id="s12-1"></a>

## 12.1　从一份只有一次调用的报告开始

<a id="s12-1-1"></a>

### 12.1.1　先改一个输入，逼程序交代它还在读什么

上一份请求只有三个数 $q=(2,3,-1)$。把每个数乘以参数 $a$，送给四个接收者。目的编号是 $[0,2,2]$，所以四行是 $(2a,0,2a,0)$。将四行各自平方再求和除以 2，得到标量能量。对输入求导取负，再乘步长 $1/3$ 加回各自的位置。这一段走两次，最后读位置 1。两个时刻的参数都取 1，梯度分开交付。

如果你从本章开始读，只需记住这件事。**第二个数和第三个数共同决定同一行的和。** 第一次更新前，两者之和为 2，第一次更新后二者各减少 $2/3$，剩下的和为 $2/3$。第二步各减少 $2/9$，所以位置 1 从 3 走到 $19/9$。

现在保持形状、数据类型、参数和三个初值不变。仅把最后一个目的编号从 2 改成 3。第二个数独占一行，它每次就只减去自身的三分之一。两步之后应该得到 $3\times(2/3)^2=4/3$。倘若那次融合调用根本不读目的编号，这两份答案不可能都交得出来。

![图 12-2　改动最后一条连接，位置 1 自己的去向没有变。为什么读它的结果，却能知道位置 2 被送到了哪里？](figures/reroute.svg)

<details>
<summary>对照例题 · 只改末项的去向</summary>

| 条件 | 结果与判断 |
|---|---|
| 把最后一项送给行 3 关 | 目的编号 \[0, 2, 2\]。读数 2.111111。 初值梯度 \[0.0000, 0.5556, -0.4444\]。 累计收到 1 张图。 |
| 把最后一项送给行 3 开 | 目的编号 \[0, 2, 3\]。读数 1.333333。 初值梯度 \[0.0000, 0.4444, 0.0000\]。 累计收到 1 张图。 |

</details>

[复现实验](lab/bridge.py)先用 `make_fx` 得到整段训练计算的 FX 程序，核对代码摘要与第二篇计时使用的那一份相同。FX 是 PyTorch 用节点、参数和返回关系表示程序的一套工具。这里连要求的导数也已经写进待编译的函数，后端一次调用要把它们一并算完。我们另开编译缓存，启用代码记录与 CPU 函数标记。这次要追工作去向，不拿加了探针的执行时间去改写原表。

```python
import json
from pathlib import Path
q = json.loads(Path("work/first/bridge.json").read_text())
assert len(q["graphs"]) == 1 and q["capture_count"] == [1, 1]
for data, out in zip(q["inputs"], q["outputs"]):
    (dx, dw), value = out["values"]
    print(data["values"][2], value, dw)
```

从[实际结果](lab/README.md#data-bridge-json)读到的数如下。表中按独立手算写成分数，程序在 CPU 上使用 FP32，按绝对误差 $10^{-6}$ 核对。

| 目的编号 | 末帧位置 1 | 两步各自的参数梯度 | 对三个初值的梯度 |
|---|---:|---|---|
| 0、2、2 | $19/9$ | $(-4/9,-4/9)$ | $(0,5/9,-4/9)$ |
| 0、2、3 | $4/3$ | $(-4/3,-4/3)$ | $(0,4/9,0)$ |

第一行的位置 1 对第三个初值有非零梯度。分开以后，最后一项变成零。在这组已运行的两次请求中，记录后端只收到一张输入图。只改编号就改变了结果以及依赖，**重编译次数也不能代替拓扑是否变化的检查**。

这个试验能反驳“程序已经不需要这张表”。它还不能证明到底做了几遍累加、有没有使用临时存储，更不能断定累加是慢的原因。我们继续换观察位置。

<a id="s12-1-2"></a>

### 12.1.2　把 82、15、9、1 分别写到什么位置

请在原始记录中打开 `programs[0]`。先读 `wrapper`，即后端用来准备输入输出并调用生成函数的包装程序。它检查三份实参的尺寸和步幅。其中 `arg2_1` 是长为 3 的表，传给编译后的 C++ 函数时却排到了第一位。再读 `kernels[0]`，第一个形参是 `const int64_t* in_ptr0`。从这里可以找到多处读取行号的指令。

对照[第二次记录](lab/README.md#data-bridge-json)核对下面四行。每换一行，都要把左边列的单位念一遍。

| 观察位置 | 数到的对象 | 这次的数值 |
|---|---|---:|
| Dynamo 交给后端的 FX 图 | 调用类节点 | 82 |
| Inductor 进入调度融合之前 | 顶层调度单元 | 15 |
| 调度融合及后续整理之后 | 顶层调度单元 | 9 |
| 运行包装 | 对生成的 C++ 函数的调用点 | 1 |

最后还要补一笔。我们在预热后对原请求另做一次 CPU 活动采集，确实记录到这个生成函数进入一次。一个调用点恰好在本次执行一次，来自两份可以相互检查的记录。同一个调用点也完全可能处在一个循环里，运行许多次。

![图 12-3　沿实参走，先从长为 3 的向量找到包装里的第三个参数，再跟到 C++ 的第一个形参。行号的位置变了，依赖没有消失。](figures/argument.svg)

如果用文本搜索这份 C++，还能数到 9 个 `for(`。它与上表的第三行恰好相同。不要建立这种对应关系。一份调度工作可以产生嵌套循环，也可能被向量化、展开，或者转交外部函数。稍后有一份更小的反例，两个调度单元对应三个循环头，最后仍在一个 C++ 函数里执行。

这里的 `inference` 标签也值得留意。它描述这份已经把梯度显式算出来的程序在这次编译边界上，没有再要求编译器为输入生成另一份反向。它并不告诉你应用是在训练还是推理。换一份程序，只把损失交给编译器，稍后才调用反向，我们会拿到两份后端程序。

<a id="s12-1-3"></a>

### 12.1.3　给每张图找一位可以问责的人

读者熟悉的 Transformer 推理已经有这种问题。函数写成一行注意力，下面可以由不同内核服务。换到科学负载，又多了几种容易误认的边界。图消息的目的编号在执行时才决定地址。频域模型会把一段工作交给变换库。物理约束训练在用户眼里的前向中就包含输入求导。多步模拟还可能在得到一个数之后才决定是否再走一步。

我们先给四种表示分工。

**程序依赖。** 谁先读旧表，谁能改写，哪些返回值真正交给用户。这里连一次被覆盖的旧读取也不能漏掉。它可以画在纸上。

**框架操作图。** 编译前端从程序中抓到了哪些计算，哪些重新回到了 Python，求导变换又增加了什么。这里常见 FX 这一种载体，但用同一种载体写下的两张图也可能来自不同阶段。

**后端计划。** 哪些值需要存成表，哪些可以在读取的位置现算，什么地方交给外部实现。调度记录和生成包装可以回答这一层的问题。它们描述准备怎样执行。

**一次运行。** 给定输入，程序实际走了哪条分支，主机发出了什么，设备完成了什么，调用者又等到了哪一步。第 3 章中，编号 109 的归约区间包含编号 114 的操作，后者又包含编号 116 的子调用。把三者相加会重复计费。同样，一个静态图的节点列表也算不出它们的时间关系。

![图 12-4　左侧每换一层，就会失去一种信息。右侧列出需要从另一份材料中找回的东西。](figures/layers.svg)

后面的实验都保留三处交接记录。第一处是前端把程序交给后端，第二处是后端写下调度和调用，第三处是一次真实执行。程序本来的交付要求始终放在旁边，用于判断三者有没有在做同一件事。

<a id="s12-1-4"></a>

### 12.1.4　把原来的任务缩到四条边

为让读者能把每次读取和每个生成地址对齐，接下来先去掉高阶求导，只留一份网格更新。看 [MeshGraphNets 的任务](https://arxiv.org/abs/2010.03409)，再看 NVIDIA PhysicsNeMo 的一个[两端取数入口](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L145-L151)和一个[按接收者归约入口](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/gnn_layers/utils.py#L290-L304)。前者沿两份编号取源和目标特征，后者用目标编号收集边贡献。为了隔离这段依赖，这里把实际模型中更丰富的边函数缩成一个带权差值。后面的数字只属于这份标本。

底表沿用第 6 章的五个位置，每行有两个通道。接收者仍然是 2、2、3、3，这一次要自己计算消息。

```python
from fields import mesh_args, mesh
x, src, dst, w = mesh_args()
state, message = mesh(x, src, dst, w, keep=True)
assert x.tolist() == [[1, 2], [3, 4], [10, 20], [7, 11], [8, 9]]
assert src.tolist() == [0, 1, 2, 4]
assert dst.tolist() == [2, 2, 3, 3]
assert w.flatten().tolist() == [1, 2, -1, 0]
assert state[2].tolist() == [-13, -30]
```

每条消息等于发送行减接收行，再把这一条边自己的权重乘到两个通道上。最后保留旧值，将所有消息加到一张新的状态表。

| 边号 | 发送 → 接收 | 两端差值 | 权重 | 消息 |
|---:|---|---|---:|---|
| 0 | 0 → 2 | $(−9,−18)$ | 1 | $(−9,−18)$ |
| 1 | 1 → 2 | $(−7,−16)$ | 2 | $(−14,−32)$ |
| 2 | 2 → 3 | $(3,9)$ | −1 | $(−3,−9)$ |
| 3 | 4 → 3 | $(1,−2)$ | 0 | $(0,0)$ |

位置 2 的新值是 $(10,20)+(-9,-18)+(-14,-32)=(-13,-30)$。位置 3 的新值是 $(7,11)+(-3,-9)=(4,2)$。请特别标出第三条消息的发送者。它读的是位置 2 的**旧**值。若按边顺序将新值直接写回输入，第二条边已经读到第一次更新后的接收值，第三条边的发送值也会被污染。所有下标都合法，时序却已经变了。

![图 12-5　位置 2 同时是前两条边的接收者和第三条边的发送者。请标出三处对位置 2 的读取。哪一次提前覆盖会使下一条边读错？](figures/mesh.svg)

<details>
<summary>对照例题 · 让四条边按顺序到达</summary>

| 条件 | 结果与判断 |
|---|---|
| 已交消息 2，直接覆盖旧表，再从更新后的值取数 关 | 已交 2 条。最近的消息 \[-14, -32\]。 行 2 \[-13, -30\] · 行 3 \[7, 11\]。 |
| 已交消息 4，直接覆盖旧表，再从更新后的值取数 关 | 已交 4 条。最近的消息 \[0, 0\]。 行 2 \[-13, -30\] · 行 3 \[4, 2\]。 |
| 已交消息 2，直接覆盖旧表，再从更新后的值取数 开 | 已交 2 条。最近的消息 \[4, 4\]。 行 2 \[5, 6\] · 行 3 \[7, 11\]。这一路线已改变后续读到的输入。 |

</details>

从一份时间线上缩到这样一张表，前端、后端和运行时要回答的问题已经可以逐个落到具体的行上。下面我们跟着位置 2 的两个通道，看第一次改名发生在哪里。

<a id="s12-2"></a>

## 12.2　写一个知道自己看见了什么的后端

<a id="s12-2-1"></a>

### 12.2.1　先给同名操作找回身份

请打开 [fields.py](lab/fields.py) 中的 `mesh`。先不要开编译，拿一张纸列出哪些值必须等谁先交出来。为方便逐项核对，下面保留程序的变量名，省去可选分支。

```python
from fields import mesh_args
x, src, dst, weight = mesh_args()
send = x.index_select(0, src)
receive = x.index_select(0, dst)
difference = send - receive
message = difference * weight
state = x.index_add(0, dst, message)
assert message[1].tolist() == [-14, -32]
assert state[3].tolist() == [4, 2]
```

先写一条规则。若乙使用甲的结果，就从甲画箭头到乙。两个取数操作都读 `x`，但没有一方必须读取对方的结果。在这里它们可以相互交换顺序。减法就不同，在两个值都可用以前，不能把两个通道的差交给乘法。还要注意两份不显眼的输入。`state` 需要原始底表 `x`，需要 `dst` 指定写入位置。它们并没有因为先前被读过一次就退出任务。

![图 12-6　从 state 倒着查三位生产者，再沿 message 往前找。若删除底部较长的两条箭头，程序会丢失哪两项信息？](figures/dag.svg)

这样的图称为有向无环图。沿依赖方向走，不能再走回原来的值。本例里每个名字只产生一次，输出是新表。哪怕位置 2 同时收发消息，旧的 `x[2]` 和新的 `state[2]` 也是两份不同的值。因此数据所描述的空间网络即使有环，这一次更新仍可写成无环的计算依赖。若软件还会改写输入，单靠生产者与使用者的数值关系就可能少画一条约束。我们将在 12.4 节亲自遇到。

这里有两个 `index_select`。它们的输入尺寸同为 $[5,2]$ 和 $[4]$，返回同为 $[4,2]$。若给你一张按操作名汇总的表，只看见一行 `index_select`、次数 2，你能知道哪个在重复读位置 2 吗？

[记录器](lab/recorder.py)把 `TorchDispatchMode` 放在立即执行的程序外侧，在张量操作经过时保留重载名、返回布局和最近的用户程序位置。另做一次同输入的 profiler 采集，保留事件与父项。两次都保持 `x` 不变，不在被编译函数内添加打印。再对照稍后从前端得到的 FX 节点，得出下表。

| 源码位置 | 立即执行见到的重载 | 前端节点名 | 还要看哪个输入 |
|---|---|---|---|
| `fields.py` 第 34 行 | `aten.index_select.default` | `send` | `src` |
| 第 35 行 | `aten.index_select.default` | `receive` | `dst` |
| 第 36 行 | `aten.sub.Tensor` | `difference` | 左右操作数的顺序 |
| 第 38 行 | `aten.mul.Tensor` | `message` | 边权与通道的对应 |
| 第 39 行 | `aten.index_add.default` | `state` | 底表、目的编号与消息 |

重复读取位置 2 的是第 35 行。第 34 行也读位置 2，但只把它作为一条边的起点。若打算把取数结果按位置复用，连操作名字和形状都对齐了，仍要区分这两种身份。表里的行号随随书版本固定，迁移到别的实现要看调用栈和实参。

<a id="s12-2-2"></a>

### 12.2.2　一行调用，为什么会有四个容易重复计费的名字

再查[同一输入的 CPU 事件](lab/README.md#data-capture-json) `mesh.events` 的末尾。在 `aten::index_add` 下面，有 `aten::copy_`、`aten::as_strided` 和 `aten::scatter_add_`。后者还有自己的子项。这一层看到了原先的五行程序没有直接写出的工作。

第一份复制保住非零底表。接下来一个小细节把第 6 章的分派与这一章的图连接起来。沿 [CPU 实现的入口条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1189-L1197) 查，维度是 0、倍率为 1、目的编号为 int64，当前类型也在这条分支允许的范围。再看[大小匹配后的处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1203-L1226)，程序可以把目的编号变成一份步幅为 $(1,0)$ 的二维视图，供 `scatter_add_` 取用。

比如第 0 条消息有两个通道，分别是 −9 和 −18。两个通道都要加到位置 2。沿通道轴再读一次编号，仍应取同一个 2。把四个编号复制成八个整数可以表达这个关系，将第二维的步幅设为 0 也能表达。后者使第 $e$ 条边第 $c$ 通道的编号地址只增加 $e\times1+c\times0$ 个元素。这里的子操作实际收到 $[4,2]$ 的索引，单凭这个尺寸不能给内存账再加八个整数。

![图 12-7　左边是分派观察到的一次调用，中间是嵌套事件，右边是编号视图。事件增多、视图变大，各自能证明哪些工作？](figures/nested.svg)

有了这份对照，再看编译后的记录里没有 `scatter_add_`，就不会马上下结论说“重复写入解决了”。我们只知道原先那条 CPU 内部调用路径没有以同样的名字出现。下一步得把源码交给捕获前端。

<a id="s12-2-3"></a>

### 12.2.3　后端回调里不能数请求

在 [`torch.compile`](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html) 的语境中，Dynamo 接手 Python 执行，把能够捕获的区域表达成图，再交给一个后端处理。第 6 章说的后端可以指 Dispatcher 按设备等条件选中的实现。这里说的是一个接收图、返回可调用程序的接口。一个程序里可以同时经过这两次选择。

从[约定的函数类型](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/registry.py#L74-L96)读，后端需要接收 `gm` 和一组示例输入。`gm` 是 [`GraphModule`](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/graph_module.py#L459-L482)，带着图以及由它产生的执行方法。先给后端最少的职责。把可读代码存下来，随后直接使用 `gm.forward`。为了能数清执行次数，再在它外面包一层调用记录。

```python
import torch
from fields import mesh, mesh_args
graphs, used = [], []
def backend(gm, examples):
    index = len(graphs)
    graphs.append(gm.code)
    def run(*args):
        used.append(index)
        return gm.forward(*args)
    return run

torch._dynamo.reset()
compiled = torch.compile(mesh, backend=backend,
                         fullgraph=True, dynamic=False)
x, i, j, w = mesh_args()
a = compiled(x, i, j, w)
j2 = j.clone()
j2[1] = 4
b = compiled(x, i, j2, w)
assert len(graphs) == 1 and used == [0, 0]
assert a[2].tolist() == [-13, -30]
assert b[2].tolist() == [1, 2]
```

这里第二条边现在从位置 1 到位置 4。它离开了接收行 2，所以该行只剩原值与第一条消息的和。程序给出 $(1,2)$，而后端函数没有被第二次调用。若把计数器放在 `graphs.append` 那一行，你会报告“只有一次请求”。

从 [`OutputGraph._call_user_compiler`](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/output_graph.py#L2379-L2414) 往下看，前端先收集占位输入并统计节点，再调用 `compiler_fn(gm, example_inputs)`，检查返回物可以被调用。后续输入适合继续使用现成程序时，调用的是已经得到的那个对象。**发生一次捕获、调用后端一次、执行一次与一次业务交付，是四个可以分别计数的事件。**

![图 12-8　用两个计数器夹住同一份程序。换目的编号以后，哪个计数器还会增加？](figures/callback.svg)

现在你有了一份能运行的后端。它可以帮你问“前端交给我什么”，但没有把图变成新的 C++ 计算。若直接把这条路线的时间贴上“Inductor 编译耗时”的标签，已经测错对象。

<a id="s12-2-4"></a>

### 12.2.4　让记录既能看懂，也能重放

把 `gm.code` 打印出来能帮助定向，单靠代码还不能复原试验。我们在 [`Observe`](lab/recorder.py) 中进一步保留每个节点的种类、目标、输入、使用者、示例元数据和用户调用栈。查看[节点接口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/node.py#L466-L488)与[图的创建入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/graph.py#L1360-L1396)，留意节点名字与目标的区别。两个不同名字可以指向同一个方法。一个占位输入也可能有多个使用者。

```python
from fields import mesh_args, mesh
from recorder import captured
r = captured(mesh, [mesh_args()])
g = r["graphs"][0]
calls = [n for n in g["nodes"] if n["op"].startswith("call_")]
assert [n["target"] for n in calls] == [
    "index_select", "index_select", "sub", "mul", "index_add"]
assert calls[0]["inputs"][1] != calls[1]["inputs"][1]
assert calls[1]["inputs"][1] == calls[4]["inputs"][1]
```

最后一项断言比节点名字更有用。它找到一张既决定第二次读取、又决定最后一次写入的表。请你试着把图的五个计算节点全部改名，仍能沿这份依赖把两件事配对。反过来，有些操作可能把同一份输入用两次，`all_input_nodes` 和 `users` 给出的是相邻节点，不能替代原始实参里的顺序和重复次数。实参位置还要和代码、`args` 及 `kwargs` 一起读。

为复核实际输入，完整实验在区域外保存合成数据、形状、步幅、偏移、类型、设备以及输出摘要。实数结果也留了一份，便于读者定位错误。后端回调里的 `examples` 可能含有表示尺寸的符号整数，也可能只有代表张量元数据的对象。不要在这里对每个项都调用 `.tolist()`，更不要为了记一次日志就把设备数据读回主机。这里把数据复制到记录里的位置刻意放在计时以外。

<a id="s12-2-5"></a>

### 12.2.5　只改边数，和只改存法

现在试两组输入。第一组允许动态尺寸，节点表保持 $[5,2]$，边数依次为 4、6、7。第二组显式指定静态捕获，边数始终为 4，节点表从紧排变成在两列之间留出空隙。请分别预测哪些量改变了。

[原件中的 `symbolic`](lab/README.md#data-capture-json) 出现三份 `SymInt`。我们沿 `send` 的返回尺寸读到 `[s28,s27]`，正是边数与通道数。三个请求都进入图 0，分别计算出与独立逐边参照相符的结果。运行中使用的仍然是具体的 4、6、7。符号只是表达这个程序可继续接收怎样的尺寸关系，符号名本身没有跨进程的业务含义。

第二组中，节点表的形状与数值完全相同。底层从每行两个紧排元素改成每行五个位置，实际读取第 1、3 两处。步幅从 $(2,1)$ 变成 $(5,2)$，偏移从 0 变成 1。两次执行分别进入图 0 和图 1，代码中的五个计算目标仍一样。

![图 12-9　上面三次改变边数，下面两次改变布局。按图号与实际输入配对，不要把符号名当成具体长度。](figures/shapes.svg)

<details>
<summary>对照例题 · 捕获与执行分别数</summary>

| 条件 | 结果与判断 |
|---|---|
| 输入序列 动态边数 | 收到 1 份图。 第 1 次，边数 4，底表步幅 \[2, 1\] → 图 0 · 第 2 次，边数 6，底表步幅 \[2, 1\] → 图 0 · 第 3 次，边数 7，底表步幅 \[2, 1\] → 图 0 |
| 输入序列 相同数值换布局 | 收到 2 份图。 第 1 次，边数 4，底表步幅 \[2, 1\] → 图 0 · 第 2 次，边数 4，底表步幅 \[5, 2\] → 图 1 |

</details>

第二组试验只证明这种输入变化和两次捕获同时出现。步幅与偏移在同一次试验中一起改变，尚未隔离是哪一条检查触发了新的捕获。要追到具体的守卫条件和缓存选择，我们会在第 13、15 章继续。此处先保留一个重要教训。仅凭张量形状无法为一张图确定复用范围，看到形状不同也不能断言必定要重新编译。

现在我们能把每次请求送进了哪一份程序记录下来。把 `gm.forward` 换成真正的编译后端，去看哪些东西在下一次交接中不再出现。

<a id="s12-3"></a>

## 12.3　追到生成代码，找出还在搬运的那张表

<a id="s12-3-1"></a>

### 12.3.1　把刚才的后端接到 Inductor

上一节只在 `gm.forward` 外面安放计数器。下一步保持同样的交接点，把 `gm` 和后端收到的示例输入原样交给真实编译器，记录它返回的程序又被调用了几次。这个改动为什么适合做对照？因为现在两边都经历捕获，下一层的回答却不同。一条告诉我们怎样解释这张图就能交出结果，另一条还告诉我们后端究竟选择了什么执行办法。

```python
from torch._dynamo.backends.registry import lookup_backend
from recorder import Observe
record_only = Observe()
record_and_lower = Observe(lookup_backend("inductor"))
assert record_only.real is None and callable(record_and_lower.real)
```

[`lookup_backend`](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/registry.py#L119-L142) 找到注册的编译入口。[这个版本的 Inductor 后端](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/inductor.py#L19-L31)把工作交给 `compile_fx`。沿调用继续看，[它准备前向、反向、推理编译器与分解和分区规则](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2803-L2821)。即使只编译前向，送给代码生成阶段的操作也可能已经换了模样。

完整试验在 [lower.py](lab/lower.py) 中。为每个程序建立自己的调试目录，在新的进程组中隔离编译缓存。打开记录开关和 CPU 函数的 profiler 标记。先运行一次以完成需要的编译，再独立核对数值，最后另做一次有 profiler 的执行。不要把编译过程中为了推导形状或寻找实现所做的工作混进最后那次调用。

这里有几件便于复查的材料。作者将关键部分放入[首轮网格记录](lab/README.md#data-mesh-json) `implicit.programs[0]`。另保留[第二轮](lab/README.md#data-mesh-json)以便复核。自己运行时从各自的调试目录还能拿到原始文件。

| 字段 | 取自何处 | 适合回答的问题 |
|---|---|---|
| `fx` 与 `transformed` | `fx_graph_readable.py` 与 `fx_graph_transformed.py` | 计算到这里变成哪些重载 |
| `pre` 与 `post` | `ir_pre_fusion.txt` 与 `ir_post_fusion.txt` | 哪些迭代、读写依赖和分组进入调度 |
| `wrapper` | `output_code.py` 的调用部分 | 准备哪些缓冲，按什么实参调用 |
| `kernels` | 同一文件里的生成 C++ | 哪些地址真的出现在计算体里 |
| `events` | 另一次运行的 CPU 采集 | 本次实际进入了哪些记录范围 |

前四项是编译产物，最后一项放在请求下，与 `programs` 并列。具体文件可从[调试输出的写入处](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/debug.py#L581-L598)与[复制生成代码的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/debug.py#L626-L628)查到。[官方调试案例](https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html)还展示了如何将这些材料配合起来定位 CPU 代码生成问题。

![图 12-10　从同一回调分出两次实验。下面一条路还要单独运行后端交回的程序，才有最后一列证据。](figures/handoff.svg)

<a id="s12-3-2"></a>

### 12.3.2　先辨认改名，再判断有没有消掉

回到自己的五个计算节点。第一条消息要从位置 0 读一行，从位置 2 再读一行，作差，乘权重，然后写到位置 2。在这份程序里，乘减仍很容易认，前面的取数和最后的累加却已经改了名。

```text
index   = aten.index.Tensor(arg0_1, [arg1_1])
index_1 = aten.index.Tensor(arg0_1, [arg2_1])
sub     = aten.sub.Tensor(index, index_1)
mul     = aten.mul.Tensor(sub, arg3_1)
out     = aten.index_put.default(arg0_1, [arg2_1], mul, True)
```

这里略去命名空间前缀和释放局部引用的语句。请先盯住两张编号表。`arg1_1` 只给第一次取数使用。`arg2_1` 同时出现在第二次取数与最后写入。再回到 [`index_select` 的分解](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_refs/__init__.py#L4298-L4314)，它用需要的维度和下标构造索引。到这一步已经可以给两次 `index` 恢复发送端和接收端的身份。

真正需要担心的是最后一个布尔值。`index_put` 在有些请求里可以表达向指定位置写入一个新值。我们这里有两条边同时贡献给位置 2。要是把 `True` 丢掉，原来那份 10 和两份贡献就没有按求和合并的保证。

查[Inductor 对 `index_add` 的分解选择](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L215-L231)。当前 FP32 条件下，可以进入[通用的 `_index_add`](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_decomp/decompositions.py#L2825-L2862)，把累加请求明确传成 `accumulate=True`。原实现也保留了其他类型的选择条件，例如这里对 BF16 有单独判断。因此“本次走到 `index_put`”比“`index_add` 一定会被改写”更准确。

再走一层。[函数式 `index_put` 的降低](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3903-L3907)把 `clone(x)` 作为更新对象。对照[几种回退条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4000-L4019)和[归约形成的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4055-L4069)，这次迭代要从消息读值，输出地址由下标函数算出，累加方式在中间表示里标为 `atomic_add`。

![图 12-11　上下按来源对齐。圈住同一张目的表，再圈住 True 和后面的累加模式。若只查名字，最后一步看起来已经消失了。](figures/rename.svg)

读到这里先收住一个推断。中间表示写着 `atomic_add`，说明这份调度需要处理潜在的同址累加。它不能告诉你最终机器代码一定执行了多少条原子指令。我们用的是单线程 CPU，实际生成的内层会读出原值、相加并写回。并行设备上怎样解决同址冲突，需要看相应平台的实现和实测。

<a id="s12-3-3"></a>

### 12.3.3　读懂两个调度单元的先后关系

Inductor 不必为每个中间名字都建立永久表。[开发者对中间表示的介绍](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)给了一条很实用的读法。面对一个中间值，先问给定某个输出位置，能不能在需要的地方把它计算出来。若下一项每次只需要这一处值，又没有别的读者要求整张表，就有机会把原来的生产过程直接安排到读取处。

查 [Scheduler 初始化](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2757-L2778)和[融合前的准备](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2823-L2857)。它先根据读写关系整理依赖，按先后约束排序，处理无用项，才记录这份融合前表示。**“融合以前”已经晚于很多变换。** 所以五个框架节点到了 `pre` 里只数到两项，不能把前三项的消失全部记在接下来的调度融合上。

看第一项 `op0`。迭代范围为 10，按相同的线性偏移从 `arg0_1` 读、往 `buf0` 写。十个数正是原表的五行两列。第二项 `op1` 的范围是 $[4,2]$，按边和通道产生贡献。它已经可以读取两份整数编号，一份节点表以及一份边权。它对 `buf0` 有一项尚待满足的依赖。

```text
op0.writes = [MemoryDep('buf0', c0, {c0: 10})]
op1.unmet_dependencies = [StarDep(name='buf0', mode='atomic_add')]
op1.writes = [MemoryDep('buf1', c1 + 2*tmp0, {c0: 4, c1: 2}, atomic_add)]
buf1.mutations = ['buf0']
```

按行号而非边号写目标，哪几个位置会碰到一起要等实际编号才知道。此处的 `StarDep` 使我们不能只按“第几次迭代”将初始化与后续更新一一配对。`buf1` 这次标记的是对 `buf0` 的更新关系。它们有两个名字，还要查包装程序，才能判定有没有两份分配。

![图 12-12　先把十个旧数准备好，再按八个贡献位置更新。两条边都去位置 2 的第 0 通道，写地址相同。](figures/schedule.svg)

[进入融合](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3552-L3584)之后还会整理分组与存活关系，最后在[这个位置记录融合后表示](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2942-L2951)。这次 `pre` 和 `post` 都有两个顶层单元。我们的读者此时往往会猜，将会执行两个 C++ 调用。到包装程序一看，只有一处。

<a id="s12-3-4"></a>

### 12.3.4　为什么两个单元还会放进一个函数

按[调度器的代码生成入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L6016-L6024)继续向下。CPU 代码生成器可以把[依次生成的循环写进同一组](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5495-L5511)，到[提交这组代码时](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5451-L5469)才定义函数，并向包装中写入调用。因此同时成立的情况是，底表初始化与按边回写有先后约束，调度清单仍然分两项，两段循环却可以在一次函数调用里有序完成。

沿 `implicit.programs[0].wrapper` 看，显式的新建底表只有 `empty_strided_cpu((5, 2), (2, 1), torch.float32)` 这一项。随后的一行可以缩写为

```text
generated(arg0_1, arg2_1, arg1_1, arg3_1, buf0)
```

现在先做一个小练习。C++ 版本里 `in_ptr1` 和 `in_ptr2` 两个形参都是 int64 指针。哪一个决定写地址？前面已经给出了完整的证据，不必猜名称。

沿位置对齐，`in_ptr0` 是原节点表，`in_ptr1` 接的是 `arg2_1`，所以它才是目的编号。`in_ptr2` 接发送编号。`in_ptr3` 是边权。程序中有三个循环头。第一个处理 10 个旧值，其余两个分别遍历 4 条边和 2 个通道。向量化后循环的步长和尾部处理可能改变，数循环头不能当作数实际执行的标量指令。

![图 12-13　指针按包装的实参次序排列。把一条边的两次读和一次写分别接回同一条图上的三个位置。](figures/pointers.svg)

取边 1 的第 0 个通道来查。输入按行紧排，位置 1 的元素偏移为 $1\times2+0=2$，读到 3。位置 2 的偏移为 4，读到 10。差值 −7 乘权重 2 得 −14。输出写到偏移 4。此处初始化时为 10，边 0 贡献 −9 后是 1，再加 −14 得 −13。若把发送与接收的指针按名字猜反，写去的位置都变了。

真实 C++ 中，向量加载的两份输入经 `tmp16 - tmp17` 得到 `tmp18`，与权重扩出的 `tmp20` 相乘得 `tmp21`，最后与输出中已有数据相加再存回。可以在[生成体](lab/README.md#data-mesh-json)搜索 `tmp21`，向上查它从哪来，向下查到底存到了谁的地址。再改用 `gaps` 的带间隔输入。两个通道的数值没变，读取却要尊重步幅 $(5,2)$，不能再用连续的两个数替代它们。

最后对齐 `events`。我们的构建显式开启了 `cpp.enable_kernel_profile`。从[写入标记的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5534-L5549)能找到函数内部的命名依据。预热后出现一个 `graph_` 开头的融合计算范围，父项为编译程序调用。若你在未开启这一选项的环境里找不到该标记，应该先检查采集设置。

<a id="s12-3-5"></a>

### 12.3.5　少一个节点，能不能少做点工作

第一份改动很小。边权原为 $[4,1]$。一份程序先将它显式扩到 $[4,2]$，另一份让乘法自己按广播规则读取。前者在立即执行记录里多了一次 `aten.expand.default`。它的返回步幅为 $(1,0)$，每行两个位置都读原来这条边的那一个数。

沿[广播的降低接口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L1119-L1144)找，普通路径可以返回一个表示扩展的视图。对这份输入，每个通道计算时读边权只需要下标 $e$。后端能把这条寻址规则并在乘法里，不必先复制一张两列的表。

先查实际留下的证据，再给这份解释签字。

```python
import json
from pathlib import Path
cases = json.loads(Path("work/first/mesh.json").read_text())
a = cases["implicit"]["programs"][0]
b = cases["explicit"]["programs"][0]
assert "aten.expand.default" in b["transformed"]
assert "aten.expand.default" not in a["transformed"]
assert a["post"] == b["post"]
assert len(a["kernels"]) == 1
assert a["math_sha"] == b["math_sha"]
```

[记录程序](lab/lower.py)在生成的 C++ 函数里仅去掉写着 profiler 标记名的那一行，其余字符逐一参加摘要。两个版本的摘要同以 `1420d8cd` 开头，完整摘要相同。这个结论限于当前生成体和编译条件，连两份包装的符号名都还有区别。我们不能凭这组材料保证所有形状和平台都生成同一份机器码。不过，面对这份请求，已经很难再以“少一次独立的广播计算”为理由申请新核。

现在做相反的改动。保持五个计算节点原样，让调用者除了节点结果，还要把四条消息带走。

| 交付 | 前端计算项 | 融合前顶层单元 | 融合后顶层单元 | 包装中显式新建的输出 |
|---|---:|---:|---:|---|
| 隐式广播，只交节点 | 5 | 2 | 2 | $[5,2]$ |
| 显式广播，只交节点 | 6 | 2 | 2 | $[5,2]$ |
| 隐式广播，另交消息 | 5 | 3 | 2 | $[5,2]$ 和 $[4,2]$ |

第三行的调度记录中，`op0_op2` 把两个原有任务放进同一融合组。展开该组还会看见内部成员，不能再把它们加到顶层计数里。包装多了 $4\times2\times4=32$ B 的输出，生成的循环也多了一次将消息写给第二位读者的操作。再查[重启后的 `deliver`](lab/README.md#data-mesh-json)，仍只进入一次带标记的 C++ 函数。哪怕调用次数和第一行完全相同，用户也实实在在多拿了一张表。

![图 12-14　沿同一条消息观察两次改变。删除一个框，生成体不变。多接一条输出边，生成体多写 32 B 的结果。](figures/reader.svg)

<details>
<summary>对照例题 · 少一项与少一张表</summary>

| 条件 | 结果与判断 |
|---|---|
| 交付范围 显式扩展 | 6 项计算，调度 2 → 2。 输出 40 B。 生成计算体摘要前八位 1420d8cd。 buf0 = empty\_strided\_cpu((5, 2), (2, 1), torch.float32) |
| 交付范围 隐式扩展 | 5 项计算，调度 2 → 2。 输出 40 B。 生成计算体摘要前八位 1420d8cd。 buf0 = empty\_strided\_cpu((5, 2), (2, 1), torch.float32) |

</details>

现在可以重画前面那张网格图。能否拿掉一个中间结果，先看它有没有必须交付的读者。若图上没有标出那位读者，还有一种风险，程序可能允许他通过另一份引用在更晚的时候观察这张表。

<a id="s12-4"></a>

## 12.4　程序返回以后，还有一条看不见的边

<a id="s12-4-1"></a>

### 12.4.1　新值、旧值、以后还能读到的值

假设上一节的独立输出显得太贵。应用团队说，允许直接把四条消息加回输入，但要保留两份很小的结果。一份是更新以前位置 2 的快照，用于计算这次改了多少。另一份是对位置 2 的观察窗口，只要它还握在调用者手里，就应当跟随后面针对原表的写入更新。

这里我们先完成全部消息计算，之后才进入更新程序。因此原始消息不会因为改写位置 2 而算错。还关闭了求导，以免把这份接口检查与叶子张量原位求导的限制混在一起。

```python
from fields import mesh_args, mesh
x, i, j, w = mesh_args()
m = mesh(x, i, j, w, keep=True)[1]
watch = x[2]
snapshot = watch.clone()
x.index_add_(0, j, m)
assert snapshot.tolist() == [10, 20]
assert watch.tolist() == [-13, -30]
x[2, 0] += 100
assert watch.tolist() == [87, -30]
assert snapshot.tolist() == [10, 20]
```

先标三个时刻。第一处，`watch` 已经指向原表，`snapshot` 把这一行复制出来。第二处，调用完成，原表第 2 行和窗口都能读到 $(−13,−30)$。第三处，调用者写入 100 的增量，窗口需要读到 $(87,−30)$。最后一项约定依赖返回值与输入的存储关系，不能只用函数返回瞬间的两个数字表达。

![图 12-15　为一次写入分别找出它应该影响和不应该影响的读者。第二次写入属于调用方，发生在函数已经返回以后。](figures/alias.svg)

有了这个例子，我们可以给 12.2 节的依赖图多补两条约束。一条是读旧值的动作必须在覆盖以前完成。一条是调用者后面的写入必须能到达仍在观察它的窗口。若图里只有 `snapshot` 和 `watch` 的数值，而没交代观察窗口应该指向谁，后端可能交出一份非常合理、却不符合本请求的程序。

<a id="s12-4-2"></a>

### 12.4.2　一次能通过返回值测试的改写

[随书试验](lab/meaning.py)用 `torch.export.export` 严格导出上述更新模块，再从[分解入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/export/exported_program.py#L1422-L1462)调用 `run_decompositions({})`。空的显式分解表并不阻止这里发生函数化。函数化试图用产生新值的操作表达原来的修改，使数据之间的先后关系在图中可见。

先把[前后两份实录](lab/README.md#data-meaning-json) `write.original.code` 与 `write.transformed.code` 对齐。下面保留最重要的对象身份。

```text
原始导出
    select    = select(x, 0, 2)
    clone     = clone(select)
    index_add_(x, 0, j, msg)
    return (clone, select)

函数化以后
    select    = select(x, 0, 2)
    clone     = clone(select)
    index_add = index_add(x, 0, j, msg)
    select_1  = select(index_add, 0, 2)
    return (index_add, clone, select_1)
```

图里多了一个返回值，`index_add`。第 11 章已经见过类似的交付签名。第一项标记为 `USER_INPUT_MUTATION`，指定要写回 `x`。另两项是用户实际拿走的结果。接下来别停在这份图上，我们还要调用导出程序的 `module()`，对它做一次返回后的写入试验。

读[负责补写回的程序](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/export/_unlift.py#L292-L338)。包装找到受修改的输入，在返回以前安排 `copy_`。再给用户准备返回结果。对一份直接返回的更新表，它可以从映射里找到对应的写回结果。本例返回给用户的却是 `select_1`。请比较图中的名字，`select_1` 是从新表选择出来的另一项。把新表复制给 `x`，不会自然地把这项视图改绑到 `x` 上。

![图 12-16　从新表分出的两条路，一条复制回原输入，另一条保留自己的视图。用一支笔沿调用者的第二次写入走，在哪个地方过不去？](figures/copyback.svg)

<details>
<summary>对照例题 · 在程序返回后再读一次</summary>

| 条件 | 结果与判断 |
|---|---|
| 入口 分解后导出，给原表第 2 行第 0 项加 100 关 | 快照 \[10, 20\]，窗口 \[-13, -30\]，原表第 2 行 \[-13, -30\]。 窗口偏移 4，没有共享原输入的存储。 |
| 入口 原始程序，给原表第 2 行第 0 项加 100 关 | 快照 \[10, 20\]，窗口 \[-13, -30\]，原表第 2 行 \[-13, -30\]。 窗口偏移 4，仍共享底层存储。 |
| 入口 分解后导出，给原表第 2 行第 0 项加 100 开 | 快照 \[10, 20\]，窗口 \[-13, -30\]，原表第 2 行 \[87, -30\]。 窗口偏移 4，没有共享原输入的存储。 |

</details>

这些推断可以用没有任何源码知识的黑盒试验复核。两次都让受测程序交出快照与观察窗口，保存刚返回时读到的结果，再修改原输入，只读同一个窗口。

```python
import torch
from fields import mesh_args, mesh
from meaning import Write, observe
x, i, j, w = mesh_args()
m = mesh(x, i, j, w, keep=True)[1]
ep = torch.export.export(Write(), (x, j, m), strict=True)
a = observe(ep.module())
b = observe(ep.run_decompositions({}).module())
assert a["first"] == b["first"]
print(a["live"][1], b["live"][1])
```

这里的输出是 `[87, -30]` 与 `[-13, -30]`。两边的原输入自身都已经收到修改，快照也都仍为 `[10,20]`。如果只验证复制回去了没有，这个反例会漏过去。它还提醒我们，两个窗口的尺寸、步幅甚至相对自己底层存储的偏移都可以相同。要问是否共享，还得确认相对的是哪一块存储。

<a id="s12-4-3"></a>

### 12.4.3　把实验做成可以交给后端的回归测试

再换两次变换入口，检验这个现象是否属于所有编译路径。从 [`functionalize` 的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1466-L1500)看，调用者可以只移除修改，也可以连视图操作一起处理。对函数参数发生的原位修改，函数退出前还有[传播写回的步骤](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1653-L1673)。分别取 `make_fx` 图后实跑它们，再单独运行 `torch.compile` 的 `aot_eager` 对照。下表限于本章在 PyTorch 2.10.0+cpu 的具体组合与输入。

| 被调用的程序 | 刚返回时窗口首项 | 调用者再写后 | 窗口与原输入同一底层存储 |
|---|---:|---:|---|
| 原始 Python | −13 | 87 | 是 |
| 初次导出的 `module()` | −13 | 87 | 是 |
| 再做分解后取得的 `module()` | −13 | −13 | 否 |
| 仅去修改后的 FX | −13 | −13 | 否 |
| 连视图一起处理后的 FX | −13 | −13 | 否 |
| `aot_eager` | −13 | 87 | 是 |

[第二轮记录](lab/README.md#data-meaning-json)同时保留了这些程序的输出和存储关系。这些结果可以用来拒绝上表中不能承担“动态窗口”的路线。若应用本来只要求一份静态读数，或者明确禁止调用者继续修改输入，那就是另一项请求。不要因此推导出所有导出程序都会破坏视图，也不要假定所有后端都承诺维护自设的外部共享关系。

对于当前接口，最小改法是把重新取窗口的动作放在写回之后。让函数式区域返回需要写回的状态和快照，执行写回，再从**原输入**取这一行。下面复用已有的 `module()` 写回机制。

```python
import torch
from fields import mesh, mesh_args
from meaning import Write, observe, overwrite
x, i, j, w = mesh_args()
m = mesh(x, i, j, w, keep=True)[1]
ep = torch.export.export(Write(), (x, j, m), strict=True)
core = ep.run_decompositions({}).module()
def restore(x, j, m):
    snapshot, _ = core(x, j, m)
    return snapshot, x[2]
assert observe(restore) == observe(overwrite)
```

![图 12-17　将窗口的建立放在写回完成以后。两条路线都得到新值，右边还给未来的调用者留下了正确的观察位置。](figures/restore.svg)

这项修正解决的是返回关系。它没有证明上游的独立输出一定可以删除，也没有节省掉那次写回。若设备异步执行，还需查第二位读者与写回任务之间的流顺序。现在我们已经能把“去掉一项操作”“少一张表”“改变返回接口”分开判断。下一份程序有另一种出乎意料的情形，明明完整捕获了图，执行时却又看到了许多熟悉的框架操作。

<a id="s12-5"></a>

## 12.5　频域模型　库调用还在图里面吗

<a id="s12-5-1"></a>

### 12.5.1　先让一条频带能够手算

切换到一份规则场。产品组只需要某些低频分量的通道组合。有人看到两次傅里叶变换和一次 `einsum`，认为只要把这三个名字都交给编译器，图里就不会再出现框架调用。我们要判断这个推断对不对。

沿 [Fourier Neural Operator 的设计](https://arxiv.org/abs/2010.08895)与 NVIDIA PhysicsNeMo 的[一维谱层实现](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/nn/module/spectral_layers.py#L72-L99)读一段实际代码。实信号先变到频域，选出一段频率，在每个保留的频点上组合输入通道，最后变回空间位置。这里用一个批次、两个输入通道、一个输出通道，只保留最前两个频点。完整网络的其他分支不放进来。

频域只需补三个事实。第一，零号频点记录常量部分，在当前未额外归一的正向约定下，它等于所有输入值的和。第二，第一号频点记录一周波动的幅度和相位，需要实部与虚部共同表达。第三，实信号的正负频率互为共轭，`rfft` 只交一侧。所以 $N$ 个实数位置返回 $\lfloor N/2\rfloor+1$ 个复数位置。

取 $N=8$。第一通道为 $[1,2,1,2,1,2,1,2]$。第二通道是在八个位置上均匀采样的一周余弦。从求和可以立刻知道第一通道的零号频点是 12。它每两格重复一次，不含绕完整八格才变一周的成分，第一号频点为 0。第二通道没有常量偏置，零号频点为 0。一周余弦分在正负两侧，第一号频点为 $8/2=4$。这几项都是理想实数结果，用 FP32 生成余弦和计算变换会带来小误差。

接下来用固定的复权重。每个频点把两个输入各乘自己的系数，再将两个乘积相加。$i$ 在下表中表示虚数单位。

| 保留的频点 | 通道 0 的值与权重 | 通道 1 的值与权重 | 输出 |
|---|---|---|---|
| 0 | $12\times2$ | $0\times(-1)$ | 24 |
| 1 | $0\times i$ | $4\times(2+i)$ | $8+4i$ |

将其余三个频点置零。只验算位置 0，正负第一频点的虚部抵消，实部加成 16，连同常量 24 一起除以 8，得到 5。再验算位置 2。转过四分之一圈，第一号频率的 $8+4i$ 乘 $i$，实部成了 −4。两边合计 −8，所以 $(24-8)/8=2$。第二个位置使我们能检查相位方向，单看位置 0 容易漏掉虚部的符号错误。

![图 12-18　从两个通道各自的五个复数位置出发，只在前两列做通道收缩。位置 0 读数为 5，位置 2 还能检验相位。](figures/frequency.svg)

```python
import torch
from fields import spectrum, spectrum_args, spectrum_reference
x, w = spectrum_args(8)
z = torch.fft.rfft(x)
band = z[..., :2]
out = spectrum(x, w)
assert z.shape == (1, 2, 5) and band.shape == (1, 2, 2)
assert band.stride() == (10, 5, 1)
assert band.data_ptr() == z.data_ptr()
torch.testing.assert_close(out, torch.tensor(spectrum_reference(8)),
                           atol=2e-5, rtol=2e-5)
```

[独立参照](lab/fields.py)用最朴素的复指数求和，只直接算需要的两个频点，再逐位置重建。它没有调用 `torch.fft` 或 `einsum`。同时核对相位、两通道的归并和全部输出之后，才开始比较程序结构。

<a id="s12-5-2"></a>

### 12.5.2　五个频点下面藏着两个不同的接口问题

先看刚才的切片。原始频域表是 $[1,2,5]$，保留部分变成 $[1,2,2]$。但第二个输入通道仍从原表的第 5 个复数偏移处开始。切片没有把两个通道重新挤在一起。用 complex64，每个复数 8 B。逻辑保留的四个数需要 32 B，而此刻底层那张含十个复数的表有 80 B 的有效数据。看到切片已经发生，不能马上把前一张表的容量改为 32 B。

另一个问题发生在返回一侧。把空间宽度从 8 改成 9，`rfft` 输出还是五个复数。我们同样只保留两个，再补回五个。单凭这五个位置，逆变换应该交 8 个还是 9 个实数？

```python
import torch
from fields import spectrum_args
for n in (8, 9):
    x, w = spectrum_args(n)
    z = torch.fft.rfft(x)
    assert z.size(-1) == 5
    assert torch.fft.irfft(z).size(-1) == 8
    assert torch.fft.irfft(z, n=n).size(-1) == n
```

读 [`fft_c2r` 的默认尺寸计算](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L198-L218)。省略 `n` 时，返回长度按两倍的“频点数减一”计算。对五个频点得到 8。显式指定 9，最后一个保留槽的频率解释也要按奇数长度处理。若先按 8 反变换，末尾再补一个零，前八个数本身就可能已经不对。参见[长度约定](https://docs.pytorch.org/docs/2.15/generated/torch.fft.irfft.html)与[本次八点、九点实录](lab/README.md#data-meaning-json)的 `fft`。

![图 12-19　同样的五个槽分别来自 8 或 9 个位置。给结果末尾多补一个零，补不回频率解释。](figures/odd.svg)

<details>
<summary>对照例题 · 相同频谱宽度能不能共用默认值</summary>

| 条件 | 结果与判断 |
|---|---|
| 原始宽度 8，省略逆变换的长度 关 | 频点数 5。返回长度 8。 第 0 项 5.0000，应为 5.0000。长度一致。 |
| 原始宽度 9，省略逆变换的长度 关 | 频点数 5。返回长度 9。 第 0 项 4.9293，应为 4.9293。长度一致。 |

</details>

给后端冻结接口时，这两件事缺一不可。输入传递的步幅约束通道收缩怎样读取，原始宽度约束逆变换怎样输出。只把 `[1,2,2]` 送到优化器那里，两个问题都回答不了。

<a id="s12-5-3"></a>

### 12.5.3　完整捕获了五项，为什么得到 34 个调度单元

我们同样用 `fullgraph=True`，分别对 8 和 9 两个静态长度运行。看[前端收到的图](lab/README.md#data-capture-json) `spectrum.graphs`，每张图的五个计算目标为

```text
fft_rfft → getitem → einsum → pad → fft_irfft
```

沿[真实编译后的材料](lab/README.md#data-fft-json)中 `fft8.programs[0]` 去查 `transformed`。前后两次变换仍然能认出，分别变成 `aten._fft_r2c.default` 与 `aten._fft_c2r.default`。中间已经看不到叫作 `einsum` 的计算。收缩没有消失。记录中能看到维度重排、改变形状、去掉长度为 1 的轴、相乘以及对一条轴求和。

这是值得多走一步的地方。本例等式 `bck,ck->bk` 中，`b` 是批次，`c` 是输入通道，`k` 是频率编号。把同一频点的两通道排成一个行向量，把相应权重排成一个列向量，每个频点就有一份 $1\times2$ 乘 $2\times1$ 的小矩阵乘。另一条独立的 `make_fx` 捕获中确实可以找到 `aten.bmm.default`。在 [CPU 的具体分解规则](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L293-L318)里，两侧对应的外维若都可知为 1，就有一条转成乘法、求和的路径。这里的 CPU 编译图确实呈现后一种表达。两次捕获是独立对照，不能把它们当成同一进程内逐条执行的两个连续事件。

再看调度清单的开始。

```text
op0: ExternKernelSchedulerNode(FallbackKernel)
op0.node.kernel = torch.ops.aten._fft_r2c.default

op1: ExternKernelSchedulerNode(MultiOutput)
op1.node.kernel = None
```

第一项准备调用外部实现。第二项让后续程序能取到相应结果，并给它一份包含类型、形状和步幅的表示。在[外部调用对象](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L7693-L7703)和[结果对象](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L8296-L8314)中可以分别查到它们的责任。`MultiOutput` 这个名字也不能当成这里向用户返回了多份结果的证明。继续走到[包装生成](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/wrapper.py#L2116-L2137)和实际的 `wrapper`，检查它取到的是什么。

本次清单里，17 项 `FallbackKernel` 分别配了 17 项 `MultiOutput`，合计 34 个顶层单元。`pre` 与 `post` 中都能找到这个结构。这里遇到的 `FallbackKernel` 指的是 Inductor 保留对已有实现的调用。看到这个词，不应写成“设备数据已经回到了 CPU”。当前试验从开始就在 CPU 上。

![图 12-20　沿第一对单元走，外部函数计算一次，结果描述为下游提供布局。沿这个办法把 34 个单元拆开，哪几项需要另找执行证据？](figures/fallback.svg)

<a id="s12-5-4"></a>

### 12.5.4　再到包装里数一次，为什么连文本搜索也会多算

如果你搜索 `torch.ops.aten.`，这份 `wrapper` 的 51 行都会命中。先停在第一处，往下读三行。第一行真正调用前向变换，下一处是尺寸检查用的说明字符串，另一处藏在关于缓冲对齐的注释里。这三行只对应一个算子调用。

更稳妥的做法是让 Python 把包装源程序解析为语法树，只找真的调用表达式，再逐一查看调用目标。下面这一段不执行包装内容。

```python
import ast, json
from pathlib import Path
z = json.loads(Path("work/first/fft.json").read_text())["fft8"]
r = z["programs"][0]
source = r["wrapper"]
hits = [line for line in source.splitlines() if "torch.ops.aten." in line]
terms = [ast.unparse(n.func) for n in ast.walk(ast.parse(source))
         if isinstance(n, ast.Call)]
calls = [s for s in terms if s.startswith("torch.ops.aten.")]
assert len(hits) == 51 and len(calls) == 17
direct = [e for e, parent in z["events"]
          if parent and "Call CompiledFxGraph" in parent]
assert len(direct) == 17
```

我们还在程序真正执行时核对了这份活动记录。取编译包装的直接子项，开始一项是 `aten::_fft_r2c`，末项是 `aten::_fft_c2r`，中间包括 `slice`、`permute`、`mul`、`sum` 与 `constant_pad_nd`。这一例没有数据决定的分支，所以包装中的 17 处调用与实际直接子项能一一对上。每个操作内部若又进入其他框架函数，它们仍可能出现在更深的事件层。不要再把整棵树的行数当作这 17 个调用的平级计数。

这里还有一条可疑的提示。编译时输出了复数操作的代码生成警告。查[对应的输入判断](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L2155-L2168)和[实数到复数变换的处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3029-L3034)，再看这个具体样本的生成体，`kernels` 为空，包装实际调的是外部 ATen 路线。证据支持的是当前版本、当前设备和这份输入的判断。它没有证明各后端都无法优化频域程序，也没有否定保留下来的计算图对其他阶段的价值。

![图 12-21　从左到右是节点、调度单元、文本命中、真实调用表达式和本次直接子事件。只有最后两项在这个简单程序中恰好一一对应。](figures/fftcount.svg)

<details>
<summary>对照例题 · 沿一个直接调用找调度与事件</summary>

| 条件 | 结果与判断 |
|---|---|
| 第几次 1 | 第 1 次。 op0: ExternKernelSchedulerNode 与 op1: ExternKernelSchedulerNode · 包装目标 torch.ops.aten.\_fft\_r2c.default · 实际直接子项 aten::\_fft\_r2c |
| 第几次 17 | 第 17 次。 op32: ExternKernelSchedulerNode 与 op33: ExternKernelSchedulerNode · 包装目标 torch.ops.aten.\_fft\_c2r.default · 实际直接子项 aten::\_fft\_c2r |

</details>

<a id="s12-5-5"></a>

### 12.5.5　如果换到 NVIDIA，接下来应该查什么

对同样的工作，CUDA 侧需要另一套运行记录。沿 PyTorch 的 [CUDA 频域实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L218-L247)，可以看见用布局与变换信息构造计划参数，查询或新建计划，按需要复制输入，设置流与工作区。到[实际执行处](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L246-L273)，还要追调用的变换计划和输出布局。这里的源文件只能告诉我们下一次该把观测点放在哪里。

给目标机器的试验应分别用同长度复用和长度切换，核对计划准备、输入连续化、工作区、变换本身和中间收缩各自出现的时刻。如果多数时间在两次变换之间的大量布局处理，先查能否让库的输出更直接地交给收缩程序。若图外另有主机判断使设备停顿，优先处理那段调度。若实际工作集中在变换计划的准备上，给通道乘法写新核就未必有足够收益。

这一节已经有一个清楚的反例。前端完整捕获不要求所有工作都由后端自行生成。下一节我们再来看相反方向的问题，用户眼里只调用了一份损失程序，编译器却必须准备一份到未来才会使用的程序。

<a id="s12-6"></a>

## 12.6　物理约束训练　前向为何返回三项

<a id="s12-6-1"></a>

### 12.6.1　从训练脚本和单点函数分别读一次“前向”

在前两份标本中，调用者拿到更新后的状态或者重建后的场，当前请求就完成了。现在改成第 7 章遇到过的训练委托。训练脚本要把一个损失交给反向引擎。为了得到这个损失，脚本先要知道场值怎样随坐标变化。

沿[物理约束模型的基本任务](https://arxiv.org/abs/1711.10561)和 [PhysicsNeMo 中一种空间导数的实际入口](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/sym/eq/gradients.py#L64-L94) 读。程序从输入字典中取得场和坐标，先对坐标求一次导数。当请求为二阶时，按选定的轴继续求导，还可以另外请求混合项。这样的函数位于训练脚本计算损失的过程里。对训练脚本，它属于前向。对单点场函数，它已经要求沿求导关系回走。

选一个小到所有答案都能写在一张表里的程序。令场值为 $u(x)=a x^3+b x$。用“二阶空间导数加原场值”作为每个采样点的残差。这里选择这个组合，专门为了让参数 $a$ 在两条不同的支路上都要收到梯度，参数 $b$ 则只走一条。由此可以区分是整份反向出错，还是具体一支少交了结果。

四个坐标依次为 $-1,0,1,2$，参数为 $a=0.5$、$b=2$。按 $u''(x)=6ax$ 填表。

| 坐标 | 场值 | 二阶导数 | 残差 $r$ | $r$ 对 $a$ 的变化率 |
|---:|---:|---:|---:|---:|
| −1 | −2.5 | −3 | −5.5 | −7 |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 2.5 | 3 | 5.5 | 7 |
| 2 | 8 | 6 | 14 | 20 |

损失是四个残差平方的均值，为 64.125。每一项传回残差的权重为 $2r/4$。因此对 $a$ 的梯度是 $((-5.5)(-7)+5.5\times7+14\times20)/2=178.5$。换成 $b$ 时，最后一列只需用各自的 $x$ 代替，得到 19.5。这就是独立验收要交的三份数字。

![图 12-22　参数 a 有两条路抵达残差，参数 b 只有一条。遮住曲率支路的反向，先判断哪一项梯度应该不受影响。](figures/pin.svg)

<a id="s12-6-2"></a>

### 12.6.2　在用户的前向中找到两次求导

[源程序](lab/fields.py)用 `torch.func.grad` 把标量函数变成给出输入导数的函数，再变换一次。对坐标逐点独立的这个例子，用 `vmap` 将单点程序作用到四个坐标上。把这份程序交给编译器以后，我们只在外侧再要求它给出对两项参数的梯度。

```python
import torch
from fields import pin_args, physics
x, p = pin_args()
p.requires_grad_()
loss = physics(x, p)
dp, = torch.autograd.grad(loss, p)
assert loss.item() == 64.125
assert dp.tolist() == [178.5, 19.5]
```

在[变换实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1387-L1397)中可以找到对 `_autograd_grad` 的调用，那里为后续求导保留可微关系。对照[记录后端](lab/README.md#data-capture-json)中的 `physics.graphs[0].ops`。这张前端图一共出现 46 个调用类节点，其中两次 `_autograd_grad`。还可以读到增加与退出批量嵌套、进入与退出求导层次、添加与去掉批量轴等操作。

假设你只数到 46 就向设备团队申请 46 个内核，会在这里第一次遇到麻烦。前端还要表达**怎样解释这一段函数**。例如进入一层求导变换的标记，说明从哪里开始改变对普通操作的处理。等变换真正展开后，它的工作可能体现为若干次乘法与加法，原先的标记也就不再是相同层级的操作。

![图 12-23　从模型外面看只是求一次损失。图内的两次坐标求导位于损失形成以前，后面的参数反向又是另一份程序。](figures/levels.svg)

<a id="s12-6-3"></a>

### 12.6.3　把包装的返回值对到下一次调用

现在查 [`training.json`](lab/README.md#data-training-json) 的 `pin`。本实验通过 Inductor 编译 `physics`，随后实际调用 `torch.autograd.grad`。我们保留这次生成的前向与反向两份程序。沿[前向编译入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2251-L2276)和[反向编译入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2361-L2385)查看各自收到什么，再按 `role` 对照记录，避免用文件排列顺序猜。

前向的 FX 最后一行是

```text
return (mean, primals_1, primals_2)
```

`mean` 就是用户拿到的损失。后两项名字都像原始输入，先查输入形状。`primals_1` 有 4 项，是坐标。`primals_2` 有 2 项，是参数。再查生成包装，结尾是 `return (buf1, primals_1, primals_2, )`。后两个对象在本例中直接传了下来。调用者在 Python 里只收到一个标量，因为在用户与编译程序之间还有负责保存和回传的那层机制。

打开另一张图。反向的入口是长 4 的坐标、长 2 的参数、标量 `tangents_1`。最后这个量是损失收到的上游权重，本例为 1。沿反向图向下读，先看到从标量扩到四个位置、按均值分配。后面还看到了坐标的三次方、乘法与相加。按前一张图的输出清单，它并没有把完整的四点残差保存为独立返回值。反向有足够的输入重新算出需要的值。

```python
from pathlib import Path
import json
q = json.loads(Path("work/first/training.json").read_text())["pin"]
p = {r["role"]: r for r in q["programs"]}
assert "return (mean, primals_1, primals_2)" in p["forward"]["fx"]
assert "primals_1, 3)" in p["backward"]["fx"]
assert "return (None, buf3" in p["backward"]["wrapper"]
assert q["outputs"][0]["values"] == [64.125, [178.5, 19.5]]
```

![图 12-24　找出前向末尾的两个附加返回项。上方的标量交给训练脚本，下面两项在反向读走前都不能被擅自改写。](figures/frontback.svg)

反向末尾对坐标的位置是 `None`，参数位置是一张两项的表。为什么没有给坐标梯度，反向却还要读坐标？因为当前委托只要求把参数梯度交给调用者，但参数梯度的值仍然由采样位置决定。把“无需对外返回它的梯度”推成“无需保留它的值”，就会删错输入。

这次前向有两个顶层调度单元，融合后仍是两个。反向从四个变成两个。两份 CPU 包装各有一个生成函数调用。回到[另一份实录](lab/README.md#data-training-json)的 `events`，这两项分别出现在 `CompiledFunction` 与 `CompiledFunctionBackward` 对应的调用之下。若 profiler 只包住 `loss = compiled(x,p)`，就不会得到后一半的执行记录。

<a id="s12-6-4"></a>

### 12.6.4　删去一条看似重复的边，先算出会损失多少

现在有人主张，既然前向已经得到二阶导数，可以把它作为常数送给后面的残差计算。做一次 `detach` 不会改变残差。为了检验这种改动，把 12.6.1 的最后一列拆开。来自原场的是 $x^3$，来自二阶项的是 $6x$。摘掉二阶项的求导历史以后，只剩下第一份。

这时 $a$ 收到的梯度应该变成 $((-5.5)(-1)+5.5\times1+14\times8)/2=61.5$。原来的 178.5 少了 117。参数 $b$ 的任何一份贡献都没有经过被截掉的位置，因而仍是 19.5。可以用这一项做对照，排除“忘记按四个点取平均”等影响所有参数的错误。

```python
from meaning import trace_history
z = trace_history()
assert z["right"]["loss"] == z["broken"]["loss"] == 64.125
assert z["finite"] == z["right"]["gradient"] == [178.5, 19.5]
assert z["broken"]["gradient"] == [61.5, 19.5]
```

[负例的两份 FX](lab/README.md#data-meaning-json)由 `make_fx` 对已经组合好的求导函数追踪，再分别实跑。另在真实损失上扰动两份参数，用中心差分独立核对。这里的负例没有经过前节那一趟 Inductor 编译。因此能下的判断相当明确，这份改写在交给后端以前就已经坏了，不能归因于后端在某个融合步骤中丢了结果。

![图 12-25　把一根梯度拆成 61.5 与 117，再把没有经过这条支路的参数放在旁边。两行数字足以收窄排查范围。](figures/missing.svg)

<details>
<summary>对照例题 · 让一条导数支路退出</summary>

| 条件 | 结果与判断 |
|---|---|
| 把二阶项视为常数 关 | 损失 64.125。参数梯度 \[178.5, 19.5\]。 真实损失的扰动给出 \[178.5, 19.5\]。第一项相差 0。 |
| 把二阶项视为常数 开 | 损失 64.125。参数梯度 \[61.5, 19.5\]。 真实损失的扰动给出 \[178.5, 19.5\]。第一项相差 117。 |

</details>

三个标本已经出现了三类不同的读者。网格里有人要拿走一张边表。频域里变换库要按正确的跨度和宽度读输入。训练里还有人要在未来重新使用两张表。下一类任务把“将来”变成程序的一部分，甚至要在执行途中才决定还有没有下一帧。

<a id="s12-7"></a>

## 12.7　多步模拟　算过的值还需要留下来吗

<a id="s12-7-1"></a>

### 12.7.1　只改输出，先数仍然不能丢的步

第 11 章从四个位置出发，每一步把一个位置的四分之一交给右邻，位置 3 与位置 0 首尾相接。这里保留同一份初值 $[4,0,0,0]$，固定走四步。只比较预报，不再请求训练，沿用第 12 章的 FP32。

| 步号 | 位置 0 | 位置 1 | 位置 2 | 位置 3 |
|---:|---:|---:|---:|---:|
| 1 | 3 | 1 | 0 | 0 |
| 2 | 2.25 | 1.5 | 0.25 | 0 |
| 3 | 1.6875 | 1.6875 | 0.5625 | 0.0625 |
| 4 | 1.28125 | 1.6875 | 0.84375 | 0.1875 |

现在拿两份请求给后端。第一份只交最后的四个数。第二份在交付末帧之外，还要一张 $[4,4]$ 的表，按时间先后逐行存放这四帧。末帧因此会在两份输出里各出现一次。

```python
from fields import ring_args, roll, ring_reference
x, w = ring_args()
end = roll(x, w)
again, history = roll(x, w, True)
assert history.tolist() == ring_reference()
assert end.tolist() == again.tolist() == history[-1].tolist()
```

如果把历史表从交付清单划掉，四步能不能只算一步？从末帧的位置 2 往回找。它至少要用第 3 帧的位置 1 与 2。前两处的来路还要继续往回追。原来的初值和一步更新不可能给出 0.84375。可以拿掉的是有些数据为**额外交付**而保留的要求，前后步的数值依赖还在。

![图 12-26　沿右侧末帧的第 2 项往前涂色。先去掉向下交付的四条边，再看主线上还要不要读取前一时刻的值。](figures/history.svg)

这份小程序还有一个故意留下的细节。即使只返回末帧，[循环内部](lab/fields.py)也把每步的张量放进 Python 局部列表。立即执行的版本确实按这套写法拿着它们。编译区域外没有人得到这张列表。看[前端记录](lab/README.md#data-capture-json) `last` 的 16 个计算目标，四次移位、减、乘、加，找不到四个单独的 `append`。要求全部帧时，列表中的成员必须用于生成返回值，图里多了一次 `stack`。这一步观察到的是局部容器在本次捕获中的处理，不能推广为编译器能任意忽略对外部容器的修改。

<a id="s12-7-2"></a>

### 12.7.2　两个程序各有两次分配，代价一样吗

打开[两份真实包装](lab/README.md#data-time-json)，先数 `last` 和 `history` 各自的 `empty_strided_cpu` 调用。两边都是两次。再看参数，答案已经不同。

| 观察项 | 只交末帧 | 末帧另加历史 |
|---|---|---|
| 前端计算项 | 16 | 17 |
| 融合前顶层单元 | 3 | 7 |
| 融合后顶层单元 | 2 | 3 |
| 本次进入生成函数的次数 | 1 | 1 |
| 包装显式新建 | 4 项、4 项 | 16 项、4 项 |
| 显式新建的逻辑字节合计 | 32 B | 80 B |

第一份可以在代码中看到 `buf1 = buf0`，随后释放原来的局部名字。下一份四个数的输出另行准备。第二份有一个 `buf6`，长度为 16，接下来几行非常值得读。

```text
buf3 = reinterpret_tensor(buf6, (4,), (1,),  0)
buf1 = reinterpret_tensor(buf6, (4,), (1,),  8)
buf4 = reinterpret_tensor(buf6, (4,), (1,),  4)
buf5 = reinterpret_tensor(buf6, (4,), (1,), 12)
```

请把左边四个名字写在纸上。不要按创建名字的先后猜时刻。每个视图跨度四个元素，偏移以元素为单位。将偏移除以 4，就得到它在历史表里的零起始行号。于是 `buf3` 服务第 1 帧，`buf4` 服务第 2 帧，`buf1` 服务第 3 帧，`buf5` 服务第 4 帧。偏移 8 出现得比偏移 4 早，并没有把时间顺序颠倒。

![图 12-27　按偏移而非变量名排列四个窗口。末帧还有一个独立返回位置，不能忘记索引为 12 的那四个数。](figures/offset.svg)

<details>
<summary>对照例题 · 按写入位置读出一帧</summary>

| 条件 | 结果与判断 |
|---|---|
| 缓冲名 buf3 | 偏移 0 个元素，历史第 1 帧。 \[3, 1, 0, 0\] |
| 缓冲名 buf1 | 偏移 8 个元素，历史第 3 帧。 \[1.6875, 1.6875, 0.5625, 0.0625\] |

</details>

为什么在最后一个顶层单元看到 `NopKernelSchedulerNode(ConcatKernel)`？查[拼接布局的建立](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/ir.py#L5550-L5587)，这个实现允许给上游安排写入目的区域。再回到本次生成包装，四个视图都被送给计算函数，返回时对 `buf6` 作一次形状解释，作为 $[4,4]$ 表交付。这里没有额外调用一个“先收齐四张独立表，再复制为历史”的拼接函数。历史并没有白得。上一张表列出的 16 个元素仍要有地方存放，并被写入。

这里的 32 B 和 80 B 指指定包装中两次显式新建所要求的逻辑字节。它们既没有纳入输入，也没有统计分配器取整、内部临时存储和缓冲可复用的时刻。若用户问“减少历史以后峰值能降多少”，这两行还不够。要把相应申请和释放放回统一的寿命记录中。

<a id="s12-7-3"></a>

### 12.7.3　一位要等程序算出布尔值的读者

下面只保留第一次更新。业务约定若第一帧位置 1 大于给定上限，就再走一步，否则交第一帧的独立结果。我们有意把条件放在两步之间，不用完整的求解器遮住这一次分支。

```python
from fields import adaptive, ring_args
x, w = ring_args()
assert adaptive(x, w, x.new_tensor(.5)).tolist() == [2.25, 1.5, .25, 0]
assert adaptive(x, w, x.new_tensor(1.5)).tolist() == [3, 1, 0, 0]
```

[实际程序](lab/fields.py)中的 `if y[1] > limit` 要求 Python 决定下一条指令。第一次更新后 `y[1]` 为 1。传 0.5 要继续，传 1.5 就停止。阈值是同形状的标量张量，单靠形状不可能知道后面的路。

先开 `fullgraph=True`。记录中保留了 `Unsupported` 和 `Data-dependent branching`。再关掉完整捕获要求，用同一份函数依次提交 0.5、1.5、0.5。看 [`dynamic`](lab/README.md#data-capture-json) 下的图与调用顺序，可以给它们起三个有来源的名字。

| 编号 | 捕获的计算 | 返回给谁 |
|---:|---|---|
| 0 | 第一步的四项，再取位置 1、比较 | 得到布尔量与更新后的四格，交给分支 |
| 1 | 再走一步，四项计算 | 交付第二帧 |
| 2 | 给现有状态加 0，产生独立结果 | 交付第一帧的值 |

第一次运行图 0 和 1，第二次运行图 0 和 2，第三次再次走图 0 和 1。现在有三个不同的静态区域、六次被记录的执行、三份用户请求。把三张图的节点数相加，连某一次到底做了几项前端计算都回答不了。

![图 12-28　上面写下三份区域，下面按请求顺序填实际走到的路径。前缀被调用三次，两个分支都没有被调用三次。](figures/branches.svg)

<details>
<summary>对照例题 · 按请求重放三张图的实际次序</summary>

| 条件 | 结果与判断 |
|---|---|
| 提交次数 2 | 请求 2 份，实际进入 4 次。 阈值 0.5 图 0 → 1 \[2.25, 1.5, 0.25, 0\] · 阈值 1.5 图 0 → 2 \[3, 1, 0, 0\] |
| 提交次数 3 | 请求 3 份，实际进入 6 次。 阈值 0.5 图 0 → 1 \[2.25, 1.5, 0.25, 0\] · 阈值 1.5 图 0 → 2 \[3, 1, 0, 0\] · 阈值 0.5 图 0 → 1 \[2.25, 1.5, 0.25, 0\] |

</details>

从 [Dynamo 中处理这一类跳转的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/symbolic_convert.py#L578-L630)看，允许部分捕获时，可以先提交前面这一段，再为需要继续执行的地方准备恢复路径。代码里也有对循环回边的额外处理。所以这个只有一次条件跳转的实验不能证明所有 Python 循环都会切成三段。

<a id="s12-7-4"></a>

### 12.7.4　用执行记录划出边界

换成实际编译，在 [`stop` 的记录](lab/README.md#data-time-json)里可以看到三个编译程序。第一次阈值为 0.5 的调用已经触发两份图的准备。接下来再次给 0.5，已有两张。到 1.5 时补出第三张。之后再改回 0.5 仍是三张。正式记录在预热之后还单独用 0.5 采集了一次 profiler。

沿这次的 `events` 从上往下读。第一个生成函数返回后，出现了 `aten::is_nonzero`。它下面有 `aten::item`，再下面是 `aten::_local_scalar_dense`。接下来进入继续走第二步的另一个编译区域，看到第二个生成函数。三个相互嵌套的取标量名字不是三次独立的等待。这里要找的是**前一个区域交出的布尔量，究竟由谁消费**。

```python
import json
from pathlib import Path
log = json.loads(Path("work/first/time.json").read_text())["stop"]
events = [name for name, parent in log["events"]]
calls = [i for i, name in enumerate(events) if "_cpp_fused_" in name]
read = events.index("aten::_local_scalar_dense")
assert len(calls) == 2 and calls[0] < read < calls[1]
assert log["capture_count"] == [2, 3, 3]
```

这就是它与 12.5 节的区别。频域样本的外部变换由生成包装按图内的数据依赖发起，输入到输出仍在完整捕获的区域内。这里则先拿到一个中间结果，由 Python 根据它选择下一段。两边都可以在执行记录中见到 `aten::` 开头的名字，修法截然不同。

![图 12-29　同样能读到一个 ATen 事件。上方从一个包装继续到后一个操作，下方要先将结果交给程序控制流。](figures/library.svg)

第 11 章用过数据决定停止的多步模拟与自适应求解器。真实控制器还会依据误差拒绝一次试算，并选择新步长。这里的条件前缀只是将其中一次“结果可用以后才能决定”单独抽出来。若接受条件还留在主机，设备能多快算出它，以及主机什么时候能读到它，是两个都值得问的问题。若要移进图内，则需要证明原先所有拒绝、继续和交付的行为都得到保留。

在 CPU 上，上面已经定位了执行顺序。换到昇腾时，我们能用哪些已有证据确认这段等待？哪些说法还要留到设备执行以后？

<a id="s12-8"></a>

## 12.8　在昇腾侧再走一遍，哪一列必须等真机

<a id="s12-8-1"></a>

### 12.8.1　先把两个看起来相同的入口分开

接到一个“编译后仍有广播”的问题，很多人会先从上游仓库搜 `expand`。先别急。在昇腾上已有多个可能的入口。应用使用了什么后端，后端拿到哪层图，安装包里哪一份代码参与了转换，都会改变应当搜索的操作。

我们这次把两个可定位版本放在一起。[独立仓库的一个修订](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/npu_fx_compiler.py#L896-L925)在第 896 行进入 `get_npu_backend`。作者机器装的是 torch_npu 2.10.0.post7，其附带文件与[这个 GitCode 修订](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1072)相符，入口已在第 1039 行。两者都能搜到相同的函数名。只有查过本次实际载入的文件，才能把一行源码当成本次观察的解释。

沿后一个入口先看分解表，再看[接入 AOT 编译的位置](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1073-L1107)。随后可能还有图优化、分区与选择转换路线的工作。若要完整记录这段路径，可以从[TorchAir 的图记录说明](https://www.hiascend.com/document/detail/zh/Pytorch/2600/modthirdparty/torchairuseguide/docs/zh/ascend_ir/features/basic/debug_save.md)找到目标环境中的检查入口。要实测哪个重载进入了转换器，还得同时保存当时的图与配置。

**本章取得的是一项更窄的证据。** [air.py](lab/air.py)在 CPU 上先用 `make_fx` 取得一份可运行的 ATen 表达，逐项验算返回值。再载入安装包中的直接转换器，按同一组依赖，把张量元数据和参数交进去。在图上创建输入占位，记录每次转换前后的项数、类型和输入边，最后在成功路径上连接 `NetOutput`。真实转换框架还要[处理节点上下文](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1761-L1785)与[输出映射](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1616-L1626)。我们没有用这个小程序取代那些步骤，也没有启动 GE 的设备执行。

![图 12-30　上方给出现场应追的完整接口。下方实线只覆盖 CPU 上的图、实参和直接转换，后面仍有空白。](figures/gepath.svg)

这项实验有意让输入表达可控，适合问“一个具体操作交给这个转换器，它会引入哪些新读者”。至于“真实模型一定走到这条入口吗”，要带着相同输入去查实际后端。前一节从 Inductor 的最后一份图读到 `index_put`，这里则从一份明确还保留了 `index_add.default` 的图开始。不能把两张图首尾相接，画成一条虚构的流水线。

<a id="s12-8-2"></a>

### 12.8.2　为什么删了广播，图里还剩一个广播

把 `implicit` 的[实际记录](lab/README.md#data-air-json)按操作展开。初始有四个 `Data`，分别代表节点表、发送编号、接收编号与权重。下面的表只数某次直接转换带来的新增项。

| 进入的重载 | 新增项 | 可以沿哪一条边继续查 |
|---|---:|---|
| 第一次 `index_select` | 2 | 轴常量与发送侧 `GatherV2` |
| 第二次 `index_select` | 2 | 轴常量与接收侧 `GatherV2` |
| `sub` | 1 | 两张取回的表进入 `Sub` |
| `mul` | 2 | `Mul` 与其后的 `Cast` |
| `index_add` | 12 | 包含形状、类型、广播和对旧表的保护 |
| 汇合交付 | 1 | `NetOutput` |

四个输入加上表中所有增量，共 24 项。先回想 12.3 节，我们的隐式写法里根本没有显式的 `expand_as`。那一项 `BroadcastTo` 在哪里出现？

把每个输入重载的 `begin` 与 `end` 当作左闭右开的区间，在 `ge` 数组里切出对应的新增项。然后沿 [`index_add` 的实际转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L26-L62)读。这里根据底表和编号的形状拼出需要的尺寸，把源表广播到这个尺寸，再对底表安排 `TensorMove`，把得到的新输入交给 `InplaceIndexAdd`。这里的广播属于**归约入口对源表的准备**。它与一条边的权重应该乘到几个通道上，是两个问题。

```python
import json
from pathlib import Path
c = json.loads(Path("work/first/air.json").read_text())["cases"]
for k in ("implicit", "explicit"):
    part = c[k]
    for step in part["steps"]:
        a, b = step["begin"], step["end"]
        ops = [v["op"] for v in part["ge"][a:b]]
        assert ops == step["emitted"]
        if "BroadcastTo" in ops:
            print(k, step["target"])
```

显式版本才在 [`expand` 的转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L11-L23)处又出现一组 `Const` 和 `BroadcastTo`，新增项总数从 24 变成 26。删掉这一步，最后归约引入的那一项依然在。若团队已经花一周改写权重广播，却还在问“为什么最后的广播没有消掉”，应先沿输入边找清它的生产者。

![图 12-31　左边是权重从一列扩到两列。右边是归约接入前准备源表。即使两个目标形状都是 4×2，也要追到两份不同的输入。](figures/twoexpand.svg)

<details>
<summary>对照例题 · 沿一笔广播反查源操作</summary>

| 条件 | 结果与判断 |
|---|---|
| 权重写法 隐式 | 总数 24 项，含 1 项 BroadcastTo。 aten.index\_add.default 区间 \[11, 23) |
| 权重写法 显式 | 总数 26 项，含 2 项 BroadcastTo。 aten.expand.default 区间 \[9, 11) · aten.index\_add.default 区间 \[13, 25) |

</details>

还要为另一处转换留出正确性检查。本次的 64 位目的编号会在这个 `index_add` 转换入口改用 32 位。五个位置的本地编号当然可以表示。若把这张表换成大型分区之间的全局编号，必须先像第 10 章那样验证原始范围，必要时映射成可表示的局部编号。把合法性检查挪到转换以后，会先丢掉需要判断的高位。

<a id="s12-8-3"></a>

### 12.8.3　两个都是 24，最后一项却多接了一位读者

现在改为交付边消息。CPU 侧看到额外的 32 B 输出。在[第二轮转换记录](lab/README.md#data-air-json)里，`deliver` 的 GE 项数与 `implicit` 恰好都是 24。两者的末尾分别为

```text
implicit    NetOutput(InplaceIndexAdd:0)
deliver     NetOutput(InplaceIndexAdd:0, Cast:0)
```

这个 `Cast:0` 是哪一处类型处理？请沿 `inputs` 找回名为 `Cast` 的实际节点。它接的是 `Mul:0`，是边消息的来路。[乘法转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/mul.py#L28-L44)中有对返回类型的处理。同一份图里另一个 `Cast` 还服务于目的编号，两者要按生产者和端口分开辨认。

![图 12-32　只在 NetOutput 上加第二条输入。操作清单可以逐项相同，下游保留要求却变了。](figures/netoutput.svg)

<details>
<summary>对照例题 · 换一份 GE 交付记录</summary>

| 条件 | 结果与判断 |
|---|---|
| 路线 只交节点 | 24 项，NetOutput 输入数量 1。 InplaceIndexAdd:0。这是离线图。 |
| 路线 还要消息 | 24 项，NetOutput 输入数量 2。 InplaceIndexAdd:0、Cast:0。这是离线图。 |

</details>

这是向后端提交优化时很实用的回归对照。在只返回节点的版本中尝试缩短消息的寿命，再用仍然要求原始消息的版本挑战它。若所谓的优化对两个请求都删除了返回消息的来源，就要确认是否还有其他途径能为第二位读者重建结果。缺了这一项，未必是设备实现不够快，更可能是上一层把用户要求表达错了。

<a id="s12-8-4"></a>

### 12.8.4　给另外三类任务写出直接转换的边界

把同一份探针换到其他三类程序，能得到一组对照。表中的输入项数取自本次给转换器的 ATen 表达，没有沿用 Dynamo 的外层计数。

| 委托 | 交给直接转换的计算项 | 本次走到哪里 |
|---|---:|---|
| 八点频域滤波 | 15 | 第一项 `_fft_r2c.default` 的直接转换抛出未实现 |
| 四点残差、参数梯度与损失 | 54 | 逐项完成，加上输入和输出共 142 项 |
| 四步末帧 | 16 | 第一项 `roll.default` 的直接转换抛出未实现 |
| 末帧另加历史 | 17 | 在相同入口停止 |
| 条件程序的第一个区域 | 6 | 仍在移位处停止，还没有走到布尔交付 |

频域先查[当前安装版本对应的直接入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/_fft_r2c.py#L4-L13)，递推程序查[循环移位入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12)。两者都有登记，实际调用抛出异常。在这份默认配置的合并分解表里也没有命中这两个具体重载。这里仍然有其他可查的方向，例如改写移位的表达、另设明确的库边界，或核查实际后端会不会在更早的阶段换掉该操作。第 11 章的固定四格环已经试过切片和预备编号两种输入。没有完成的转换不能把开头几个占位符的数量写进“成功图的规模”。

训练样本则要特别注明接口。这里用 `torch.func.grad_and_value` 对参数直接求导，交给 `make_fx` 的整个函数返回梯度和损失。对照组的 CPU 程序先交损失，外层再求参数梯度。将返回次序恢复一致后，两者都交出了 64.125 与 $(178.5,19.5)$。但前者是一段组合程序，后者有单独的前向与反向。拿 142 项与两次 CPU 函数进入次数做除法，得不到任何可用的后端比较。

<a id="s12-8-5"></a>

### 12.8.5　一份给设备同事的记录应该在哪里留白

最后把第 3 章的完成时刻真正接回来。以条件程序为例。我们在 CPU 上观察到了 `_local_scalar_dense`。若一份昇腾请求也确实走到[当前扩展的对应实现](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/common/LocalScalarDenseNpu.cpp#L14-L34)，这里可以看到取当前流、同步流以及从设备取回标量的操作。这给我们一项具体假设，等待可能发生在读取判断条件时。还缺的证据同样具体，真实编译程序是否保留了这条分支、实际走到哪个重载、前面排队的任务何时完成。

[设备试验程序](lab/device.py)把每份请求从 `entry`、`prepare`、`submit` 记到 `ready` 与 `checked`。输入放置和首次准备单列。以请求名包住实际调用与等待，之后再取回结果复核。这里为了查错，设备路线采用同步作为明确的就绪观察点。它会干扰重叠，不应直接拿这段程序的吞吐量评判在线系统。

- 在 NVIDIA 环境，先对照 [Nsight Systems 的追踪说明](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，用标记、主机调用与对应流上的设备活动建立联系。若两次变换在不同的流上，保留交付处的等待关系。
- 在昇腾环境，取得[框架与设备活动](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/ascend_pytorch_profiler/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md)以后，再查[框架与设备关联的处理](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/analysis/prof_view/_trace_view_parser.py#L71-L105)。队列信息与关联标识影响一项框架调用怎样接到实际任务。若只有一张主机时间表，不填设备开始和结束时间。

[八种请求的定位索引](lab/README.md#data-map-json)按请求保留了输入摘要、交付范围、观察阶段、执行信息以及待补的设备列。同一份样本有 CPU 捕获、降低、实际执行三项，另有单独的直接转换记录和两条待采硬件路线。标本的接口发生变化时会单独说明，例如条件样本给 GE 的只是一段前缀。索引只用来找原件，不能替代原图。

![图 12-33　同一份请求在各层的证据范围。图内实线连得上主机程序，设备活动一栏没有数据。下一项投入是补哪一组观测？](figures/platform.svg)

当前环境中 CPU 的立即执行和编译路径都实际跑过，安装包中的 TorchAir 转换器也按上述边界逐项调用。设备查询返回 −8020，未取得 NPU 真机活动，也没有 CUDA 真机数据。把没有测的那一格写成 0，会把一项待调查的成本误当成已经消失的工作。

<a id="s12-9"></a>

## 12.9　把改写意见写成一次可以重跑的评审

<a id="s12-9-1"></a>

### 12.9.1　第一次计时为什么没有第三行

回到网格程序。前面手算的例子只有四条边。它适合判断哪一个数读错了，很难替应用团队判断在哪个规模值得投入。于是准备了三组输入，各做三种编译版本。

- `short` 沿用隐式广播，交状态表。
- `long` 显式写出 `expand_as`，同样交状态表。
- `expose` 保留隐式广播，向外再交消息表。

还保留一条立即执行的 `eager`，与 `short` 交同一份答案。第三组很简单，2,048 行、16 个通道、8,192 条边。可是第一次试验没有完成第三组。前两组完成以后，接下来出现了 `FailOnRecompileLimitHit`。

先别把它记成“大输入编不动”。还没收到第三组全部时延，如何判断是规模、某一种返回方式，还是我们搭试验的方法出了问题？

回到[最小对照](lab/limits.py)。把后端换成第二节那个只记录图、执行 `gm.forward` 的对象，不做机器代码生成。三种形状全部缩到手边能验算的例子，分别使用 4、6、7 条边。每个形状还是三种编译写法，固定 `dynamic=False` 与 `fullgraph=True`。构造函数如下。

```python
from fields import mesh
def make(expand, keep):
    def call(x, i, j, w):
        return mesh(x, i, j, w, expand, keep)
    return call
fns = [make(False, False), make(True, False), make(False, True)]
assert len({id(f) for f in fns}) == 3
assert len({id(f.__code__) for f in fns}) == 1
```

创建了三个函数对象，却是从同一个 Python 代码对象构造的。捕获是否可复用还取决于这一调用满足哪些条件，比如选择哪条程序分支、输入尺寸怎样。不能以为每取一个新的闭包对象，就有了一份独立的编译环境。

看[九次请求的记录](lab/README.md#data-limits-json)。第一组全部通过，后端收到三张图。第二组到第六张。第三组只到第八张，最后一次在后端收到图以前失败。只将组与组之间的捕获状态重置，九次都通过。整个过程没有用到 Inductor 代码生成。

![图 12-34　在九个位置上逐个标记记录后端是否收到了图。下排仍是同一份 Python 代码，只在新一组开始以前重置捕获。](figures/limit.svg)

<details>
<summary>对照例题 · 让形状之间共享或重置捕获状态</summary>

| 条件 | 结果与判断 |
|---|---|
| 在新形状开始以前重置 关 | 后端收到 8 张图。 4 条边的双输出 ok · 6 条边的双输出 ok · 7 条边的双输出 FailOnRecompileLimitHit |
| 在新形状开始以前重置 开 | 后端收到 9 张图。 4 条边的双输出 ok · 6 条边的双输出 ok · 7 条边的双输出 ok |

</details>

对照[当前版本的缺省值](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/config.py#L60-L83)、[缓存限制判定](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/cache_size.py#L169-L187)和[触发异常的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/convert_frame.py#L1676-L1702)。这里有特定范围与累计范围的不同限制，本次诊断点明的是 `recompile_limit`，值为 8。我们遇到的现象可以在小输入、无代码生成的条件下重现。此时就已经有理由先修试验，不能用它推断第三组的设备容量。

[正式计时程序](lab/measure.py)在每一组形状开始以前重置 Dynamo 捕获状态，不在计时范围里重置。要回答的是“对这种已经准备好的输入，哪条热态路径值得继续测”。如果业务问题是连续到达的不同形状能否稳定共存，就必须保留原来的到达次序和缓存压力。那是第 15 章要做的另一项实验。重置不能用作解决在线重编译的通用建议。

<a id="s12-9-2"></a>

### 12.9.2　三个规模，先给每一列写清交付物

这里所有组都固定 CPU FP32、int64 编号。第一组就是前面的五行手例。后两组每一行收到四位后续邻居的消息，越过末尾时回到起点，目的编号排在一起。节点数据与边权由确定的小整数构造。第二组和第 3 章的一份测试具有相同的节点数、边数和通道数，但消息函数不同，不拼接两章的绝对时延作结论。第一组到第二组也同时改变了通道数和布局规模，不能把差异只归给边数。

在 AArch64 Linux 上将计时进程限定到一个逻辑 CPU，框架使用一条线程。输入、编号、参考结果在计时前准备。每种实现各记第一次实际调用，再交错预热五轮。正式计时 41 轮，每轮随机打散四条路线。三种规模分别连续执行 20、10、3 次取单次平均，每次都从同一输入重启。停止计时后逐项检查本段最后返回的完整结果。代码记录、调度诊断和 profiler 放在另一次运行里，不在这个区间内。

从[第一轮进程](lab/README.md#data-latency-json)取各自的热态中位数，统一以微秒为单位，按十进制四舍五入到小数点后两位。表中的 `expose` 需要额外交付，特意单列。

| 节点、边、通道 | 立即执行 | 编译隐式 | 编译显式 | 编译并另交消息 |
|---|---:|---:|---:|---:|
| 5、4、2 | 12.26 | 17.85 | 17.83 | 18.53 |
| 64、256、16 | 22.14 | 19.47 | 19.65 | 20.19 |
| 2,048、8,192、16 | 349.69 | 61.43 | 60.38 | 64.62 |

第一行中，完整捕获并产生融合计算，仍没有赢过立即执行。第二、三行才有继续调查相应编译路径的理由。有人看了最后一行，打算把所有隐式广播都改为显式，理由是 60.38 小于 61.43。还缺两步。

第一步，取同一轮的差。最后一行显式减隐式的 41 个差值，中位数为 −0.21 微秒，显式更快的轮次为 23。第二步，[换进程重排](lab/README.md#data-latency-json)，中位数为 −0.12 微秒，显式更快的轮次为 21。中等规模的同轮差甚至从约 +0.238 变成 −0.103。对这样接近的数据，先不要制定全局替换规则。小样本里相同的生成计算体是一条额外的反证，若要说明大样本也生成了同样的程序，应当另取大样本的生成体核对。

![图 12-35　左边按规模对照相同的状态交付。右边只看显式减隐式的配对差，不拿两个中位数的差充当同轮胜负。](figures/clock.svg)

<details>
<summary>对照例题 · 先选交付，再看配对差</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 一，边数 8192，与编译隐式相比 显式扩展 | 编译隐式 61.430，对照 60.377 微秒。 对照减编译隐式，配对差中位数 -0.2100 微秒。更快 23 / 41 轮。两份请求的交付相同。 |
| 进程 二，边数 8192，与编译隐式相比 显式扩展 | 编译隐式 61.570，对照 61.700 微秒。 对照减编译隐式，配对差中位数 -0.1200 微秒。更快 21 / 41 轮。两份请求的交付相同。 |
| 进程 一，边数 4，与编译隐式相比 显式扩展 | 编译隐式 17.849，对照 17.825 微秒。 对照减编译隐式，配对差中位数 -0.0255 微秒。更快 21 / 41 轮。两份请求的交付相同。 |
| 进程 一，边数 8192，与编译隐式相比 额外交边表 | 编译隐式 61.430，对照 64.623 微秒。 对照减编译隐式，配对差中位数 3.3500 微秒。更快 15 / 41 轮。多交 524288 B。 |

</details>

现在把“另交消息”放回去。第三组多交 $8192\times16\times4=524288$ B。两次进程相对 `short` 的同轮差中位数约 +3.35 与 +1.75 微秒。这个对照评估的是变更返回要求的影响。它没有单独隔离写内存的时间，不能用 524,288 B 除这个差就宣称测到了带宽。返回协议还可能改变缓冲安排和代码生成。

<a id="s12-9-3"></a>

### 12.9.3　什么时候可以把首次编译成本收回来

从[首轮原件](lab/README.md#data-latency-json)看大输入的 `first_us`。这组恰好先调用隐式编译程序，观测到约 617,874 微秒。立即执行第一次约 503 微秒。若只为预算讨论，暂时假定以后每次都能维持两条路线各自的热态中位数，$N$ 次请求中，有一次首调用、$N-1$ 次热态调用。

$$
T_{\rm compile}=617874+(N-1)\,61.43,\qquad
T_{\rm eager}=503+(N-1)\,349.69 .
$$

按这份估算，后续每次能追回约 288 微秒，约两千一百多次以后才有希望覆盖首调用差额。这个数没有包括进程初始化、图形状变化和在线排队。更重要的是，这一组不是新进程的第一份任务。同一进程里已经执行过其他形状，也可能复用已有的底层编译资源。

只看最小组的首调用就能发现顺序影响有多大。第一个进程先编译显式版本，第一次约 4.82 秒。第二个进程先编译需要交出边表的版本，第一次约 4.81 秒。首次调用和之后的调用没有相同的准备条件。若下一次审批针对偶尔运行一次的实验，必须让每个候选都从约定的进程和缓存状态独立启动，再把模型加载及真正交付计算在内。

<a id="s12-9-4"></a>

### 12.9.4　把四类程序交给下一位工程师

我们最后给前面四类任务各冻结一份可以推翻结论的请求。详细脚本与字段见[重放手册](lab/README.md)。这里先把决定能不能继续的条件说清楚。

| 任务 | 必须对齐的量 | 应当保留的负例 |
|---|---|---|
| 网格更新 | 原始边序、目的重复、非零底表、输出与有效梯度 | 删除当前零权重边，结果相同但第四个参数失去 −17 |
| 频域滤波 | 通道与频点次序、复数步幅、原始长度、输出误差 | 两种输入都给五点频谱，省略长度使九点结果缩成八点 |
| 物理约束训练 | 残差、标量损失、参数梯度、跨图输入 | 截断曲率支路，64.125 不变，漏交 117 |
| 多步模拟 | 成员身份、有效步数、历史是否交付、停止条件 | 按首次分支把下一次请求也强制走两步 |

第一行还有一笔容易漏掉的梯度。边 3 的两个差值为 $(1,-2)$，当前权重为零。去掉它，状态表逐项一样。[另一份训练探针](lab/meaning.py)给目的位置 3 一份上游 $(-3,7)$。这条边的权重梯度本应为 $1\times(-3)+(-2)\times7=-17$。按当前非零值先行筛选，实际回收到原始四项中的最后一个数却是 0。用第 9 章的判断，稀疏关系的存在与当前数值不等价。只在本节测过前向正确，还不能把一个新规则推给训练。

![图 12-36　每条路线都给候选一个必须经受的条件变化。哪一项不相符，就先沿那一列回查最早丢失的信息。](figures/contracts.svg)

至此可以回复开篇的设备算子建议。当前已经能证明重复目的编号仍在实际工作中。我们也知道在这份生成程序里，单看名字或调用数不能把其中的代价拆出来。应当先在目标平台拿到与真实请求关联的图、活动和完成时刻。若现有实现已经把取数与计算并到同一处，把它们拆开做成一个更快的孤立归约，还可能重新引入边表。若实际大量等待的是主机上的下一步判断，就应当先查图边界。只有重复累加确实位于用户等待的路径上，且保留全部交付和导数的候选能减少这段等待，才有足够依据进一步投入。

<a id="s12-10"></a>

## 12.10　实验课　交一张能复核的追踪表

<a id="s12-10-1"></a>

### 12.10.1　给每一个数字写上它的单位

先拿[定位索引](lab/README.md#data-map-json)，选择一条自己有兴趣的路线。不要先抄结果，试着从它的输入摘要、返回要求和 `source` 指针找到原始记录。键后的 `#` 表示从哪一项开始看。若路线在转换处停止，填失败位置。若没有设备活动，填待采条件。

按[实验手册](lab/README.md)准备环境。在章节包 `ch12` 下用一个新目录先做不需要编译本地 C++ 的部分。完整试验另开新目录，启用 CPU Inductor、计时和重放。

```bash
python lab/run.py trial

python lab/run.py full_trial --lower --timing
```

**第一轮，从四条边中选一条。** 建议选第 1 条。沿[前端记录](lab/README.md#data-capture-json)的源位置、目标、实参和使用者，找出它跟第 0 条在哪里碰到同一个地址。查[实际调度记录](lab/README.md#data-mesh-json)，写出这一地址从哪一个整数指针得到。把其中一个编号改到位置 4，再去看重放的第二份输出。

**第二轮，保留相同的输入，换读者。** 在 `implicit`、`explicit` 和 `deliver` 中，每次只改变一件事。先预测返回表、显式分配、融合后分组数和真实进入次数。给每个预测写下能推翻它的字段。再到[另一层的输出边](lab/README.md#data-air-json)复核，引入第二位读者后是否还能沿用旧的存活判断。

**第三轮，换一个会让旧判据失效的任务。** 可以选一张有 34 个调度单元的频域图，也可以选一份损失只有一个数、生成前向却返回三项的训练程序。交两份报告，一份写只看前端最容易犯的错，一份写查过执行记录以后允许提出的最窄结论。

**最后交给下一位工程师。** 写清一个尚未排除的解释。例如，多出来的 `BroadcastTo` 会不会在后面的图优化中与其他工作合并？给它配一个仍然能检验返回要求的输入、一处需要采集的实际位置，以及试验支持相反结论时自己准备撤回的建议。

<a id="s12-10-2"></a>

### 12.10.2　练习

**1　两次读取的身份证。** 交换 `send` 和 `receive` 两行的执行顺序，变量仍各自指向原来的输入。哪些结果应该变，哪些不应变？若改成把减法的左右操作数交换，位置 2 的新值是多少？

**2　删一个维度。** 只取前两条边，将权重从 $[2,1]$ 压成 $[2]$，差值仍为 $[2,2]$。这时隐式广播还可以运行。算出实际消息与位置 2 的结果。为什么原来四条边的测试反而更容易发现这项错误？

**3　重复写入。** 一个候选把最后一项 `index_put` 的累加标志改为假。另一位同事只用目标不重复的输入和全零底表检验。为什么两种条件都要换？写出两个能分别暴露问题的样本。

**4　统计单位。** 两份记录中，第一份有 6 个前端计算节点、2 个调度单元、一次计算函数进入。第二份有 5 个前端计算节点、2 个调度单元、一次计算函数进入。仅凭这三个数能否断定两份计算相同？从本章找两个相反的例子。

**5　什么时候签收返回结果。** 用户允许覆盖输入，还要返回位置 2 的动态窗口。你只拿到程序返回时的完整张量、形状、步幅与偏移。给出一项额外操作就能暴露 12.4 节中错误路线的方法。若业务改成要求不可变快照，原判据应该如何改变？

**6　频点与时间。** 频域输入有 11 个实数，末轴保留前 3 个频点，随后要逆变换为原始长度。应补成多少个复数位置？省略原长会得到几个位置？能否从 `ir_post_fusion` 有外部调用推断这里发生了 Python 图中断？

**7　哪一项被计算了两次。** 看到 `op0: FallbackKernel` 与一项依赖它的 `MultiOutput`，工程师按两次库函数记账。你准备向他要哪三个字段？什么情况下包装中一个调用点确实会运行两次？

**8　冻结一条支路。** 把 12.6 节的 $b$ 改为 1，$a$ 改为 −0.5。重新算损失、两个完整梯度，再算被截断的 $a$ 梯度。若两边都成功编译，哪一项检查最先应该失败？

**9　哪条路径被走了几遍。** 依次传阈值 1.5、1.5、0.5、1.5，假设三个区域都已准备好。第一次更新后位置 1 恒等于 1。记录后端会看到多少次区域执行？按本章每个区域的前端计算数，总共经过多少项？能否据此得到设备时延？

**10　只交历史，不另交末帧。** 将 12.7 的第二份请求改为仅返回 $[4,4]$ 的历史，允许调用方自己取最后一行。输出的逻辑字节比以前少多少？能否保证包装少建一份同样大小的存储？若调用者会原位修正最后一行，应该新增什么约定？

**11　移动等待位置。** 一项昇腾试验在主机判断是否继续以前出现很长的同步。有人建议把判断紧挨着前一个设备调用，重新测量后，另一段程序的延迟变短了。如何设计反证，确认用户真的提前收到最后结果？

**12　重编译与到达分布。** 一份程序的首调用约为 600 毫秒，热态 60 微秒，立即执行总是 360 微秒。若同一种程序只会被调用 1,000 次，忽略其他费用，哪条路线成本小？若程序每 500 次要为新签名重新付一次首调用费用，单看总请求超过 10,000 次是否足够？

<a id="s12-10-3"></a>

### 12.10.3　解答与复查

**1**　仅交换两次独立读取的先后，程序位置和时间线可能改变，读到的各行与计算结果应相同。交换减法左右则让每条消息反号。位置 2 得 $(10,20)+(9,18)+(14,32)=(33,70)$。只比两次取数的形状、执行次数和输出尺寸会看不见区别。

**2**　权重 `[1,2]` 现在对齐的是末轴，即两个通道。第一条成为 $(-9,-36)$，第二条成为 $(-7,-32)$，底表加回后为 $(-6,-48)$。正确答案是 $(-13,-30)$。当四个权重直接对齐两个通道，尺寸不符会提前报错。两条边恰好等于通道数，数值反例更加必要。

**3**　若只有一条消息 6，目标底值为 10，累加应得 16，覆盖会给 6。这能隔离保留底值的责任。再取底值 0，两条贡献 6 和 −2 都去同一行，要求 4。覆盖接口未承诺合并重复写入，不能把某一次碰巧最后写入的数当作固定答案。两种测试分别检查旧值和多份贡献。

**4**　显式与隐式广播分别为 6 与 5 个前端计算，当前生成体去掉探针标记后相同。另一对可以取显式广播但只交节点，与隐式广播并交消息，前端仍为 6 和 5，后者增加一张输出。要查输出使用者、包装及实际写入，三个数字不足以区分两次比较。

**5**　返回后只把原输入的 `x[2,0]` 加 100。动态窗口应从 −13 变为 87。仍为 −13 的版本没有满足这一项。若约定是更新前的快照，它从开始就应为 10，修改后仍为 10。若规定返回更新完成时的静态快照，才应该保持 −13。必须写清快照属于哪一刻。

**6**　原来的单边表示应有 $\lfloor11/2\rfloor+1=6$ 个位置。保留 3 个以后再补 3 个，省略长度则按 $2(6-1)=10$ 返回。外部调用本身可以在包装中按计划执行，不要求回到 Python 做业务选择。另查 `fullgraph` 试验、分段记录与实际执行边界。

**7**　先看两项各自的 `node.kernel`，再看包装的调用表达式，最后查同一份输入下 profiler 中的直接子事件。一个调用点若在两次循环中各执行一遍，或者同一张图服务两次请求，就对应两次执行。反过来，一项静态分支在这次请求里也可以完全没有被走过。

**8**　四项残差为 $2.5,0,-2.5,-8$，平方均值 19.125。完整梯度为 $(-97.5,-10.5)$。切断后 $a$ 只收到 $(2.5\times(-1)-2.5\times1-8\times8)/2=-34.5$。应当在编译前用真实损失的参数扰动，或用完整解析式否决。编译前后相符不等于它们各自对准了用户目标。

**9**　前缀运行四次，第二步运行一次，立即结束的分支运行三次，总共八次区域执行。按前端项数是 $4\times6+1\times4+3\times1=31$。其中没有计算框架外的条件消费成本，也没有给出图内各操作的融合、等待和时间关系，无法得出时延。

**10**　独立末帧是四个 FP32 数，所以接口少交 16 B。新的布局可能允许直接将最后一帧写到历史末尾，也可能还需要同样宽的内部缓冲。必须看新包装和寿命。若调用者希望修正末帧却保持历史原样，就需要独立存储或约定复制。若希望改动反映在历史中，则要保留共享关系。

**11**　同时标记请求到达、设备提交、条件首次可读、最后一个必要的消费者完成以及真实交付。保持输入轨迹、步数和最终校验完全一致，观察前一个区间是否多承担了相同等待。跨流保留事件依赖，另测无探针版本。若只看到某段计时缩短而交付分布未改善，就应撤回提速结论。

**12**　1,000 次立即执行共 360 毫秒。编译路线约 $600+999\times0.06=659.94$ 毫秒。若每 500 次重新支付一次，平均每次只算首调用分摊就有 1.2 毫秒，已经超过 360 微秒。总请求多不能弥补单一签名复用次数不够。真实缓存里还要核对不同签名是否能共享已有编译结果。

<a id="s12-11"></a>

## 12.11　本章总括　当一个名字消失以后

回到上篇留下的那一次调用。请先遮住屏幕上的操作名。你还能指出哪一个输入决定写入地址，哪一个使用者迫使中间结果必须保留，以及这次到底是谁在等吗？

我们把一张三项的编号表交给同一份程序。只改一处，读数从 $19/9$ 变成 $4/3$。顺着形状和实参，找到了生成函数正在读取的那根整数指针。到这里，关于“按行累加是不是已经不需要”的争论有了答案。这项工作仍然在影响结果。至于值不值得为它另写一个设备核，现有证据还不能从整段时间中单独认出它的代价。

再把这一章的四份程序放回桌上。网格藏起了两张取回的表，保留了取数的地址。频域图保留了变换调用，把计算交给了别的实现。损失程序把两个用户没有要求返回的输入留给了后来的反向。多步计算中，有一个数自己几乎不占地方，却能让主机决定设备下一步做什么。

它们可以用同一张白板图来审查。

![图 12-37　图上只有三个交接点。请你补上每一处交出去的东西，再把最后一个要用它的读者画回来。](figures/closing.svg)

**先从结果往回画。** 读数属于谁，哪一笔旧值要保留，哪一项梯度必须回来，哪个位置决定停止。画到这里，才知道一份改写有没有资格参加比较。

**再从程序往前走。** 前端交给后端什么，后端给运行时什么，运行时在这份输入上实际完成什么。每换一次表示，都用实参、返回值和依赖重新辨认刚才那笔工作。名字消失时查它去了哪里，名字变多时查新增的是计算、描述还是另一个读者。

**最后把秒表放到交付处。** 若程序仍要等待未完成的任务，或者只是把工作移到图外，一张更短的清单不能替用户提前拿到结果。

现在只改变一个条件。不给网格接收者总数，试着从边表中取最大编号再加一。原来只是被读取的一项数据，忽然要决定下一张表有多少行。若最后一行恰好没人送消息，这个数还答得对吗？如果它还没有从设备回来，前端又凭什么继续构造后面的程序？下一章，我们从这一行能在立即执行中跑通的 Python 开始追。

**每张图都是一次交接留下的记录。找回这项工作从哪里来、交给谁、何时才算交完，就不会因为一个名字消失而丢掉整条路。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [篇首导读](../README.md) · [下一章](../ch13/README.md)
