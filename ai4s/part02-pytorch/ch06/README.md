# 第 6 章　从 ATen Dispatcher 到 torch_npu 的执行路径

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [PyTorch 与计算框架](../README.md) · [上一章](../ch05/README.md) · [下一章](../ch07/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

<details>
<summary>本章目录</summary>

- [6.1 保留旧表，再加四条消息](#s6-1)
- [6.2 沿着声明找到机器生成的那一段](#s6-2)
- [6.3 Dispatcher 究竟选了什么](#s6-3)
- [6.4 把两个 copy_ 分给不同的责任人](#s6-4)
- [6.5 前向已经完成，谁还在等那四个下标](#s6-5)
- [6.6 同一份输入到了 CUDA](#s6-6)
- [6.7 回到昇腾，补齐那条缺失的证据](#s6-7)
- [6.8 同一项更新，为什么到了图里又多一个 TensorMove](#s6-8)
- [6.9 把工单交给真正能改变终点的人](#s6-9)
- [6.10 实验课　接手一份缺失上下文的报告](#s6-10)
- [6.11 本章总括　从操作名走到这一次请求](#s6-11)

</details>

你要评审一个昇腾网格模型的优化提案。报告附了两张截图。一张在 `index_add` 下面圈出两次 `copy_`，另一张显示 `index_add_` 在 `PrivateUse1` 下没有直接登记。作者建议补一份原位内核，消除两次复制和一次可能的 CPU 回退。

你会批准吗？先向对方要一个数。**上一步留下的 10，在这次调用之后还要不要有人能读到？**

![图 6-1　从一份报告中分出三个需要独立证明的判断。先选一个最便宜的反例。](figures/report.svg)

本章从这份旧表出发，跟着同一组重复目的走过算子声明、生成代码、分派表、反向图和设备接口。最后把准备编号的时间加回来，重新决定由谁接这份工单。你将亲自处理一个棘手的情况，截图上的两项观察可以同时成立，建议的改法却依然通不过验收。

<a id="s6-1"></a>

## 6.1　保留旧表，再加四条消息

<a id="s6-1-1"></a>

### 6.1.1　从网格接收消息的地方切一刀

回到上一章的 103 号网格。它已经积累了 10，又收到 6 和 0。这里输出的是累计值，所以不再除以有效条数。换一次局部编号，把 103 安排在第 2 行。服务会把更新后的状态交给下一步，同时留着上一步的状态给另一位读者比较变化量。

为什么把一次累加单独拿出来研究？在 [MeshGraphNets](https://arxiv.org/abs/2010.03409) 一类网格模型里，一份节点表示可以参与多条连接的更新。边上产生的消息还要回到节点，许多消息可能对应同一个接收者。看 [NVIDIA PhysicsNeMo 的 MeshGraphNet 实现](https://docs.nvidia.com/physicsnemo/26.05/_modules/physicsnemo/models/meshgraphnet/meshgraphnet.html)，可以沿处理器找到聚合方式的配置。具体模型还要做特征更新、非线性变换与残差连接。我们只抽出按接收行求和的部分，另加一份不可提前覆盖的历史状态，构造可逐项核对的框架请求。

在熟悉的稠密矩阵乘法里，给出一块输出区域，通常能由行列位置预先划分计算。这里，第 $e$ 条消息应当修改哪个位置，要读一项输入 `index[e]` 才知道。两次请求的张量尺寸完全相同，一次所有目的都不同，另一次所有消息都拥向同一行。第一篇里这叫工作分布变化。到了这里，它直接影响哪一次写入会与别的写入争用同一个地址。

设节点表有五行，每行两个特征。第二个特征特意选了不同的数，以便区分行和列。消息的两列使用与底表相同的通道顺序。下面所有下标从 0 开始。

| 消息序号 | 目的行 | 贡献向量 |
|---:|---:|---|
| 0 | 2 | $(6,1)$ |
| 1 | 2 | $(0,-3)$ |
| 2 | 3 | $(2,4)$ |
| 3 | 3 | $(-5,3)$ |

先手算第一对。第 2 行从 $(10,20)$ 开始，收到第一条消息变成 $(16,21)$，再加第二条，得到 $(16,18)$。如果把最后一条消息加到未经更新的底表上，就只剩 $(10,17)$。第 3 行从 $(7,11)$ 先走到 $(9,15)$，最后到 $(4,18)$。其余三行必须逐项保持原样。

![图 6-2　沿两条进入同一行的箭头依次更新，最后检查从未收到消息的第 4 行。](figures/messages.svg)

<details>
<summary>对照例题 · 先预测未更新的那一行</summary>

| 条件 | 结果与判断 |
|---|---|
| 消息倍率 1，送入条数 4 | 送入 4 条，倍率 1。 行 2 \[16, 18\] · 行 3 \[4, 18\] · 行 4 \[8, 9\] |
| 消息倍率 3，送入条数 4 | 送入 4 条，倍率 3。 行 2 \[28, 14\] · 行 3 \[-2, 32\] · 行 4 \[8, 9\] |
| 消息倍率 1，送入条数 0 | 送入 0 条，倍率 1。 行 2 \[10, 20\] · 行 3 \[7, 11\] · 行 4 \[8, 9\] |

</details>

用 $X$ 表示旧表，$S$ 表示源消息表，$I$ 记录目的行。`dim=0` 表示按行选目标，`alpha` 表示所有本次消息统一乘的倍率，默认为 1。对一个具体行 $j$，约定可以写为

$$
Y_j=X_j+\alpha\sum_{e:\ I_e=j} S_e.
$$

倍率只作用于消息。若这一步把 `alpha` 改成 2，第 2 行应当是 $(22,16)$，绝不能把刚算出的 $(16,18)$ 整体翻倍。没有消息的行更容易检验这一点，倍率怎样变都必须等于原值。

```python
import torch
from request import batch, serial
x, i, s = batch()
y = torch.index_add(x, 0, i, s)
assert y.tolist() == [[1, 2], [3, 4], [16, 18], [4, 18], [8, 9]]
assert torch.equal(y, serial(x, i, s))
assert torch.index_add(x, 0, i, s, alpha=2)[2].tolist() == [22, 16]
```

[输入与参照](lab/request.py)只有很短一段。它把张量换成 Python 列表，按原始边序逐项更新。用小的整数值和 FP32 是为了让本章这些和与乘积都能精确表示，先隔离覆盖写与别名错误。稍后遇到设备并行次序，再把浮点的影响带回来。

<a id="s6-1-2"></a>

### 6.1.2　三种写法，三位付账的人

现在把一份旧表、一个和它共享存储的视图 `alias`、一块提前填了 −7 的独立缓冲 `b` 放到桌上。让三种实现各从完全相同的新输入开始，不能把上一轮改写过的张量喂给下一轮。

```python
import torch
from request import batch
for kind in ("new", "write", "out"):
    x, i, s = batch()
    alias = x.view_as(x)
    b = torch.full_like(x, -7)
    if kind == "new":
        y = x.index_add(0, i, s)
    elif kind == "write":
        y = x.index_add_(0, i, s)
    else:
        y = torch.index_add(x, 0, i, s, out=b)
    assert y[2, 0] == 16
    assert (y is x) == (kind == "write")
    assert (y is b) == (kind == "out")
    assert alias[2, 0] == (16 if kind == "write" else 10)
```

第一种通常称为函数式调用。调用者交出 $X$，得到一份新结果，原来的读者仍可继续使用 $X$。第二种名称多了一个下划线，表示原位更新。写入权限来自调用者。第三种把另一片可写地址作为 `out` 交给框架，指定结果应放到哪一块现有缓冲里。为了让结论单纯，`b` 的大小、类型、设备事先就正确，且与输入都不重叠。

![图 6-3　逐行比较调用者保留的旧视图与返回结果。只看最右边一列会漏掉什么？](figures/alias.svg)

<details>
<summary>对照例题 · 返回值一样时，调用者还能读到什么</summary>

| 条件 | 结果与判断 |
|---|---|
| 写入契约 新表 | aten.index\_add.default · 返回 16，旧视图 10，缓冲 -7。 调用后版本依次为 0、0、0。 |
| 写入契约 原位 | aten.index\_add\_.default · 返回 16，旧视图 16，缓冲 -7。 调用后版本依次为 1、0、1。 |

</details>

再给每个对象加一个观察量。PyTorch 普通张量带有版本计数器。框架能观察到的许多原位操作会使版本增加。共享普通视图的读者会看到版本一起变化。它记录写入历史，无法恢复旧值。[两次独立实验之一](lab/README.md#data-trace-json)中，三个对象的初始版本都为 0。下表取调用刚结束时的值。

| 写法 | `alias[2,0]` | `b[2,0]` | `x`、`b`、`alias` 的版本 | 返回对象 |
|---|---:|---:|---|---|
| 函数式 | 10 | −7 | 0，0，0 | 新对象 |
| 原位 | 16 | −7 | 1，0，1 | `x` |
| 指定 `out=b` | 10 | 16 | 0，1，0 | `b` |

对象身份可以用 `is` 问。首地址可以用 `data_ptr()` 比。第五章已经见过，首地址不同仍可能在同一块存储里重叠。第三个问题是版本有没有变化。最后一个问题才是值。若有人把结果复制回旧地址，随后又把值恢复成原样，最后的数值相等也不能抹掉期间发生的写操作。`_version` 是内部诊断量，本例用它解释机制，生产接口不应依赖所有张量、所有变换都精确加一。

<a id="s6-1-3"></a>

### 6.1.3　用一个还活着的读者否决改写

让比较程序先保留 `x[2:4]`。旧表第 2 行第一列 10，新表同一格 16，变化量应为 6。现在试试提案里最省事的一行修改。

```python
from request import batch
x, i, s = batch()
previous = x[2:4]
current = x.index_add_(0, i, s)
assert current[2, 0] == 16
assert (current[2, 0] - previous[0, 0]).item() == 0
```

同一块存储上，两位读者都看到了更新后的值。于是结果表逐元素正确，变化量却从 6 变成了 0。只需这四行数据，就足以否决直接替换。假如服务只保留两行旧值，可以探索先拷贝这两行再接管底表。若仍有人需要完整旧表，或者旧表还参与反向，前提又变了。

![图 6-4　沿时间线标出比较程序实际读取的时刻。取得切片和读完旧值相隔一次更新。](figures/witness.svg)

暂时记下两个决定。保留原输入是这份服务的要求。要不要为此显式调用一次复制，留给具体实现判断。分配新结果后，完全可以设想某个实现只读旧表，直接把每行的最终值写进新表。要判断现成实现究竟怎样做，第一步是认准自己调用的那个操作。

<a id="s6-2"></a>

## 6.2　沿着声明找到机器生成的那一段

<a id="s6-2-1"></a>

### 6.2.1　一次搜索为什么找不到入口

如果你习惯在源码树中搜索 `Tensor::index_add_`，很可能先读到一个熟悉的数学实现，却找不到将 Python 方法接到该实现的那几行。PyTorch 的许多入口、注册和包装函数来自生成器。源码树里保存着生产这些代码的规则。在读展开后的长函数之前，先读它的输入。

ATen 提供 PyTorch 的核心张量操作。可以把一个操作的 schema 看成框架里各组件共同遵守的声明，记录名字、重载、参数和返回值、可见的修改以及别名约束。别名在这里指两个引用可能指向同一份数据。试着让本机的三个操作对象各自打印自己的声明。

```python
import torch
ops = torch.ops.aten
variants = (ops.index_add.default, ops.index_add_.default, ops.index_add.out)
for fn in variants:
    print(fn._schema)
assert variants[1]._schema.is_mutable
assert not variants[0]._schema.is_mutable
```

读第一列就能避开一个搜索陷阱。Python 里的 `torch.ops.aten.index_add.default` 对应 Dispatcher 的 `aten::index_add`，默认重载的内部名字为空。`aten::index_add_` 是另一个操作名。`aten::index_add.out` 把 `out` 作为前一个名字的显式重载。查 API 时该不该带下划线，查表时是否带 `.out`，决定了你拿到的是哪条记录。

| Python 的调用 | 供查表的名称 | 声明中应当重点看的位置 |
|---|---|---|
| `x.index_add(...)` | `aten::index_add` | `Tensor self` 与新返回的 `Tensor` |
| `x.index_add_(...)` | `aten::index_add_` | `Tensor(a!) self`，返回 `Tensor(a!)` |
| `torch.index_add(..., out=b)` | `aten::index_add.out` | `Tensor(a!) out`，返回 `Tensor(a!)` |

`a` 是该声明内的别名集合标记。感叹号说明它会被修改。把返回值上的 `a` 向左连，指向谁，谁就是你需要向调用者解释写入影响的那一份。第三行连接的是 `out`。它没有承诺 `out` 的旧内容会保留，也没有承诺运算内部不复制数据。参数中还有 `*`，它后面的 `alpha` 要按关键字传入。这里的 `Scalar` 与另一份张量形式的逐边权重不是同一个接口，不能直接拿它传四个不同权重。

![图 6-5　用连线匹配声明中的别名集合。两条可写路径都返回带标记的张量，写入者相同吗？](figures/schema.svg)

打开固定修订的 [native_functions.yaml](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8374)，还能看见 schema 打印不出来的内容。`index_add.out` 标有 `structured: True`，有 CPU、CUDA、MPS 对应的实现名。函数式与原位形式各有一行 `structured_delegate: index_add.out`。这里的结构化生成机制，把一组操作共同的形状与类型检查、结果准备、进入具体实现的过程组织到一起。先留一个问题，看到委托给 `out`，运行时一定能看到一条嵌套的 `aten::index_add.out` 吗？

<a id="s6-2-2"></a>

### 6.2.2　先把大小定下来，再碰一格数据

把五行两列的底表、四个目的和四行两列的消息交给形状检查。输出有几行？索引最大为 3，出现过两个不同的目标，但答案是 5，因为所有旧行都是结果的一部分。若传 `dim=-2`，二维输入上应归一到第 0 轴。做这两项判断都不需要读每条消息的值。

先读 [TORCH_PRECOMPUTE_META_FUNC(index_add)](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L438-L447)。它按照输入维数处理负轴，把参数交给共用的检查过程，随后把处理过的轴号交给后面的计算。继续往上读 [index_func_meta_impl](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L379-L424)，在非标量输入上检查以下关系。

1. 索引需要合适的整数类型与秩。本例是一维。
2. 索引长度要等于消息在被索引轴的长度。四个目的恰好消费四行消息。
3. 去掉这个轴后，底表与消息的剩余形状必须相同。我们的两份特征宽度都是 2。
4. 输出形状与底表相同。若已经指定了输出，还要检查内部重叠和它与索引、源之间的重叠等条件。上一章解释过这类检查的能力边界。

试着删除消息的最后一个通道。即使你觉得一个值可以向两个通道广播，这个调用的形状检查也会失败。再考虑另一种失败，假设把最后一条目的从 3 改成 9。只看大小，这份输入与之前毫无区别。需要读索引值的范围检查无法由这份形状推断替你完成。

```python
import torch
from request import batch
x, i, s = batch()
assert x.index_add(-2, i, s).shape == (5, 2)
for j, v in [(i, s[:, :1]), (torch.tensor([2, 2, 3, 9]), s)]:
    try:
        x.index_add(0, j, v)
    except (RuntimeError, IndexError):
        continue
    raise AssertionError("invalid request accepted")
```

这个负例只在 CPU 上运行。设备上的非法索引可能中断异步队列，绝不要用正在服务的设备来探测。把形状错和下标错分开，还能帮编译人员判断某项检查能否提前。一个编译器能证明两表宽度相同，不代表它有足够信息证明未来每一帧的每一个接收者都存在。

![图 6-6　尝试只用形状信息拒绝两种坏输入。哪一个必须等到可以读取索引内容？](figures/meta.svg)

这里提到的 meta 计算描述实际计算之前的检查和输出准备。它也能服务于只有元数据的推演。遇到名字里有 `meta` 的函数，先看它被哪一条包装调用，不要以为只有创建了 Meta 设备上的张量才会用到这些规则。

<a id="s6-2-3"></a>

### 6.2.3　只生成这一家操作的代码

现在做一次后端研发人员常做、普通调用教程很少要求读者做的实验。把 wheel 中随附的 `native_functions.yaml` 和 `tags.yaml` 交给随包的 torchgen，挑出 `index_add` 这组结构化函数。分别请求 CPU、CUDA 和一个通用默认实现的函数定义与注册语句。无需重新编译整个 PyTorch。

```bash
mkdir -p view6
python lab/gen.py view6/summary.json view6
```

[gen.py](lab/gen.py) 中的关键选择只有两个。先把声明分组，取得带 `functional`、`inplace` 和 `out` 的同一家操作。再给 `RegisterDispatchKey` 指定目标后端的索引和所需产物。`ANONYMOUS_DEFINITION` 给出包装的主体，`REGISTRATION` 给出如何把操作名挂到包装上。上游[生成入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/gen.py#L1562-L1607)中可以看到这两种目标。我们只探索一个家族，未生成其余操作的整个编译单元。

作者环境中，随包声明、`gen.py` 与 `register_dispatch_key.py` 的逐文件摘要均与 PyTorch 修订 449b1768 对应文件一致。[实验摘要](lab/README.md#data-gen-json)保留了输入摘要和每项关键调用，两次运行的结果一致。打开生成的 `CPU.txt`，从文件底部的三条注册往上找。

| 入口 | 包装如何得到结果对象 | 检查之后调用什么 |
|---|---|---|
| 函数式 | 为计算准备新输出 | `op.impl(...)` |
| 原位 | 包装构造时接收 `self` | `op.impl(...)` |
| `out` | 包装构造时接收 `out` | `op.impl(...)` |

三个包装共享结构化 CPU 实现，给它的目的对象不同。原位包装没有先调用一遍 Python 函数式 API，也无需为了共享那个实现再按 `aten::index_add.out` 的名字查一次表。生成出来的 CUDA 包装也有三条注册。这是针对 CUDA 后端规则生成的文本，即使本机安装的是 CPU wheel 也能研究它，不能由此推断本机已编入 CUDA 内核。

![图 6-7　三条 CPU 包装收拢到同一个 impl。试把新输出、self 和 out 各放在最后一个实参的位置。](figures/generated.svg)

<a id="s6-2-4"></a>

### 6.2.4　第四份文件里缺了谁

同一次生成还写了一份较长文件名的文本，`CompositeExplicitAutogradNonFunctional.txt`。把它当作一种通用默认实现的名字先记下来。某些后端可以让框架通过已有操作组合出所需能力。这个键的适用范围以及与反向的关系，下一节会按真实分派表解释。

打开文件末尾，只有 `index_add` 和 `index_add_` 两条注册。原位包装的构造把输出与 `self` 联系起来。在主体里完成同一套 meta 检查以后，接着看到的是 `at::index_add_outf`。尾字母 f 是这条 C++ 调用名的一部分。查安装目录下 `include/ATen/ops/index_add.h`，这个函数把末尾的输出实参送入 `at::_ops::index_add_out::call`。这一次，程序会以 `out` 的身份再进入分派。

沿生成器核对两处。第一处[有意不生成默认的 out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L764-L782)。在这条生成规则下，函数式和原位可以由 `out` 实现，仍需要有实际的 `out` 承接工作。第二处[选择并构造 out 调用](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torchgen/dest/register_dispatch_key.py#L928-L953)。若有人误以为实现两个默认包装就足以自动得到第三个能力，可以追问实际写出发生在哪里。若每个入口都转给另一个入口，循环里没有一个真正做事的实现。

![图 6-8　比较生成的两条原位路径。左边直接进 impl，右边出现一个新的有名字的请求。](figures/relay.svg)

因此同一行 `structured_delegate` 可以解释两条不同的执行路线。接下来还缺一个选择器。当一个实际张量来到这里，谁决定用直接包装，谁又会得到这一份通用包装？

<a id="s6-3"></a>

## 6.3　Dispatcher 究竟选了什么

<a id="s6-3-1"></a>

### 6.3.1　先把两种“选”分开

想象你在实现一张查找表。纵向按完整操作名排列，横向是处理某类请求的键。落在格子里的函数负责这一层的工作。这个函数可以准备反向记录，可以更新版本，可以执行设备计算，也可以再调用别的操作。PyTorch 源码里常将登记到 Dispatcher 的函数叫作 kernel。读到这个词时，先看它在哪一层出现。一个 Dispatcher kernel 内部可能根本没有发射 GPU 任务。

为了让热路径查表足够简单，许多选择在登记时就已完成。这产生两个很不同的问题。

**登记时，这一格应当填什么？** 某个后端给操作登记了专用函数，也许还有一份面向多种后端的默认实现，甚至有一个适用于很多未实现操作的后端兜底。哪一个才能占据运行时表里的这个位置？

**调用时，这一次先查哪一格？** 当前输入在 CPU，程序可能还在记录梯度，外面可能包着一个追踪模式。框架需要按规则逐层处理。运行时会根据参数、当前线程状态和操作本身找出这次应该优先处理的键。

![图 6-9　把填表与查表拆开。固定 CPU 这一列，只改登记，格子里的函数会变。固定整张表，只改作用域，先经过的层也可能变化。](figures/table.svg)

[PyTorch 团队的 Dispatcher 说明](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/)与 [Edward Yang 的实现文章](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)对理解这张表很有帮助。实际排错还得回到使用中的版本，特别是哪些通用键覆盖哪些后端、哪条具体登记具有优先级。

<a id="s6-3-2"></a>

### 6.3.2　填表时，直接登记为何可以为空

在当前源码的 [OperatorEntry.cpp](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L352-L384) 找到 `computeDispatchTableEntryWithDebug`。先把范围缩小到本例的普通后端键。若这里有[直接登记](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L387-L405)，优先取它。否则按顺序检查对该键适用的别名键。别名键代表一类键，可以让一份实现覆盖多个运行时格子。这里的“别名”描述键的集合关系，与两只张量共享内存是两回事。

上一节的 `CompositeExplicitAutogradNonFunctional` 就属于这类。它可以给一部分后端提供组合默认实现，另行处理 Autograd，且不覆盖所有要求纯函数行为的后端。名字里的 NonFunctional 也不代表只有带下划线的操作会登记到它。刚生成的文件里同时有函数式和原位两条。

再往后才有 [backend fallback](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.cpp#L460-L470)。它是后端对未被更具体实现接住的请求所给的统一处理函数。具体做什么由后端决定。有的会报不支持，有的会把请求交给另一个设备，有的只做透传。`fallthrough` 特指可以跳过这一层继续向下的安排。看见 fallback 这个词，必须查被登记的函数体。

实际检查时，给同一个操作问两个问题。下面代码不加载昇腾扩展也能运行。普通 CPU 环境中可以先观察导入前的样子。

```python
import torch
name = "aten::index_add_"
key = "PrivateUse1"
direct = torch._C._dispatch_has_kernel_for_dispatch_key(name, key)
lines = torch._C._dispatch_dump_table(name).splitlines()
row = next((s for s in lines if s.startswith(key + ":")), None)
print(direct, row)
```

第一个查询检查指定键有没有直接登记，第二个取计算过的有效表。二者都是内部诊断接口。若打印出 `False` 和一行 `[default backend kernel]`，它们可以同时正确。只看第一个布尔值，会漏掉当前有效的默认实现。对本章的操作，下一步是看默认实现发出的 `index_add.out` 在那个后端由谁接手。

<a id="s6-3-3"></a>

### 6.3.3　调用时，键从哪里来

给一个普通的 CPU 浮点张量调用 `torch._C._dispatch_keys(x)`。在[本机的进程记录](lab/README.md#data-trace-json)中，可以读到 CPU、ADInplaceOrView、AutogradCPU、AutocastCPU。把 `requires_grad` 从假改成真，两个集合打印出来相同。那为什么关闭梯度后一般不会构造新的反向图？

要分三步拆开。第一，张量携带的是候选能力。第二，线程局部状态可以引入或者屏蔽某些键。比如这里 AutocastCPU 在排除集合中，不能只看它出现在张量上便推断发生了自动类型转换。第三，轮到某个包装时，包装逻辑自己还会判断是否有实际工作要做。[Autograd 生成模板](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/gen_variable_type.py#L604-L626)里就有是否需要梯度的检查。看见 AutogradCPU 这个名字并不能证明本次建立了反向节点。

在 [Dispatcher::call](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/Dispatcher.h#L775-L796) 中，先通过这个操作自己的 `dispatchKeyExtractor` 从参数提取键，再拿计算结果到 `lookup` 查表。追入 [getDispatchKeySetUnboxed](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L186-L199)，这里的 unboxed 表示入参还按具体 C++ 类型传递。将相关张量携带的键合起来，再考虑当前线程和操作自己的过滤条件。对普通的本例，可将[集合运算](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L24-L49)简记成

$$
K_{\mathrm{call}}=\big((K_{\mathrm{args}}\cup K_{\mathrm{include}})\setminus K_{\mathrm{exclude}}\big)\cap K_{\mathrm{mask}} .
$$

最后一项保留该次应该参与选择的键，尤其要跳过只需透传的项。这里没有要求读者自己实现键集编码，也不能把 Python 打印出的顺序当作调用顺序。实际的 [OperatorEntry::lookup](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/OperatorEntry.h#L182-L202) 按键集取分派表位置。没有可用实现还要进入相应的错误处理。

![图 6-10　候选集合、线程状态、操作掩码各去掉一类歧义。即使最后轮到 Autograd 包装，也要在里面再判断工作。](figures/keys.svg)

包装做完自己的部分后，如何请求更低层继续计算？如果重新从原封不动的候选集合开始，很可能又回到自己。`redispatch` 接受已经调整过的键集，以同一个操作继续走。读 [Dispatcher::redispatch](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/core/dispatch/Dispatcher.h#L835-L851) 可以看到它拿传进来的集合直接查找，并且这一段没有重新包一层普通的 `RecordFunction`。也就是说，程序内部经过几次选择，profiler 中未必有几层同名事件。

请把这里的重新分派与上一节另一件事区分开。默认包装调用 `index_add_outf`，进入的是另一个重载，要按那个重载的规则处理。这个差别稍后能在一份真实记录里看出来。

<a id="s6-3-4"></a>

### 6.3.4　亲手改变一格，观察重新分派

最好的检验办法是给自己登记的操作加三个记号。我们不替换 `aten` 的现有实现。[keys.py](lab/keys.py) 在独立进程里建立 `six_lab::route`，使用 [torch.library 的 with_keyset 入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L280-L302)让包装看到实际传来的键集。

先给它登记一个只做前向记录的 AutogradCPU 包装，再登记一种覆盖多后端的 `CompositeExplicitAutograd` 实现。它与前面的长名字属于不同的别名键。本实验只借它演示默认与直接登记的优先关系。两个内部实现都调用同样的数值计算，确定输出不会暴露它们之间的差别。下面是包装的关键动作，完整的前向限制、登记与日志见程序。

```python
import torch

def forward_probe(op, keys, x, i, s, events):
    if torch.is_grad_enabled():
        raise RuntimeError("forward only")
    lower = keys & torch._C._after_autograd_keyset
    events.append((str(keys), str(lower)))
    return op.redispatch(lower, x, i, s)
```

使用 `no_grad` 调用，包装拿到 `CPU, AutogradCPU`，过滤后传给同一操作的集合只剩下 CPU。内部记录落到了默认实现。然后**保持入参、线程作用域和包装完全相同**，只给这个操作再登记一项直接 CPU 实现。这一次，包装入口仍收到同样的两个键，传下去仍只有 CPU，内部记录却变成了专用实现。

![图 6-11　读两次实测日志。哪个集合变了，哪一个表项变了？把两张相同的输出盖住也能答。](figures/redispatch.svg)

<details>
<summary>对照例题 · 在相同包装下面更换实现</summary>

| 条件 | 结果与判断 |
|---|---|
| 为自己的算子直接登记 CPU 关 | DispatchKeySet(CPU, AutogradCPU) → DispatchKeySet(CPU) · CPU: registered at keys.py:7 \[default backend kernel\] · default implementation |
| 为自己的算子直接登记 CPU 开 | DispatchKeySet(CPU, AutogradCPU) → DispatchKeySet(CPU) · CPU: registered at keys.py:7 \[kernel\] · specific implementation |

</details>

[现场记录](lab/README.md#data-keys-json)同时给出表项和调用次序。它能回答为什么同样的键集在扩展加载前后可以跑不同的函数，也能帮助解释 `no_grad` 下仍可进入这个人为登记的包装。它没有为训练提供正确反向。生产算子需要单独遵守反向、视图、功能化和编译契约，不要把这个小包装作为训练实现。

<a id="s6-3-5"></a>

### 6.3.5　让已经编译的默认包装自己作证

教学算子说明了选择规则，回到真正的 `index_add_` 还要再迈一步。我们的 CPU 直接登记很完整，平常调用会走 CPU 的专用包装。有没有办法在同一台机器上把上一节生成的**通用默认路径**单独叫出来，看看它到底发出什么请求？

在当前 wheel 的 `include/ATen/ops/index_add_compositeexplicitautogradnonfunctional_dispatch.h` 中，可以找到这两个直接可调用的 C++ 入口。[default.cpp](lab/default.cpp) 给它们各接一层仅用于诊断的 CPU 操作。下面展示写入版本的核心。这个探针显式指定被研究的包装，包装内部发出的下一次操作仍由真实的 PyTorch 处理。

```cpp
namespace builtin = at::compositeexplicitautogradnonfunctional;
at::Tensor mutate(at::Tensor x, const at::Tensor& i, const at::Tensor& s) {
    builtin::index_add_(x, 0, i, s, 1);
    return x;
}
```

[编译与采集程序](lab/compiled.py)链接当前环境的 `libtorch_cpu` 与 `libc10`。CPU 张量、相同输入、无梯度，分别执行普通原位、指定默认原位和指定默认函数式。采集时打开 `capture_overload_names`，因为 [FunctionEvent 的 overload_name 字段](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/profiler_util.py#L560-L573)依赖这个配置。若只导出事件名，第二行看起来会像函数式调用。

| 试验 | 关键事件名 | 单独的重载名 | 下级出现底表复制 | 输出与输入同起点 |
|---|---|---|---|---|
| 普通 CPU 原位 | `aten::index_add_` | 空 | 否 | 是 |
| 指定默认原位 | `aten::index_add` | `out` | 否 | 是 |
| 指定默认函数式 | `aten::index_add` | `out` | 是 | 否 |

![图 6-12　把 name 和 overload_name 两列并起来读。圈出默认写入路径中第二次进入 Dispatcher 的那一步。](figures/compiled.svg)

<details>
<summary>对照例题 · 把 profiler 的重载字段找回来</summary>

| 条件 | 结果与判断 |
|---|---|
| 探针 普通 CPU 原位，显示重载名 关 | cpu → aten::index\_add\_ → aten::as\_strided → aten::scatter\_add\_ → aten::to · 旧对象读到 16，返回值 16。 |
| 探针 指定默认原位，显示重载名 关 | default → chapter\_six::write → aten::index\_add → aten::as\_strided → aten::scatter\_add\_ → aten::to · 旧对象读到 16，返回值 16。 |
| 探针 普通 CPU 原位，显示重载名 开 | cpu → aten::index\_add\_ → aten::as\_strided → aten::scatter\_add\_ → aten::to.dtype · 旧对象读到 16，返回值 16。 |

</details>

现在回看 [两次](lab/README.md#data-compiled-json)[独立构建](lab/README.md#data-compiled-json)。通用默认原位执行里，写入探针下面确实出现了带 `out` 的操作。默认函数式还要为新结果准备空间并复制底表。这与生成代码中两个包装如何选择输出相符。这个验证比只查模板多了一份运行证据，也有清楚的限度。我们主动选择了默认包装，传给它的是 CPU 张量。它无法证明某次 NPU 作业选中了这个包装，更无法证明那次作业发射了哪个设备任务。

我们已经能从一格登记缺失推到下一处该查谁。报告中的另外一张截图仍然没有解释。默认函数式出现的一次复制很好理解，额外的第二次又从哪里来？

<a id="s6-4"></a>

## 6.4　把两个 copy_ 分给不同的责任人

<a id="s6-4-1"></a>

### 6.4.1　先让两种观察工具各说一句实话

现在向写报告的同事要第一张截图的完整上下文。用的是什么设备？输入形状和步幅是多少？两次复制各自的直接父事件是谁？能不能在独立进程复现？我们先在 CPU 上把一个能产生这张截图的请求找出来，再讨论哪些推断能带去其他设备。

第一种观察工具是 `TorchDispatchMode`。它让我们在 Python 层观察实际来到这一层的操作对象，取得具体重载、参数和 schema。[社区调试示例](https://dev-discuss.pytorch.org/t/torchdispatchmode-for-debugging-testing-and-more/717)和[模式基类](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/_python_dispatch.py#L53-L87)说明了这类探针的用途。测试本章的操作时，先在上下文外创建输入，免得把构造张量的调用记到头上。

```python
from request import batch
from observe import Boundary
x, i, s = batch()
with Boundary() as log:
    y = x.index_add(0, i, s)
assert [v["func"] for v in log.trace] == ["aten.index_add.default"]
```

本次只收到一项。模式在自己的处理函数里向下转交，底层 C++ 实现调用的工作未必再经过同一个 Python 模式。模式只报告它看到的边界。要知道这一项的下面发生了什么，在一次全新的相同请求里关掉模式，改用带形状和内存记录的 CPU profiler。

```python
import torch
from torch.profiler import profile, ProfilerActivity
from request import batch
x, i, s = batch()
with profile(activities=[ProfilerActivity.CPU],
             record_shapes=True, profile_memory=True) as prof:
    y = x.index_add(0, i, s)
copies = [e for e in prof.events() if e.name == "aten::copy_"]
assert len(copies) == 1
assert copies[0].input_shapes[:2] == [[5, 2], [5, 2]]
```

展开[第一份事件记录](lab/README.md#data-trace-json)的 `runs.new.events`。`aten::index_add` 下面可以看到 `copy_`、`as_strided`、`scatter_add_` 等操作。输入已经在 CPU 上，为什么还有一次 `aten::to`？后面的排查会经常遇到这种名字。一个转换 API 可以在条件满足时直接返回已有对象。只凭 `to` 不能推出跨设备传输。这里甚至没有另一台设备参与。

![图 6-13　同一个输入分两次观察。模式只收到一项，profiler 给它多列出了几项子工作。](figures/tools.svg)

两次观察不应强凑成同一条逐事件日志。先检查底表、消息、索引、倍率、布局和结果一致，然后陈述每种工具实际说明的部分。若启用追踪本身改变了执行路线，应保留不带探针的数值参照与独立计时，再单独分析这种改变。

<a id="s6-4-2"></a>

### 6.4.2　第一份复制给从未收到消息的行

拿着 `copy_` 的两个形状去搜索 [index_add_cpu_out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1151-L1175)。函数接收 `self` 和 `result`。当结果与底表不是同一个张量对象时，先执行 `result.copy_(self)`。这里的 `is_same` 检查对象层面的同一性，不能随意改写成“凡是首地址相同就跳过”。有些不同的视图共用首地址，后续行距却不一样。

为什么这个实现先复制？把第 4 行想象成一位从来没接到消息的用户。下面的按索引累加一次也不会访问这行。如果结果最初是一块未初始化的内存，用户最后读到什么？即使第 2 行和第 3 行每次都收到消息，它们也需要原来的 10、20 和 7、11 作为起点。这条实现选择先备一份完整底表，再在目的存储上累加。

做两个只改一个条件的对照。换成已经填好 −7 的 `out=b`，结果空间早已分配好，仍然与底表不同。把索引和消息同时缩到零条，后面根本没有更新要做。下面是 [observe.py](lab/observe.py) 在本机的结果。范围指包围一次调用的 `request/...`，不含输入分配。

| 情况 | 底表复制次数 | 调用范围内净新增 CPU 字节 | 第 4 行 |
|---|---:|---:|---|
| 函数式 | 1 | 40 | 8，9 |
| 原位 | 0 | 0 | 8，9 |
| 已备独立输出 | 1 | 0 | 8，9 |
| 函数式，零条边 | 1 | 40 | 8，9 |

![图 6-14　沿空边请求进入实现。更新环节一次都不执行，仍然要交出五行结果。](figures/empty.svg)

表中第三行很重要。预分配解决了“结果放在哪里”，没有解决“第一次加之前那里应该是什么”。若只想消除本次 40 B 的新分配，输出池可以成为候选。若想消除整表复制，必须重新考虑如何计算每一行的最终值，或者证明能拿走底表的独占写权。

这里的 40 B 是结果有十个 FP32 元素。`copy_` 自身的新增存储为 0。若按同大小的源和目标估计逻辑读写量，可以分别列出读 40 B 与写 40 B，实际穿过缓存层次的流量仍需硬件计数器。把 0 B 独占分配直接翻译成零读写，会错过整个问题。

<a id="s6-4-3"></a>

### 6.4.3　第二份复制藏在边表的摆法里

上一章把两行九列的边表拆开取 `dst`。现在上游为了便于逐边写，把源和目的放在同一行，得到四行两列。若这是一张按行连续的 int64 表，取第二列时，合法的下标仍是 $[2,2,3,3]$，但相邻两项在存储中相隔两个整数。这是生产系统里很常见的一次布局改变。

为了把偏移和步幅分开，实验先让目的在第一列，第二列填 −1，整列从偏移 0 开始。单独改变步幅，保留相同逻辑数值。

```python
import torch
from request import batch
x, i, s = batch()
pairs = torch.full((4, 2), -1, dtype=torch.int64)
pairs[:, 0] = i
j = pairs[:, 0]
assert torch.equal(j, i)
assert j.stride() == (2,) and j.storage_offset() == 0
assert torch.equal(x.index_add(0, i, s), x.index_add(0, j, s))
```

源码中紧跟着底表处理的是 `auto index_contig = index.contiguous()`。当原索引已经紧排，可以沿用它。这次 `j` 的步幅为 2，必须整理成连续的四个整数。四个 int64 需要 32 B。回到实验的 `runs.gap.events`，现在第二次复制出现了。

![图 6-15　沿蓝格读出 2、2、3、3。整理成连续存储需要 32 B。](figures/stride.svg)

| 事件 | 直接父级 | 可见输入形状 | 解释 |
|---|---|---|---|
| 第一次 `copy_` | `aten::index_add` | 两个 $[5,2]$ | 新表取得旧值 |
| `contiguous` | `aten::index_add` | $[4]$ | 整理索引 |
| `empty` | `aten::empty_like` | 分配参数 | 为索引申请 32 B |
| 第二次 `copy_` | `aten::clone` | 两个 $[4]$ | 把四个下标排紧 |

现在把外层调用换成原位，再保留同一份有间隔的索引。底表复制消失，索引复制保留。换回函数式，把索引预先紧排，现象反转。两份复制的存在条件现在可以彼此独立地开启和关闭。

![图 6-16　只切换两个条件，得到零、一次或两次复制。读一次复制的两个格子，为什么不能合并成一种情况？](figures/copygrid.svg)

<details>
<summary>对照例题 · 控制两次复制的出现条件</summary>

| 条件 | 结果与判断 |
|---|---|
| 允许接管底表 关，索引步幅为 2 关 | 1 次复制，范围净增 40 B。 aten::index\_add 复制形状 \[5, 2\] |
| 允许接管底表 开，索引步幅为 2 关 | 0 次复制，范围净增 0 B。 没有这两项复制。 |
| 允许接管底表 关，索引步幅为 2 开 | 2 次复制，范围净增 40 B。 aten::index\_add 复制形状 \[5, 2\] · aten::clone 复制形状 \[4\] |
| 允许接管底表 开，索引步幅为 2 开 | 1 次复制，范围净增 0 B。 aten::clone 复制形状 \[4\] |

</details>

这也解释了内存表中的一个反常数字。`gap` 的外层仍然净增 40 B，`aten::empty` 记着 32 B，外面的 `aten::index_add` 独占列却只剩 8 B。32 B 的临时存储在范围结束前已经释放。在这棵事件树中，外层净额减去子项记账为 $40-32=8$。把 8 B 解读成“只申请了两个 FP32 输出”会和实际结果冲突。若为每个事件单独记正的申请，再去看何时释放，就能理解这份净额为什么不能直接给出峰值。

如果整个处理器连续多层使用同一张不变拓扑，最先值得试的是让生产者以适合读取的形式交付目的列，或者只在各层之外整理一次。若每层本就更新关系，或者这个中间表还要供另一位按边访问的消费者使用，应比较在两种布局之间转换的全程成本。把 `contiguous` 上移一行，截图里的复制是少了，任务未必变快。

<a id="s6-4-4"></a>

### 6.4.4　同样的入口，还会换一套内部循环

沿 [CPU 的分支条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1177-L1227)再向下走。对于本章非空二维数值表，轴在首端或末端、倍率为 1、索引为 Long、类型满足要求且其余形状相合时，可以把工作交给 `scatter_add_`。不是每次出现了 `index_add` 就必然走这个分支。

原始索引只有四项，如何让一个面向逐元素索引的操作知道两个通道都该送到同一行？把紧排索引看成 $[4,2]$，步幅设成 $(1,0)$。第 $e$ 行两个元素都从第 $e$ 个整数读取，逻辑上相当于 $[2,2],[2,2],[3,3],[3,3]$ 四行。第五章讲过的零步幅在这里正合适，索引只读，通道之间约定了相同的目的。

```python
import torch
from request import batch
x, i, s = batch()
j = i[:, None].expand_as(s)
assert j.stride() == (1, 0)
assert j.untyped_storage().nbytes() == 32
assert torch.equal(x.clone().scatter_add_(0, j, s), x.index_add(0, i, s))
```

只把索引换为 int32，或保留 int64 而让 `alpha=2`，再或给两张表各加一个前导轴、沿中间那一维更新，在本次[对照记录](lab/README.md#data-trace-json)中都会看到两次 `select`。读[另一路循环](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1229-L1269)，它先分别为结果与消息取一张样例切片，按维度步幅算字节增量，准备可重用的迭代器。随后根据索引逐次改变读写位置。两次 `select` 并不代表只处理了两条边。源消息单独换成转置后形成的非连续布局，本例仍然看到 `scatter_add_`。源张量不连续和索引不连续也不可混用。

![图 6-17　先在最左列选一个条件，只改它。中间列告诉你哪个分支会变，最右列给出应当查到的事件。](figures/branch.svg)

<details>
<summary>对照例题 · 给相同入口换一个条件</summary>

| 条件 | 结果与判断 |
|---|---|
| 单项变更 初始 | aten.index\_add.default，消息步幅 (2, 1) · aten::index\_add → aten::copy\_ → aten::as\_strided → aten::scatter\_add\_ → aten::to |
| 单项变更 int32 索引 | aten.index\_add.default，消息步幅 (2, 1) · aten::index\_add → aten::copy\_ → aten::select → aten::as\_strided → aten::select → aten::as\_strided |

</details>

有人会由此建议统一把所有索引压成 int32，理由是四个索引从 32 B 变成了 16 B。这个提案至少遗漏了一项成本。类型压缩也改变了当前 CPU 实现选择的算法，速度不能按索引字节比例外推。再把这个结论搬到 CUDA 或昇腾之前，必须先找到那边的分支。

<a id="s6-5"></a>

## 6.5　前向已经完成，谁还在等那四个下标

<a id="s6-5-1"></a>

### 6.5.1　从一次扰动找出反向的读取次序

假设编号团队接受了上节的建议，在更新前准备好一份连续索引。为了减少内存，又想在前向返回时就把它交给下一批。理由很充分，四个整数不需要梯度。现在我们要查的是**反向计算其他人的梯度时，会不会再读它们**。

先不用任何求导公式。设后面的网络送回一张与结果同形的表 $G$。其中第 2 行是 $(5,-2)$，第 3 行是 $(-3,7)$。它的意思是，在其他位置不动时，若第 2 行第一项增加一个很小的量，最后的标量目标会近似增加这个量的五倍。可以用一个线性读出把“近似”变成精确的例子，直接把每个输出乘以相应的 $G$ 再加起来。

现在只改变第 1 条消息的第一项。它在原输入里正好是 0，目的却仍是第 2 行。把它从 0 改到 1，倍率为 1 时，标量目标增加 5。第 0 条消息去的也是同一个目的，改变相同的分量，增加量同样为 5。前向把两条消息的贡献加在了一起，反向需要让两条消息都读到同一行的影响。**不要把 5 平分给它们。**

![图 6-18　从前向箭头的终点倒着读。重复的目的 2 让两条消息各自拿到完整的第 2 行。](figures/reverse.svg)

按原消息顺序，反向要读 $G$ 的第 2、2、3、3 行。对一般的实数倍率，结果为 $\mathrm{d}X=G$，$\mathrm{d}S_e=\alpha G_{I_e}$。下表是我们在本机得到的具体值。注意未收到消息的行对底表仍有梯度。

| 源消息 | 读哪行 | 倍率 1 的源梯度 | 倍率 2 的源梯度 |
|---:|---:|---|---|
| 0 | 2 | $(5,-2)$ | $(10,-4)$ |
| 1 | 2 | $(5,-2)$ | $(10,-4)$ |
| 2 | 3 | $(-3,7)$ | $(-6,14)$ |
| 3 | 3 | $(-3,7)$ | $(-6,14)$ |

```python
import torch
from request import batch, upstream
x, i, s = batch()
g = upstream()
y = x.requires_grad_().index_add(0, i, s.requires_grad_(), alpha=2)
dx, ds = torch.autograd.grad(y, (x, s), grad_outputs=g)
assert torch.equal(dx, g)
assert torch.equal(ds, 2 * g.index_select(0, i))
```

打开 [derivatives.yaml](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860)。`self` 对应 `grad`，`index` 标注为不可微。继续沿 `source` 那一行读下去，会看见 `grad.index_select(dim, index)` 和倍率处理。本例是非标量实数源，不需要走处理标量的分支。形状适配用到了 `expand_as`。在[实际反向探针](lab/README.md#data-grad-json)里，倍率为 1 时能看到 `index_select` 和 `expand`，倍率为 2 时又多出 `mul.Scalar`。

缩小调查范围的好处立刻显现。若前向按目的聚合很快，训练却在反向访问索引时遇到瓶颈，需要另查 `index_select` 沿重复下标读取时的行为。把前向写冲突的分析复制粘贴给反向团队，容易让他们优化错误的操作。

<a id="s6-5-2"></a>

### 6.5.2　一次写回相同数值的失败

让消息需要梯度。前向后，索引通过一个视图交到另一个组件。它“刷新”第一项，写回原来的 2。把这次刷新放在调用反向之前。

```python
import torch
from request import batch, upstream
x, i, s = batch()
y = x.index_add(0, i, s.requires_grad_())
i.view_as(i)[0] = 2
assert i.tolist() == [2, 2, 3, 3]
try:
    torch.autograd.grad(y, s, upstream())
except RuntimeError as err:
    assert "version" in str(err)
else:
    raise AssertionError("missing version check")
```

为什么还会失败？前向创建的 `IndexAddBackward0` 在这条路径上保留了索引。[SavedVariable 构造](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L42-L55)时记下版本。[解包检查](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L160-L194)会取数据此刻的版本与保存时的值对照。这里从 0 变成 1，检查失败。没有逐元素做相等比较。去读[原位与视图包装生成代码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/gen_inplace_or_view_type.py#L533-L551)，可以看见它向下重新分派，在相应的可写路径上增加版本。

这里有个调试上的微妙之处。`dir(y.grad_fn)` 列出的是这个反向节点类型所提供的属性名。存在 `_saved_index` 这个名字与它这一次是否真的持有索引，是两个问题。我们的 [grad.py](lab/grad.py) 另起一份无扰动的输入读取该属性，在需要消息梯度时检查存储起点，在只有底表需要梯度时检查它是不是 `None`。版本失败用未安装保存钩子的独立请求复现。保存钩子可以改变保存方式，源码中的版本检查也有相应条件，不能无意间用观测工具消掉问题。

![图 6-19　沿时间轴找出版本从 0 到 1 的写入。改变值与写回相同值产生同样的版本失败。](figures/version.svg)

<details>
<summary>对照例题 · 延长索引的有效期</summary>

**在反向前 写回同一个值**

版本 0 → 1，解包失败。 one of the variables needed for gradient computation has been modified by an inplace operation: \[torch.LongTensor \[4\]\] is at version 1; expected version 0 instead.

**在反向前 先保留独立副本**

源梯度第 0 行 \[5, -2\]，核对通过。

</details>

| 条件 | 何时改写原索引 | 本次结果 |
|---|---|---|
| 源消息需要梯度 | 反向前将首项改为 3 | 反向失败 |
| 源消息需要梯度 | 反向前把 2 写回 2 | 同样失败 |
| 前向传入索引的独立副本 | 反向前改原件 | 源梯度正确 |
| 只做一次反向且已经完成 | 完成后改原件 | 已得到正确梯度 |
| 只有底表需要梯度 | 前向与反向之间改原件 | 本次索引没有保存，底表梯度正确 |

最后一行要小心使用。程序在**构建前向时**已经让源不需要梯度。若图在前向时曾为其他请求保留某些信息，不能只看最后一次 `grad` 的实参便提前给缓冲池放行。保留图、重复求导或另一条分支都可能延长读取时间。上一章的“最后一位读者”在训练里可能远在反向，甚至属于下一次反向。

<a id="s6-5-3"></a>

### 6.5.3　为什么指定输出也可能当场失败

继续用无梯度实验里的三个变体，给底表和消息打开梯度。第一种函数式调用能得到刚才的结果。第二种直接对需要梯度的叶张量调用原位更新，本机构建在前向拒绝。第三种把独立缓冲作为 `out`，当前这个操作在参数需要梯度、梯度模式开启时也在前向拒绝。程序把两项错误和发生阶段分别记在 `order.leaf` 与 `order.out` 下。

一条规则不可能覆盖所有变体。叶张量是这里直接参与求导、没有上游生成操作的输入。若先从可微输入得到一个合法的新中间结果，再更新它，情形就与改写叶张量不同。即使它能通过前向，后面有无节点保存它仍是另一个条件。[Autograd 的原位检查说明](https://docs.pytorch.org/docs/2.10/notes/autograd.html)值得与上一小节的反例一起读。

```python
import torch
from request import batch, upstream
x, i, s = batch()
x.requires_grad_()
s.requires_grad_()
y = x.clone().index_add_(0, i, s)
dx, ds = torch.autograd.grad(y, (x, s), upstream())
assert torch.equal(dx, upstream())
assert torch.equal(ds, upstream()[i])
```

这个局部克隆保住了底表，并且能对原输入返回正确梯度。它仍然复制过完整底表。若性能报告只搜索 `index_add_` 这个名字，再把调用的时间与原函数式版本比较，克隆已经跑到统计范围外。一个看起来明显的收益，可能只来自改动了计时起点。

<a id="s6-5-4"></a>

### 6.5.4　功能化把写入搬到了哪里

很多编译变换倾向于处理输入输出显式的程序。若一条语句在原地址改写一个值，后续所有别名都可能观察到它。要安全移动一条读取语句，就必须先知道它读的是哪个版本。`torch.func.functionalize` 能把一部分原位操作改写成返回新值的操作，并处理调用者可见的修改。[接口文档](https://docs.pytorch.org/docs/2.10/generated/torch.func.functionalize.html)与[输入变更传播代码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1642-L1671)可以直接对照。

先看两件几乎相同的事。甲在本地建立副本后更新，乙直接更新调用者交来的输入。用 `make_fx` 记录算子级图，以下是从 [fx 字段](lab/README.md#data-grad-json) 摘取的调用顺序，省略参数名。

| 入口 | 变换之前 | 变换之后 | 调用者输入版本变化 |
|---|---|---|---:|
| 甲 | `clone → index_add_` | `clone → index_add` | 0 |
| 乙 | `index_add_` | `index_add → copy_` | 1 |

乙的最后一次 `copy_` 是在兑现原接口。函数返回时，调用者手里的底表必须已经被更新。若只验证返回值，删掉这次写回看不出问题。若在函数外再读一次输入，就能当场抓到。甲的外部输入从未要求改写，因此不需要这步写回。至于甲里面的 `clone` 是否能被后续编译器消除，要看再下一张图，单做功能化时它还在。

![图 6-20　变换后两条路径都有函数式累加。追到调用者手中的输入，判断谁还欠一次写回。](figures/fixup.svg)

<details>
<summary>对照例题 · 把末尾写回加到谁的账上</summary>

| 条件 | 结果与判断 |
|---|---|
| 原调用 局部副本，记录功能化后的图 关 | aten.clone.default → aten.index\_add\_.default · 实参版本增加 0，返回值与实参起点不同。 |
| 原调用 修改实参，记录功能化后的图 关 | aten.index\_add\_.default · 实参版本增加 1，返回值与实参同起点。 |
| 原调用 局部副本，记录功能化后的图 开 | aten.clone.default → aten.index\_add.default · 实参版本增加 0，返回值与实参起点不同。 |

</details>

还有一条值得保留的实际观察。乙在原程序里返回张量与实参同起点，记录下来的功能化 FX 图重放时，输入更新正确，但返回值来自写回前的新结果，两者首地址不同。若外部代码依赖“拿返回值再改一次，调用者的输入也跟着变”，只检验数值与版本仍然不够。不要把这份图的行为外推成所有编译前端的别名保证。

<a id="s6-5-5"></a>

### 6.5.5　前后两张图之间多出一个返回值

最后看一次为反向提前展开计算的例子。程序使用 AOTAutograd 的函数入口，为前向、反向各给一个记录图的回调。两个回调都返回可执行的图函数，用相同输入做一次求导。这里关注边界，未生成设备代码。

在 `aot.forward.code` 中，前向图的返回列表里有两项。一项是用户期待的更新结果，另一项是 `primals_2`。按图签名回查，它恰好是第二个参数，那四个整数。反向图接收这份索引和上游梯度，用 `index_select` 与 `expand` 得到源梯度。对三个前向输入，反向按顺序交回上游梯度、空位和源梯度。空位对应整数索引。

![图 6-21　把用户看得见的输出与前向图交给反向的保留值分开画。整数索引在两张图中分别承担什么任务？](figures/aot.svg)

在这个固定形状样例里，立即执行节点的 `_saved_source` 有值，AOT 图里 `expand` 的目标大小已经写成 $[4,2]$，跨图返回值里没有整张消息表。图上少传一份也是值得查的内存线索。但上层模型、其他节点和调用者仍可能保有它。要判断能否释放，需要看实际持有者和峰值时点。

先到这里。我们已经知道为什么保留的四个整数能改变训练正确性。要研究更深的求导与保存，第 7 章会把这个问题延伸到完整引擎。眼前还要完成一次跨后端核查。CPU 的复制和循环已经找到了，换到 GPU 以后还剩下哪些相同条件？

<a id="s6-6"></a>

## 6.6　同一份输入到了 CUDA

<a id="s6-6-1"></a>

### 6.6.1　带着问题读，不沿用 CPU 的答案

假如 GPU 团队收到工单，第一句建议是“把索引整理成连续后就不会再有 `clone`”。你现在有理由追问，具体针对哪一条执行路径？在 CPU 的例子里能看到无条件调用的 `index.contiguous()`，CUDA 同一位置是否也如此处理？

从 [index_add_cuda_out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459) 进入 [index_add_cuda_impl](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1158)。首先仍然是判断结果对象与旧表是否相同，再决定是否用旧表初始化。这个条件与刚才的 CPU 程序相似。接着遇到一项会改变后续整段推理的配置，是否启用了确定性算法。

在这份源码的确定性分支里，程序按更新轴构造索引列表，将索引转换为 Long，调用带累加的 `index_put_`，源消息与倍率相乘后作为更新量，然后返回。若输入本来是 Long，转换这一步未必新建索引。若使用的是这个分支，向下查普通路径的小索引阈值就解释不了这次请求。先记下进程设置与实际执行的操作，才能决定下一个文件该打开哪里。

在非确定性选项下的常规分支继续往下读。[准备工作](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1158-L1178)取当前流，记录索引是否连续。后面的模板会根据这个条件选专门的维度参数或更通用的偏移计算。你没有在这里看到与 CPU 那一行完全相同的强制整理。至于更上游是否已经做了整理，仍需向调用方查。只要漏了这一步，就可能给 GPU 团队提交一个只在 CPU 上成立的问题。

![图 6-22　先在确定性开关处选路，再问尺寸与索引布局。左边提前返回时，右边的阈值与本次请求无关。](figures/cuda.svg)

<a id="s6-6-2"></a>

### 6.6.2　索引有两种位宽

让四个目的仍用 int64 表示。你可能据此判断 CUDA 内核里所有下标计算都要用 64 位。现在把一份消息的位置算出来。假定更新轴是第 0 轴，一条消息有两个通道，源表步幅是 $(2,1)$。第 3 条消息第 1 个通道在源中的元素偏移为 $3\times2+1=7$。从索引里读到它要更新第 3 行，目的表该格偏移也为 7。

这里有两种整数。一个是用户存下的目标行号。另一个是内核用来计算存储偏移和遍历位置的整数。把用户的目的行压成 int32，无法保证一张跨度很大的视图能用 32 位偏移访问。反过来，一个小张量完全可能带着 int64 的目的行，同时用较窄的内部偏移运算。

看 [canUse32BitIndexMath 的三项条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1200-L1220)。结果表、源表、索引表都要接受判断。进入这一分支后，还能看到根据索引标量类型选择 `index_t`。用户值的类型与内部偏移类型在模板里分占两个位置。若前面三项不能同时满足，[宽偏移分支](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1254-L1275)会采用另一条更通用的大索引实现。

![图 6-23　把四个整数的存储、读到的目的行、最终元素偏移分开填写。更改元素间距会改变哪一项？](figures/width.svg)

在满足较窄偏移条件的普通分支里，再找 [numIndex 的比较](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1221-L1252)。这份代码以 16 为界，小于或等于 16 与大于 16 走向不同的内核家族。这里的 `numIndex` 是索引的元素数。两条边都指向行 2，仍要算两项。把原来的四项重复四次，得到 16 项，但不同目的仍然只有两个。再加一项得到 17，去重数完全不变。现在你能提出一个比随便扫一串二次幂更有针对性的设备试验了。

不要把 16 写成调参建议。它只用于定位这一修订中的候选实现，而且受前面路径条件限制。17 项多做了一条边，临界点的观测还应与邻近尺寸、每条消息的宽度和相同的目的分布一起解释。

<a id="s6-6-3"></a>

### 6.6.3　为什么要改变线程拿到的工作

用一张纸画出 $E\times C$ 个小格子。行是消息，列是通道。更新第 0 维时，每个小格都要找到目的行，再把自己对应通道的值加到那里。若 $E=4,C=2$，总共只有八次元素更新。

[小索引内核](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1012-L1039)在外面依次过索引项，把一项的目的读出来，里面让线程去处理切片中的元素。一条消息很宽时，同一个目的编号能在处理多个元素时复用。若切片只有两个元素，只靠切片内部就没有多少独立工作。四条边的例子适合校验语义，不能代表大图上 GPU 的忙碌程度。

[大索引内核](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1062-L1095)把源中的全部元素放到更大的遍历空间里，拿到一个线性编号，再把它拆成消息号与切片内位置。先看两种合法的枚举次序。假设仍是四条消息、每条两个通道，以下用它们来演算大索引内核的公式，实际四项未必会命中这个分支。

| 线性编号 | 先过完一条消息的通道 | 先过完同一通道的消息 |
|---:|---|---|
| 0 | 消息 0，通道 0 | 消息 0，通道 0 |
| 1 | 消息 0，通道 1 | 消息 1，通道 0 |
| 2 | 消息 1，通道 0 | 消息 2，通道 0 |
| 3 | 消息 1，通道 1 | 消息 3，通道 0 |
| 4 | 消息 2，通道 0 | 消息 0，通道 1 |

第一列拆分时除以通道数，第二列拆分时除以消息数。查[发射宏里的 innerSize](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1182-L1198)，分母根据模板布尔值切换。只读内核里的除法，没有回来看传入的是哪个数，会把第二种枚举算错。

![图 6-24　同样八格工作，写入每格被访问的线性编号。哪一种让相邻编号优先看同一条消息的两个通道？](figures/threads.svg)

选择哪一种与存储的行距有关。看 [indexShouldBeMajor](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1114-L1128)。它比较被索引轴的步幅和其他非单例维的步幅。以传入助手的二维几何为例，若切片之间相距 2，内部步幅为 1，会找到一个更小的步幅。若切片之间相距 1，就找不到正且更小的步幅。实际在进入判断之前还会折叠维度，通用模板也可能把次序固定，所以应该拿**进入这个分支时的输出几何**核对。尤其当函数式调用新分配了输出时，不能直接抄旧输入的步幅。

从这里可以构造两个互为对照的负载。一组保持边数不变，消息从标量扩到多通道，考察切片内部可并行的工作。另一组保持边数与通道数不变，把相同数量的更新从均匀目的换到少数热点行。前一组在问如何分配独立工作，后一组在问这些工作抵达地址以后是否争用。

<a id="s6-6-4"></a>

### 6.6.4　原子操作解决了哪一半问题

两条消息同时向一个结果元素加数。若都先读到 10，一边准备写 16，另一边准备写 12，最后只留下其中一个，就丢失了贡献。原子加法保证针对相应地址的读改写不会像这个例子一样互相覆盖。追到 [ReduceAdd](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L516-L527) 和上面的发射宏，可以看到普通 CUDA 路径中如何把原子加操作传给更新内核。

它没有规定所有浮点数按某一个固定的先后顺序相加。用两个可以在 CPU 上手算的 FP32 表达式看影响。$2^{25}$ 附近的正向浮点间隔已经大于 1。先把 1 加在这个数上，它可能消失在舍入中。先抵消两个大数，再加 1，答案又保留下来。

```python
import torch
a = torch.tensor(2.**25, dtype=torch.float32)
assert ((a + 1.) - a).item() == 0.
assert ((a - a) + 1.).item() == 1.
```

![图 6-25　上半图是覆盖导致的消息丢失，下半图是每一项都参加了却因次序不同而舍入。两类错误需要不同的测试。](figures/atom.svg)

这个标量例子只证明次序可能影响结果。若要说某个具体 GPU 调用在重复运行间出现差异，必须在那台设备上保留相同输入和配置并实际复测。[PyTorch 确定性选项](https://docs.pytorch.org/docs/2.10/generated/torch.use_deterministic_algorithms.html)说明了控制范围，[NVIDIA 的最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)也讨论了浮点验证。先用可精确表示的小整数找出漏加，再用真实范围的数比较误差和复现性。不能把覆盖写造成的一整条贡献丢失归咎于舍入。

这一节最能带去昇腾的是试验方法。先查提前返回的路径，再区分下标类型与寻址范围，让更新位置的分布、每条消息的宽度和布局分别变化。CUDA 的阈值、模板名和原子实现都要留在这份 CUDA 证据里。

<a id="s6-7"></a>

## 6.7　回到昇腾，补齐那条缺失的证据

<a id="s6-7-1"></a>

### 6.7.1　把扩展导入前后两张表并排放好

现在可以去查开篇报告里的第二张截图。先固定软件版本。读者的普通 CPU 进程与作者安装扩展的进程分开。后者在首次导入 `torch` 之前关闭设备扩展自动加载，先取一次表，再显式导入 `torch_npu`，不改变操作名，取第二次。一定要用新进程，没有必要尝试在已经加载的解释器中靠删除 Python 模块来撤销 C++ 注册。

| 构件 | 本次核查的标识 | 用来回答 |
|---|---|---|
| PyTorch | 2.10.0+cpu，449b1768 | schema、默认包装、CPU 事件与 CUDA 源代码 |
| torch_npu | 2.10.0.post7，3363ea59 | 实际注册与扩展源码 |
| op-plugin | 子模块 79a42714 | 操作适配、分支与 ACLNN 调用 |
| TorchAir | 子模块 05552ce1 | 随包转换器的具体输出 |
| CANN | 9.2.1 | 头文件与当前动态库符号 |

固定子模块很重要。主仓库的一个提交可以引用另外两个仓库各自的一次提交。把三者的主分支同时打开，看到的组合未必曾经一同发布。我们按[主仓库的子模块记录](lab/README.md#data-links-json)定位，再将随包转换器文件摘要与对应源文件比较。能直接查询的运行表以[本机现场记录](lab/README.md#data-backend-json)为准。

`PrivateUse1` 给外部设备后端预留了接入点，详见 [PyTorch 的设备扩展说明](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)。它是一项分派键，无法单靠这个名字区分所有可能注册它的厂商。本实验在指定进程里只显式导入所核查的昇腾扩展。下面将长文件名简写为登记类别。“空”表示本次表中没有这一行。

| 操作 | 导入前该键的有效项 | 导入后有直接登记 | 导入后该键的有效项 |
|---|---|---|---|
| `index_add` | 组合默认 | 有 | `RegisterNPU.cpp` |
| `index_add_` | 组合默认 | 无 | 组合默认 |
| `index_add.out` | 空 | 有 | `RegisterNPU.cpp` |
| `index_select` | 空 | 有 | `RegisterNPU.cpp` |
| `segment_reduce` | 空 | 无 | `VariableFallbackKernel.cpp` |

![图 6-26　比较两个直接查询都返回假的操作。一个已有组合默认，另一个落在后端兜底项上。](figures/nputable.svg)

<details>
<summary>对照例题 · 对照直接登记与有效表项</summary>

**ATen 名字 index\_add\_，回到导入扩展之前 关**

PrivateUse1 直接登记 无 · registered at /pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutogradNonFunctional\_0.cpp:11811 \[default backend kernel\] · AutogradPrivateUse1 registered at /pytorch/torch/csrc/autograd/generated/VariableType\_4.cpp:19698 \[autograd kernel\]

**ATen 名字 index\_add，回到导入扩展之前 关**

PrivateUse1 直接登记 有 · registered at ../torch\_npu/csrc/aten/RegisterNPU.cpp:34993 \[kernel\] · AutogradPrivateUse1 registered at /pytorch/torch/csrc/autograd/generated/VariableType\_4.cpp:19698 \[autograd kernel\]

</details>

注意最后一行。第五章按行归约时我们用过 `segment_reduce`。如果现在有人提议把 `index_add` 都替换成行归约，光看 CPU 上的读写形态还不够。这个版本里，两条请求对当前分派表的要求已经不同。真实模型还有可能经由图转换或另一套领域库执行，不能直接给所有行归约判定一个统一的设备结果。

再看导入前后的一处变化。函数式调用原来就有可用的默认项，为什么扩展加载后换成专用登记？因为该操作有更具体的后端实现。原位形式仍沿用默认项，也就给了 6.3 节实验一个用武之地。**同一份默认包装没有变，但它发出的下一次请求，现在有了新的接收者。**

<a id="s6-7-2"></a>

### 6.7.2　沿着 out 走进插件

给一个普通稠密 NPU 张量调用 `x.index_add_`。假定按立即执行处理，上层包装没有替换操作，分派到了刚才那张表的 PrivateUse1 行。现在按已经收集的三份证据走一遍。

第一份是实际表项。`index_add_` 对应 `RegisterCompositeExplicitAutogradNonFunctional_0.cpp` 的默认实现。第二份是同版生成文本和已编译 CPU 探针。原位默认包装把目标关联到 `self`，作形状检查，向 `index_add.out` 发起请求。在当前简例中无需额外代理输出。第三份又回到实际表项，`index_add.out` 在 PrivateUse1 上有真正的专用登记。

![图 6-27　用实线标出已查到的表项和源码，用虚线标出一次目标设备请求仍需确认的交接。](figures/chain.svg)

这条链已经足以推翻“没有直接原位登记就必然由 CPU 算”的推导。它还没有证明某台机器某次运行走完了链上的每一步。比如实际输入可能是某种包装张量，编译器可能重写操作，代理输出和运行时条件也可能引入其他工作。把结论的边界画在这里，后面的排查就能有明确起点。

现在看插件的[实现清单](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2708)。沿完整名字寻找，可以定位函数式、命名维度和 `out` 对应的 `acl_op` 与 `op_api` 支持项。不要把另一个带有 `_npu_` 前缀的同名相似操作混进来。从分派表里的 `RegisterNPU.cpp` 到这里，已经跨过一层生成的后端适配。本章没有拿到本机实际生成的整份扩展注册源文件，不能只凭清单宣布它在每次调用中选了哪一种适配。下面分别读两个候选实现，给出可区分的观察点。

在 [OpAPI 的 index_add_out](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52)里，先做兼容检查，随后核对去掉更新轴后的形状，检查输出。如果结果与 `self` 不同，就把底表复制到结果里。接下来的调用把 `result` 同时放在待更新表和输出位置。也就是说，传给 ACLNN 的第一个张量已经准备好旧值。

沿原位默认包装来的请求若最终在这里看到相同的对象，这次条件复制可以跳过。沿显式 `out=b` 来的独立缓冲若不同，就得先获得初值。现在你知道在适配层要记录什么了。除了 `shape`、`stride`、格式与偏移，还要分清 `result` 和 `self` 的对象关系。只看两者尺寸都等于五行两列，无法预报这条条件。

<a id="s6-7-3"></a>

### 6.7.3　为什么不能从两段源码数出设备复制次数

接着读同文件的[函数式实现](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L54-L77)。这里先准备一份结果空间，传给 `EXEC_NPU_CMD` 的实参列表里，`result.copy_(self)` 这段表达式出现了两次。有人会立即把截图的两次复制解释为这里的两个文本位置。

先做三次核对。截图里的两个 `copy_` 是不是一样大？若一个形状为 $[5,2]$，另一个为 $[4]$，这两处拿相同底表的表达式就解释不了第二份。截图究竟采自哪个后端和哪个重载？真实 CPU 的两次复制在完全没有这个插件参与的情况下已经复现。最后，`EXEC_NPU_CMD` 是宏。某段表达式在源码参数表里出现几处，经过展开以后在哪些条件下被求值，求值产生几个实际设备任务，分别需要不同层次的证据。

![图 6-28　从实参表达式追到宏展开，再查主机记录与设备活动。在哪一栏才有根据回答真实传输量？](figures/macro.svg)

查看[命令宏的选择处](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L485-L493)，它会根据任务队列配置选择不同实现。在 [V1 分支](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L343-L381)中，参数可传给日志、缓存检查和类型转换，缓存命中还可能提前离开。在 [V2 分支](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L410-L453)中，参数先交给另一层保存，部分工作在后续任务中进行。若要精确回答“一个有副作用的参数实际求值几次”，需要检查当前构建预处理后的源码，观察真实配置和命中路径。在没有这些条件时，连主机表达式的执行次数都不宜用文本计数替代。

有一条可以立即交给插件维护者的复核建议。调查是否可以先把结果初始化单独求值，再传递一个没有额外写入的变量。验收必须同时包含旧输入、别名、边界形状、队列不同路径、缓存命中与未命中，再核对实际复制活动和请求时间。若原路径没有重复搬运，或改法改变了异步参数的持有期限，就不能以“源码看上去写了两次”为由宣称获得了收益。

<a id="s6-7-4"></a>

### 6.7.4　找不到 ACLNN 接口时，究竟退到哪儿

回到 `index_add_out` 的第一步。读 [DO_COMPATIBILITY](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L94-L119)。它检查两个函数地址，一个按操作名查，另一个给操作名加上 `GetWorkspaceSize`。若任一个不可得，设备的限制还会改变下一步。只接受 ACLNN 的条件下可以直接报错。在允许另一种实现的情况下，宏使用调用方提供的备选表达式。这里给的是 `acl_op::index_add_out`。

去读[这份 ACL 适配代码](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L24-L53)。它能看到整数转换、源广播和名为 `InplaceIndexAdd` 的命令。再看[输出准备](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/aclops/IndexAddKernelNpu.cpp#L57-L78)，还有复制、格式匹配和必要的中间处理。这些都属于昇腾适配代码中的选择。沿这条箭头走，你还没有进入 PyTorch 的 CPU 兜底函数。

![图 6-29　把兼容检查与 Dispatcher 兜底画在不同的起点上。缺少哪一种东西会走到哪一条分支？](figures/compat.svg)

若两个入口都可以解析，继续核对 [aclnnIndexAdd](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnIndexAdd.md) 的调用约定。本章查看了本机 CANN 9.2.1 的 `include/aclnnop/aclnn_index_add.h` 第 24 至 32 行。用自己的话写下两步所需的材料。

| 阶段 | 调用者要交什么 | 接下来获得什么 |
|---|---|---|
| `aclnnIndexAddGetWorkspaceSize` | 底表、轴、索引、消息、倍率、结果描述与输出参数 | 所需工作空间大小与执行器 |
| `aclnnIndexAdd` | 工作空间地址和大小、执行器、流 | 调用状态，实际完成另按流验证 |

这里的工作空间是实现需要的临时资源，不能与已经分配的结果表混算成一份。看[宏在未命中时如何安排工作](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L379-L404)，只有需要的大小非零，才走对应申请分支。执行调用还携带了流。另一个[队列分支](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/op_api_common.h#L449-L477)里也能沿转换、工作空间和执行器继续查。接口有两个阶段，不意味着 profiler 每次都会有两条时间相同的事件。缓存、任务队列、异步返回和记录粒度都会影响看到的形态。

[backend.py](lab/backend.py)使用 `ctypes` 载入本地 `libopapi.so`，查询上述两个符号，结果都是可解析。实验只查存在性，没有以伪造的设备数据调用它们。程序也保留了库和头文件摘要。它能反驳“这份库里缺少符号”的说法，却不能证明实际作业加载的是同一份库、插件查找顺序与探针完全一致、限制条件已满足或者工作空间为零。要算工作空间的代价，至少要读到这次执行对相同形状和格式给出的大小及其生存期。

<a id="s6-7-5"></a>

### 6.7.5　真正的 CPU 兜底会留下什么

现在从另一端进来。若某个操作在 PrivateUse1 这一行确实落到了 [npu_cpu_fallback](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268)，先过[允许性检查](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35)。这份实现可以因配置不允许而报错。允许执行时有按操作名控制的告警，随后才调用 `at::native::cpu_fallback`。因此既不能把后端兜底表项一律记成“发生回传”，也不能把某一帧没有新告警当成“从未走过该路径”。

跟进 PyTorch 的 [CPUFallback.cpp](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/CPUFallback.cpp#L141-L162)。对于相应张量输入，它会准备 CPU 版本，替换装箱参数栈里的对应位置，把操作交给 CPU 键重新分派。所谓装箱，只是此时参数被放进通用的值容器，能够让同一个兜底函数处理不同的操作签名。对于标成可写别名的输入，还可能把修改后的内容写回。其他返回张量也有[送回目标设备的处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/CPUFallback.cpp#L317-L334)。

现在把 6.2 节的感叹号再看一遍。当请求在另一个设备完成时，框架仍要让原来的调用者看见约定的修改。一个别名标记不仅决定本地哪个对象能变，还可能决定跨设备回来时需要做哪一次写回。

![图 6-30　真正进入 CPU 兜底后的候选工作。先确认检查通过，再对齐数据去向、主机计算、回写与等待。](figures/fallback.svg)

一份值得采纳的回退报告，至少要把**该次调用身份与实际进入的函数**对上，再把**与之关联的主机工作、设备拷贝和等待**对上。对照同一输入的可用设备路径，并比较最终交付时间。若实际走的是默认包装接设备 `out`，就撤回“缺少直接登记导致 CPU 回退”的归因。若真的进入 CPU 兜底，还要判断这段往返是否位于瓶颈上。不能把整批所有主机与设备之间的传输全记到它名下。

<a id="s6-8"></a>

## 6.8　同一项更新，为什么到了图里又多一个 TensorMove

<a id="s6-8-1"></a>

### 6.8.1　先固定转换器收到的东西

到目前为止，我们主要沿立即执行的路径查表。现在上游把一段程序捕获为图，交给 TorchAir。还能不能拿刚才的分派表回答设备上最终会出现什么操作？

把职责拆开。模型先被捕获或变换成一份包含张量运算的图。FX 中一个 `call_function` 节点指向特定的操作对象，还带着参数和关键字。后端的转换器根据这些信息构造另一种图表示。GE 是昇腾图引擎，我们在这里观察供它继续处理的一份子图。后续图优化、编译、任务下发和设备执行尚未发生。

这几个阶段名字相近，所以本节给它们划一道实验边界。先在 CPU 上对 6.1 节同一份输入用 `make_fx` 记录调用。随后取出这一个调用的目标、实参与关键字，把占位输入映射到相同类型和大小的 GE 输入，再直接调用随包转换器。我们检查它写出的连接。它没有执行完整的 `torch.compile` 训练流程，也没有把 CPU 采集到的张量数据上传设备。

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from request import batch

def update(x, i, s):
    return x.index_add(0, i, s)

gm = make_fx(update)(*batch())
node, = [v for v in gm.graph.nodes if v.op == "call_function"]
assert node.target is torch.ops.aten.index_add.default
assert node.args[1] == 0
```

上面的检查有一个小小的价值。不要凭源程序中的下划线选择转换器。上一节讨论过的原位代码在功能化之后可能已经变成函数式节点和末尾写回。直接把源程序的名字拿来匹配转换器，恰好会错在最关心的那一个变体上。

![图 6-31　从 Python 到设备执行有四个观察位置。本次实验走到第三列，最后一列还缺什么材料？](figures/stages.svg)

<a id="s6-8-2"></a>

### 6.8.2　从最后一个节点向前找四条输入

打开[离线构图原件](lab/README.md#data-backend-json)中的 `routes.long.ge`。先跳到最后，不要从第一行开始数节点。最后一个节点是 `InplaceIndexAdd`，`axis` 为 0。它的四个数据输入按顺序是 `TensorMove:0`、`Cast:0`、`BroadcastTo:0` 和 `Const:0`。冒号后面的 0 表示取该节点的第 0 个输出。分别沿四条线向上走。

**第一条线接底表。** `TensorMove` 的输入是 `Data:0`，对应这次传入的 $[5,2]$ 底表。[转换器的最后几行](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L56-L62)先把它交给 `TensorMove`，再让原位操作作用到新输入上。外层 `index_add.default` 的调用者仍然有权读取旧值。现在图中用一个原位操作表达内部更新，必须把写入影响限制在合适的对象上。这个节点正位于旧表和写入者之间。

**第二条线接目的行。** `Cast` 读 `Data_1:0`。沿[索引处理分支](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L30-L46)可以看到该版本为这里的 GE 操作准备 int32 索引。原始四个下标很小，缩窄没有改变其值。若原始编号跨越多个大样本，适配器应先证明目标行值能用这种类型表示。不要把转换器在这一条路线上的处理，推广为整个 CANN、所有执行模式的统一要求。

**第三条线接消息。** 对齐 `source` 使用的形状来自哪里？读 [Shape、Gather、Pack 构造](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L48-L57)。对于更新轴第 0 维，取索引的长度 4。另一个轴取底表的特征宽度 2。`Pack` 给出 $[4,2]$，再交给 `BroadcastTo`。我们传进来的源本来就有这个形状。图中存在这个名字，仍不足以声称设备额外生成了一份物理消息表。也不能据此绕过框架入口的形状限制。

**第四条线接倍率。** [转换器入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L4-L29)按底表类型准备 `alpha`。本例取默认数值 1，最后一个输入来自常量。把常量数量与设备任务数对应起来是不可靠的。形状的两个选择位置也会用到常量，它们在图里承担的是另一种作用。

![图 6-32　按实测边依赖还原更新子图。先沿四条输入各走一遍，再决定哪一项工作只有运行期才能确认。](figures/ge.svg)

来做个精确的数量核对。三项 Data，三项 Const，两项 Shape，两项 Gather，其余 Cast、Pack、BroadcastTo、TensorMove、InplaceIndexAdd 各一。合计 $3+3+2+2+5=15$。第 4 章看到过这个节点数，现在你可以把每个节点重新放回来源上。这个数只描述本次直接构造的片段，甚至没有计入外层模型的输出封装。

<a id="s6-8-3"></a>

### 6.8.3　把一个条件换掉，看看哪条边改变

先保持所有数值不变，只把索引从 int64 换成 int32。再做另一份，只把轴 0 换成等价的 −2。接着用外部输出和原位两种入口试验直接转换。结果见[第二轮独立构图](lab/README.md#data-backend-json)。

| FX 请求 | 直接转换观察 | 最后一项更新如何读索引 |
|---|---|---|
| 函数式，int64，轴 0 | 15 个节点 | 从 Cast 读 |
| 函数式，int32，轴 0 | 14 个节点 | 从 Data_1 读 |
| 函数式，int64，轴 −2 | 15 个节点，输出轴为 0 | 从 Cast 读 |
| 指定外部输出 | 转换器报告不支持 | 未得到该子图 |
| 原位默认重载 | 转换器报告尚未实现 | 未得到该子图 |

从源码看，[显式 out 的转换函数](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L65-L77)直接抛出异常，[带下划线的另一个文件](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add_.py#L4-L15)也有登记，但函数体会报未实现。两份随包文件都核对过摘要。这里遇到了和分派表相似的陷阱。存在一个被登记的 Python 函数，至多说明可以找到调用入口，你还得看它真正做了什么。

![图 6-33　沿普通分派表和直接图转换各走一次。显式 out 在两个位置分别能得到什么证据？](figures/cross.svg)

<details>
<summary>对照例题 · 取出实际送给转换器的 FX 请求</summary>

| 条件 | 结果与判断 |
|---|---|
| 单节点输入 int64 | aten.index\_add.default · 15 个离线节点。最后一项更新的四个输入为 · TensorMove:0、Cast:0、BroadcastTo:0、Const:0 |
| 单节点输入 int32 | aten.index\_add.default · 14 个离线节点。最后一项更新的四个输入为 · TensorMove:0、Data\_1:0、BroadcastTo:0、Const:0 |

</details>

现在合上两个文件，只留这张表。你不能因此宣布“带下划线的模型全部不能编译”。完整流程也许先把原位变成普通更新与写回，也许发生分解或走别的执行段。反过来，看到功能化后的 `index_add` 可以转换，也并不能宣布整个模型都成功，图尾的新 `copy_` 等节点还要逐一验收。判断支持与否时要注明到底是直接转换器、变换后的子图、编译成功，还是最后设备上的正确结果。

<a id="s6-8-4"></a>

### 6.8.4　下一次上机该带哪一张清单

有人主张直接绕过 `TensorMove`。做一个最廉价的反证。让调用方在读取新值之后，还要返回旧表的第 2 行第一项。按函数式约定，这个有序对必须是 $(16,10)$。如果你把内部写入直接指向唯一的旧表，先更新再读，得到的将是 $(16,16)$。原型里的 `kept` 和 `bad` 已经在 CPU 上区分了两种语义。这样可以在没有设备的时候先淘汰不正确的设计。

值得进一步试验的一种条件是，旧表完全由图内产生，所有别名与最后用途均可证明，且没有跨图保留、反向保存或其他流上的读者。编译器可以调查是否有机会复用已经死亡的存储。要证明一次优化发生了，至少要比较优化前后的表示、实际地址或内存活动和执行终点。不要只在最早的 GE 子图中数 `TensorMove`。

[device.py](lab/device.py)提供了到设备上采集时的一个最小起点。它只对**立即执行**做单设备实验，要求明确给出设备与新的日志目录。把索引长度设成 4、16、17，分别执行函数式、原位和独立输出。每个请求分成准备、目标调用与完成等待、核对读回三块。CPU 路径已对九个调用逐个核对。设备版本的真实时间线仍需取得，尤其是图模式还要把那一段实际作业也单独采到。

![图 6-34　把为验证答案而做的读回放在独立范围。否则调查回退时很容易把自己的核验代码当成现场证据。](figures/capture.svg)

| 要判定的事 | 应让记录能回答的问题 |
|---|---|
| 本次调用是谁 | 进程、迭代、阶段、完整重载、设备号、张量形状、类型、步幅、偏移、倍率是什么 |
| 算法能否比较 | 目的重复程度、输入输出是否同一对象、确定性要求与训练状态是否相同 |
| 走了哪条路 | 来自立即执行还是图，FX 节点、转换器、优化后任务、主机调用和设备活动能否对上 |
| 等待花在哪里 | 哪条流提交，谁等待它，返回和真正完成相隔多久，是否夹进了校验读回 |
| 结果是否可用 | 旧值、新值、梯度、有效位与按编号交付是否一并通过 |

读者可以参考随包探针使用的 [torch_npu.profiler 接口](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/profiler/profiler.py#L180-L217)。采集时的显式同步便于隔离一次调用，代价是改变了原来可能重叠的流水。查完分支后，必须撤下这些逐次同步，在原本的服务边界再做性能对照。单次核查记录可以解释路径，无法直接替代应用回归。

<a id="s6-9"></a>

## 6.9　把工单交给真正能改变终点的人

<a id="s6-9-1"></a>

### 6.9.1　给四条消息找一个更像实际用途的上游

现在有了足够多的可疑位置。要不要开始优化 `index_add`？先退到调用者的位置。用户给你的输入究竟是一个已经就绪的目的行向量，还是还需映射的一批外部编号？如果每次都花大量时间把网格单元的外部标识翻成局部行号，内核团队也许拿到的是整份请求中最不值得优先改的部分。

我们为这件事建立一个可以推翻原提案的 CPU 试验。目标是完成一次由八帧组成的状态更新。每一帧给出 16,384 条消息，每条四个 FP32 分量，更新 2,048 行非零初始化的底表中的相应位置。这里“非零初始化”指使用有实际历史内容的表，允许个别元素等于零。旧的初始表须保持不变，只要求交付第八帧结束后的状态。

目的端已按外部编号顺序存放，编号是 $101+7j$，$j$ 为行号。上游在第 $k$ 条消息交来的是一个外部编号。为模拟一般排好序的稀疏标识表，适配器不知道生成公式，使用 `searchsorted` 找插入位置。查到插入位置后为什么还要比较一次原值？想象编号表从 101 跳到 108，却收到编号 102。它会找到 108 前面的插入位置。这个位置在合法范围内，实际并没有 102 号。

```python
import torch
keys = torch.tensor([101, 108, 115])
raw = torch.tensor([102, 115])
rows = torch.searchsorted(keys, raw)
assert rows.tolist() == [1, 2]
assert (keys[rows] == raw).tolist() == [False, True]
```

[完整程序](lab/route.py)还会先处理落到最末尾以外的情形。`table` 唯一、已排序是这条实现的前提。`.item()` 用于主机错误检查，这段程序在 CPU 上运行。照搬到设备会引入可能的等待。本节只要求识别哪部分工作值得先重新设计。

![图 6-35　把外部编号输入到八帧结果算作完整请求。标出两个预排对照省略了哪段真实工作。](figures/boundary.svg)

为了隔离映射能否复用，我们让每帧每行都恰好收到八条消息。固定请求的目的行为 $(619k)\bmod 2048$。变化请求在第 $f$ 帧改成 $(619k+11f)\bmod 2048$。619 与 2048 互素，所以一轮每个位置都会被走到一次，重复八轮就是相同的入度分布。两类请求每帧都用事先确定的不同消息数值。只有目的映射是否延续发生变化。这里没有模拟数据源缺测、跨机通信或完整的模型计算。

<a id="s6-9-2"></a>

### 6.9.2　一项改动，四个对照

把上一章的身份约定变成可执行接口。生产者交来一个修订标识，只要接收者的有序表、成员、编号分配或逐条目的顺序有变，就必须换标识。本例固定站点表，最后一项标志目的关系的修订。所谓复用，就是当前修订和手中那份连续行号的修订相同，直接把它交给 `index_add`。只保留最近的一份，完整请求开始时缓存为空。

```python
from route import fixture, prepare
table, base, seq = fixture(False)
rows = list(prepare(table, seq, True))
assert rows[0][0] is rows[7][0]
table, base, seq = fixture(True)
rows = list(prepare(table, seq, True))
assert rows[0][0] is not rows[7][0]
```

这个条件能省去每一帧重新比较所有编号的代价，前提是生产者确实能提供可信版本。若对方无法做到，就要把完整校验成本或另一种可靠的绑定方案算回来。给任意可变张量外面套一个不可重新赋值的 Python 对象，并不能禁止其他别名在原地修改它的内容。

| 程序中的名字 | 这次从哪里开始 | 这次在哪里停下 |
|---|---|---|
| `rebuild` | 外部编号，每帧查找并核对 | 第八次函数式更新完成 |
| `reuse` | 外部编号，修订改变才查找并核对 | 同一份最终结果 |
| `core` | 已经准备好的八份行号 | 八次函数式更新完成 |
| `buffered` | 同样准备好的行号，在范围内建两块输出 | 交替指定 `out` 后最后的结果 |
| `prepare` | 外部编号，每帧重新查找并核对 | 只产生八份可用的行号与消息引用 |

最有资格比较的是前两行。两者都付了第一次查找的成本，都从同一个输入边界到同一个输出边界。中间两行把行号提前准备好，用于调查更新部分改成双缓冲是否值得。最后一行单独保留八份映射，和逐项产出、逐项消费的完整流水生存期不同。不能要求它和 `core` 的中位数恰好相加等于第一行。

双缓冲也有前提。本例只保留初始表与最终状态，迭代内部没有读者需要第 $f-2$ 帧的表。同一块输出才可以隔一帧再用。若训练反向保存了旧状态，这个调度需要重新审查。

<a id="s6-9-3"></a>

### 6.9.3　把配对差与绝对时间放在一起

运行环境为 AArch64、PyTorch 2.10.0+cpu、单线程。不同进程分别用种子 106 和 206 来排列计时顺序，动态组各再加 1。记录各方案首次计时，然后预热三轮，在每一轮内打乱五项的次序，共做 21 轮。使用主机单调高精度时钟，范围包括上表规定的工作。每项结束后在计时之外检查全部输出与原始输入。验证参照把外部编号放入 Python 字典，逐条累计，独立于二分查找。

[第一份](lab/README.md#data-route-json)与[第二份](lab/README.md#data-route-json)保留首次观测、顺序、原始微秒值和每轮差。首次计时之前已经构造了输入和参照，也执行了错误映射对照，不能称为进程启动耗时。下表按每个八帧请求换算为毫秒，取中位数。

| 输入与进程 | 每帧重建 | 按版本复用 | 只更新 | 只更新，双缓冲 | 只准备 |
|---|---:|---:|---:|---:|---:|
| 固定，一 | 10.414 | 2.156 | 0.925 | 0.930 | 9.550 |
| 固定，二 | 10.362 | 2.150 | 0.932 | 0.939 | 9.444 |
| 变化，一 | 10.211 | 10.207 | 0.928 | 0.930 | 9.333 |
| 变化，二 | 10.154 | 10.146 | 0.932 | 0.940 | 9.244 |

![图 6-36　先在同样交付范围内比较前两根条，再用另外两个范围解释差距。单位为每八帧毫秒。](figures/times.svg)

<details>
<summary>对照例题 · 计时起点相同吗</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 一，每帧改变目的关系 关 | 每帧重建 10.414 ms · 按版复用 2.156 ms · 只更新 0.925 ms · 双缓冲 0.930 ms · 只准备 9.550 ms · 同轮差的中位数 8255.22 微秒，正值 21 轮。 |
| 进程 二，每帧改变目的关系 关 | 每帧重建 10.362 ms · 按版复用 2.150 ms · 只更新 0.932 ms · 双缓冲 0.939 ms · 只准备 9.444 ms · 同轮差的中位数 8211.49 微秒，正值 21 轮。 |
| 进程 一，每帧改变目的关系 开 | 每帧重建 10.211 ms · 按版复用 10.207 ms · 只更新 0.928 ms · 双缓冲 0.930 ms · 只准备 9.333 ms · 同轮差的中位数 56.07 微秒，正值 12 轮。 |

</details>

固定网格里，只改映射准备策略，更新操作一行未改。第一进程从约 10.4 毫秒降到约 2.2 毫秒，另一进程给出接近的方向与量级。只更新的两种程序则都在 1 毫秒附近。本例没有证据支持优先投入双缓冲改造，也看不出把申请移到池里就能解决主要时间问题。反过来，复用一份行号需要保留 $16384\times8=131072$ B。若有许多不同网格并发，仍需评估保留多少份合适。

还有一件从表里看不出的事。让每一轮的重建时间减去同一轮的复用时间，再取这些差的中位数。正数有利于复用。固定两组分别约为 8.255 和 8.211 毫秒，两次均为 21 轮全正。变化组第一次为正 56.07 微秒，12 轮为正，第二次为负 8.05 微秒，只有 10 轮为正。

![图 6-37　按实际运行顺序画每轮差值。比较动态组两次中位差的符号，图中两行使用不同纵轴。](figures/delta.svg)

<details>
<summary>对照例题 · 逐轮核对原始时间</summary>

**轮次 13，改看固定网格 关**

第 13 轮，单位为微秒。 进程 1 11692.90 − 10204.90 = 1488.00 · 顺序 reuse → rebuild → core → buffered → prepare · 进程 2 10101.26 − 10141.01 = -39.75 · 顺序 core → buffered → rebuild → reuse → prepare

**轮次 21，改看固定网格 关**

第 21 轮，单位为微秒。 进程 1 10161.16 − 9969.61 = 191.55 · 顺序 core → buffered → rebuild → reuse → prepare · 进程 2 10022.56 − 10238.32 = -215.76 · 顺序 buffered → core → prepare → reuse → rebuild

**轮次 13，改看固定网格 开**

第 13 轮，单位为微秒。 进程 1 10252.53 − 2102.36 = 8150.17 · 顺序 prepare → reuse → rebuild → core → buffered · 进程 2 10432.78 − 2155.63 = 8277.15 · 顺序 core → buffered → reuse → prepare → rebuild

</details>

为什么最后一行的两个绝对中位数相减似乎有利于复用，同轮差的中位数却略微为负？各自排在中间的观测不一定来自同一轮。若三轮重建为 10、20、30，复用为 11、25、15，两个中位数为 20 和 15，而同轮差为 −1、−5、15，中位差是 −1。回到实际试验，变化组每帧都要重建，无法稳定减少那七次查找。这里不该根据其中一次的几个微秒决定上线。

<a id="s6-9-4"></a>

### 6.9.4　跑得最快的错误程序

最后一个负例始终沿用第一帧的目的行号。它无视每帧都在变化的关系。第一行第一个分量的正确答案为 24，旧映射得到 −9。两份结果共有 $2048\times4=8192$ 项，本次全部不相同。把它们各自求和，结果却都是 90,086。

为什么这件事能发生？每一条消息都被加进去了，只有去向变了。把结果再沿所有行求和，恰好主动抹去了需要检查的去向。用这一个标量筛选实现，将会选中一个把数据送错人却能省掉七次查找的方案。验收必须按输出行与通道比较，并且覆盖一次拓扑或枚举变化。

![图 6-38　总和守恒是个很弱的检查。换帧后只看同一个外部对象，第一项就足以否决旧映射。](figures/stale.svg)

现在可以在工单上写下结论。在这条合成 CPU 请求中，固定关系优先改编号准备，由生产者给出可信修订，适配层按修订复用。变化关系应优先调查能否随生产过程直接生成局部目的行，或降低查找本身的代价。没有可靠的身份与修订约束，就不采用跨帧复用。

到真实的昇腾服务上，先复查输入是否已经是设备侧的局部编号，主机准备有多少暴露在执行终点上。若编号准备已经被上游完成或完全重叠，刚才的收益条件就不存在。若设备聚合的竞争、回退或格式转换仍占据可见等待，再让相应团队接手。这份实验给了一个能改变决策的反例，没有给整机收益作预测。

<a id="s6-10"></a>

## 6.10　实验课　接手一份缺失上下文的报告

<a id="s6-10-1"></a>

### 6.10.1　四次交接

先按[实验手册](lab/README.md)准备环境。在完整章节包的 `ch06` 目录，用新的输出目录执行下面两行。默认路径包含 CPU 计时与生成器。若具备与当前 PyTorch 配套的 C++ 编译环境，还可按手册直接调用默认实现。作者的两个独立进程已将编译和扩展探针结果也一并保留。

```bash
python lab/run.py trial
```

**第一张纸交给应用团队。** 打开 [request.py](lab/request.py)，写出消息 0 与 1 各自影响的两个值。再用 [observe.py](lab/observe.py) 重放三个变体。报告中要有新表、旧视图、两个可能被写入对象的版本变化。让对方在“保留旧读者”和“允许接管存储”之间说明自己的契约。未经这个决定，不比较两份语义不同的耗时。

**第二张纸交给 PyTorch 团队。** 只交给他们 `runs.gap.events`，先遮住标签。要求他们仅凭输入形状、父事件、净增与独占字节判断哪一份复制与索引有关。然后将 `write_gap` 和 `out` 每次揭开一份，核对预测。再查 [keys 的调用记录](lab/README.md#data-keys-json)、[生成器摘要](lab/README.md#data-gen-json)和 [C++ 探针](lab/README.md#data-compiled-json)。标出哪一处为同一个操作重新分派，哪一处发出了不同的请求。

**第三张纸交给后端。** 在[扩展记录](lab/README.md#data-backend-json)中圈出直接登记、通用默认和后端兜底各一个。让对方画出一条能够推翻 CPU 回退说法的条件路径，列出仍需采集的证据。再用 `routes.long.ge` 还原四条输入，逐项解释为何不能用节点数回答性能问题。如有已经分配的设备，运行[单设备程序](lab/device.py)，将每个 `verify/...` 里的核对读回从调查范围中剔除。

**第四张纸由评审人收回。** 用自己的 `route.json` 计算每一轮之差。可以得到与本机完全不同的时间。先验证逐元素与旧状态，再看不同修订下是否存在稳定收益。把结论写成两个带条件的决定，一个今天可以采取，一个再补到某项证据后才会考虑。别把[第二轮原始值](lab/README.md#data-route-json)抄成自己平台的预测。

<a id="s6-10-2"></a>

### 6.10.2　练习

**1　倍率回归。** 把本章输入的倍率换为 −1。第 2、3、4 行应该是什么？若底表和源都需要梯度，上游仍取原值，源第 1 条和底表第 4 行的梯度分别是多少？

**2　一次复制的身份。** 记录中只看到一个 `copy_`，两个输入形状均为 $[4]$，父事件为 `clone`。某人认为这证明函数式操作复制了底表。在五行两列的输入约定下，至少给出一种更具体的解释，以及一次只改一个条件的复验。

**3　代理与重载。** 同事给你一条 `aten::index_add` 事件，直接父级是 `chapter_six::write`。他说下划线消失了，改写一定破坏了原位语义。需要再查哪两类记录？若读到 `overload_name=out`，如何与生成器互证？

**4　分派表里的空格。** 新设备上，原位操作没有直接登记，函数式有。只凭这两项能否确认回退？假设再查到原位的默认包装会要求 `out`，而 `out` 只有后端兜底。还需要哪两份实际证据才能给这次回退计时？

**5　原值写回。** 把第一项目的从 2 写成 3，再在反向前改回 2。没有其他别名复用，普通版本计数正常启用，源要梯度。应当期待什么结果？若必须在反向前重用生产者的索引缓冲，只改传给更新操作的那一行，怎样保留反向所需的内容？`detach` 可以代替这一步吗？

**6　图尾的写回。** 原函数接收一张外部表，原位修改它并返回。功能化后你在图尾看到 `copy_`。仅凭函数返回值一致，能否删掉它？如果调用者声称不会再读实参，还要核对哪一种返回行为？

**7　GPU 阈值。** 假设输入有 17 条边，只去往两行，每条三个通道，目的类型 int64，内部满足较窄寻址条件，普通分支按 `IndexIsMajor=true` 枚举。线性编号 10 对应哪条消息的哪个通道？若改为另一种枚举呢？再把边数减到 16，哪些条件仍可能使小索引路径的预言失效？

**8　GE 的一条危险捷径。** 某个输入的外部编号超过有符号 32 位能表示的范围，批内目的只有 80,000 行。转换器要 int32。可不可以直接截掉高位？为只含行号的输入写一份接受条件，并举出两项与索引类型无关、但仍须保留的正确性检查。

**9　放错了起跑线。** 甲报告的时间包含按外部编号查找、核对和八次累加，乙只对八次累加计时，预先生成局部行号。两者输出相同，能否用时间比代表内核加速？给出一组至少三项的实验，可以把上游准备和内核改动的收益分别判清。

**10　两个求和都对。** 变化网格上有两份程序最终总和都为 90,086，训练时其中一份把源消息先做了 `detach`。设计一套很小的检查，分别揭露旧映射和被切断的源梯度。为什么拿全 1 的上游梯度也可能掩盖路由错误？

<a id="s6-10-3"></a>

### 6.10.3　解答与复算

**1**　第 2 行收到的和为 $(6,-2)$，从 $(10,20)$ 减去它得到 $(4,22)$。第 3 行减去 $(-3,7)$ 得 $(10,4)$。第 4 行仍为 $(8,9)$。源第 1 条取第 2 行的上游 $(5,-2)$ 再乘 −1，得到 $(-5,2)$。底表的梯度不乘倍率，第 4 行为 $(9,6)$。

**2**　底表应有十个 FP32，若是本章那份逐表复制，形状应是 $[5,2]$。这次形状与四个下标一致。追到 `clone` 上方找 `contiguous`，再查 `index.stride()` 和类型。如果是原位更新搭配步幅 2 的 int64 索引，可以只把索引预先紧排，保持数值和重载不变。调用内部的复制应消失。为判断真实节省，还得把预先紧排的时间放回它发生的位置。

**3**　先读事件的重载字段与完整父子关系，再比实参、返回张量、旧视图和版本。默认原位包装会把自己的输出与 `self` 联系起来，经 `index_add_outf` 派发 `index_add.out`。检查生成文本的实参位置、安装头文件将它送到的 `_ops` 入口以及已编译探针内的 `out` 标签。显式直接调用底层包装的诊断路径不用于替代正常训练入口的版本维护。普通 API 的版本另按第一节核对。

**4**　原位和函数式是不同操作，前者有没有可用的默认实现，后者的直接登记无法代答。即便确定下一步是后端兜底，也应先取得这次请求实际进入对应兜底函数并通过允许性检查、在主机执行的关联记录。再取得与这次请求对齐的数据去回、主机运算、写回与等待时间线。要把这些工作说成可消除的成本，还要有同一输出要求、输入与完成边界的对照路径。没有主机活动关联的拷贝很可能只是核验输出。

**5**　这两次普通原位赋值即使恢复数值，仍使共享的版本从 0 走到 2。若反向仍要解包原索引，将发生版本不匹配。可以在前向用 `x.index_add(0, i.clone(), s)`，让操作保存未被外界改写的副本。原件必须在克隆读取完成后才复用。`detach` 通常共享底层存储，不能给索引提供独立的地址。这四个 int64 的紧排副本要 32 B。大图上要把副本尺寸与重用频率另做预算。

**6**　仅看返回值不够。应让外部读者在函数返回后读取原实参或其他视图，核对是否看到了新值。若确认它们都不再读取，还要查返回值是否承诺与实参保持别名，调用者会不会对返回值继续原位写入并从别处观察。函数化的 FX 样例已经出现过输入值一致、返回别名不同的情况。还应检查反向、跨流读取与可观察的原位行为。

**7**　按消息外层、通道内层，$10=3\times3+1$，读消息 3、通道 1。换成按通道外层，$10=0\times17+10$，读消息 10、通道 0。不同目的只有两个，不能把消息数改写成 2。16 条边如果启用了确定性算法，会提前改走累加式索引写入。若视图跨度等条件使较窄寻址不再成立，也会进入宽偏移的大索引路径。设备和后端版本改变时应重新看实际选择规则。

**8**　外部编号先按完整位宽映射，确认命中正确对象，绝不能靠低位直接代替身份。对已经是局部行号的非空输入，要求全部非负、严格小于目的总数且在转换目标可表示的范围内。80,000 行的合法编号为 0 至 79,999，缩窄后再转回检查逐项相同。空输入单列，不能无条件求最大值。还要验证旧表是否被保护，以及消息宽度、倍率和重复行的累计是否正确。其他维度与内部寻址仍须满足目标接口限制。

**9**　不能。可先比较“逐帧准备加原更新”和“按合法修订复用加原更新”，得到准备策略差。再对同样预排的行号比原更新与改后更新，得到仅更新区域的差。最后给改后更新接上同样的上游和交付检查，复验完整时间。可行时把两种准备与两种更新组成四种组合，检验交互作用。若用两块缓冲，保留状态的要求必须允许隔帧复写。

**10**　先抽外部编号 101 的第一通道，按八帧独立字典参照应读到 24，旧表路径读到 −9。再用本章四条消息的输入，让底表和源都需要梯度，取非对称的上游矩阵。第一条消息应有 $(5,-2)$，最后一条应有 $(-3,7)$。若在入口拆断了源并允许未使用输入，可能拿到 `None`。全 1 的上游会使无论目的如何都取到同一行内容，因此即使梯度存在也很难据此发现路由错位。

<a id="s6-11"></a>

## 6.11　本章总括　从操作名走到这一次请求

开篇那份提案，现在可以签字了吗？

我的处理是退回“补原位内核即可省掉两次复制和一次 CPU 回退”的结论，保留两项调查。第一项查那两份拷贝各自动了什么数据，旧值由谁继续读取。第二项查实际请求在哪里完成，编号准备、更新、等待各自怎样改变交付时间。若发现设备上的更新确实是限制，再评估应改哪个现有实现。

你有充分的材料解释这个决定。五行两列的底表里，第 2 行原来有一个 10。给它加 6 与 0，新表应当读到 16。若另一位读者还得读到 10，就不能直接让唯一的旧表承担这次写入。即使允许原位写，四个间隔取出的下标仍然可能需要整理。**每次想删掉复制，先找一位会因此读到不同内容的人。**

然后回到表中那个空缺。直接登记为假，下一格有效项仍可能有通用包装。包装里又能看到一次 `out` 请求。换到图模式，最早的调用还可能被改写，甚至在一张函数式图里出现内部原位更新。调查者要做的工作，是从此刻查到的实现里找出它究竟委托了谁，把下一步接上去，直到有证据说明在哪儿完成。

![图 6-39　合上书重画这份工单。沿着调用向下找执行者，沿着结果回看还在等它的读者。](figures/closing.svg)

遇到下一份陌生报告时，可以先在纸上留下四个空位。

**谁还要旧值？** 写出一个新旧结果必须同时出现的输入。输入容易验证，错误就不必等整机回归才发现。

**这次选了谁？** 记全操作名与重载，查有效表项，读它下一步实际调用的函数。进入新操作时重新问一遍。

**证据走到哪里？** 在源码、主机事件、图节点与设备时间线之间画出尚未接上的一段。那一段决定下一次该采什么。

**哪一步改变交付？** 把准备、必要的保护与最后一次等待算回来。若主要收益来自复用一份正确的编号表，先去改那里。

最后只换一个条件。我们不碰旧表，四个下标也保持不动，只在进入算子前让源消息脱离求导图。再次测试，新表仍有 16，旧表仍有 10，连最后算出来的损失也可以一模一样。到这里为止设计的所有纯前向验收都可能通过。

然而那条本该带回 $(5,-2)$ 的消息，已经收不到影响参数更新的信号了。下一章会把这个疑点交给一个只有 721 个参数的小模型。你将看到，损失的最后一位都没变，保存的内存也显著下降，却依然不能只凭这两行数字批准方案。

**一个操作名只给出调查的起点。沿请求找到实际执行者，沿结果找到最后一位读者，才能判断这一次工作有没有必要、能不能省。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [PyTorch 与计算框架](../README.md) · [上一章](../ch05/README.md) · [下一章](../ch07/README.md)
