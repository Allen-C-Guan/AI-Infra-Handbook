# 第 10 章　科学模型中的算子扩展与自定义梯度

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [PyTorch 与计算框架](../README.md) · [上一章](../ch09/README.md) · [下一章](../ch11/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [10.1 先画出一行输出究竟属于谁](#s10-1)
- [10.2 边界应该在谁第一次读取以前验证](#s10-2)
- [10.3 从一组原生操作到一个新名字](#s10-3)
- [10.4 没有数据时，给编译器什么答案](#s10-4)
- [10.5 让梯度沿原来的三条边回来](#s10-5)
- [10.6 两倍的反向，为什么能通过二阶检查](#s10-6)
- [10.7 为什么反向会抢在前向检查之前取数](#s10-7)
- [10.8 由调用者持有已验证的关系](#s10-8)
- [10.9 从力训练走到设备验收](#s10-9)
- [10.10 实验课　给注册成功的操作做第二次验收](#s10-10)
- [10.11 本章总括　给每个答案标出来源](#s10-11)

</details>

你要给一项新的网格归约签字。作者提交了注册测试、编译图和二阶检查结果。四项 `opcheck` 全绿，编译前后给出相同的答案，`gradgradcheck` 也通过了。把它换进训练，损失仍然是 22.5，参数收到的梯度却从 45 变成了 90。

你只有一个下午。应该先查设备核、编译器、反向公式，还是这几份测试本身？

![图 10-1　先指出每份证据拿什么作参照。哪两项看似独立的检查可能共同相信了同一个错误？](figures/report.svg)

我们会把故障缩到三条消息，在 PyTorch 里登记完整的操作，再编译一份真实的 C++ CPU 实现。沿着同一份输入检查哪些代码会在捕获时运行、哪些会到执行时才运行，以及一段写在反向里的程序怎样提前读到了前向输入。最后给昇腾适配留下可重放的参照和明确的接入条件。

<a id="s10-1"></a>

## 10.1　先画出一行输出究竟属于谁

<a id="s10-1-1"></a>

### 10.1.1　从一份多出来的边权梯度开始

上一章的二部图 B 有三个来源、五个接收者。把消息按目的行排好，有六份贡献，行边界为 $[0,2,2,4,6,6]$。把相同坐标合并以后，矩阵只剩五个位置，行边界改成 $[0,1,1,3,5,5]$。两份边界的长度都为六，回答的是两道不同的问题。

这一章接手第一份。上游已经算好一张消息表，按接收者分段。我们只负责把每段里的向量相加，保留空的接收行。上一章 89 号边的系数为零，所以它在表里的那行消息全是零。它仍属于目标行 2。参数反向时需要读到那个接收者传来的 $(-2,5)$，再与源特征 $(5,4)$ 做内积。应得 $5\times(-2)+4\times5=10$。新程序交出了 20。

如果你只拿到这个数字，至少有三种解释。上游可能把同一份贡献重复计入，归约反向可能传回了两份梯度，或者下游损失在批处理时用了不同的归一化。第一个实验应该让其中两件事消失。去掉大模型、原始边权和复杂损失，直接给归约结果一份指定的上游梯度。若错误仍在，排查范围便缩到一个算子的输入和输出之间。

![图 10-2　固定一份消息和一份上游，把系数乘法与损失构造移到测试边界外。回到原模型时再把两段接上。](figures/isolate.svg)

<a id="s10-1-2"></a>

### 10.1.2　用一个空行和一个尾空行约束接口

设已经有 $E$ 条消息，每条 $C$ 个通道，接收者有 $R$ 个。记消息表为 `x`，大小为 $[E,C]$。另一份输入 `ptr` 是长度 $R+1$ 的整数向量。第 $r$ 个接收者从 `ptr[r]` 开始读取，到 `ptr[r+1]` 之前停下。每个位置沿用输入通道的次序。

取 $E=3,C=2$，给出下面两份具体输入。

$$
X=\begin{bmatrix}2&-1\\3&4\\-1&2\end{bmatrix},\qquad
p=[0,1,1,3,3].
$$

用一支笔标出四个区间。相邻边界相等时，区间内没有消息。我们选择求和的加法单位元，也就是每个通道返回 0。不要跳过这一行。否则后面的接收者会往前错一位。

| 接收行 | 读取范围 | 读到的消息行 | 输出 |
|---:|---|---|---|
| 0 | $[0,1)$ | 0 | $(2,-1)$ |
| 1 | $[1,1)$ | 空 | $(0,0)$ |
| 2 | $[1,3)$ | 1、2 | $(2,6)$ |
| 3 | $[3,3)$ | 空 | $(0,0)$ |

![图 10-3　手指按接收行向右移动。第二个 1 和最后一个 3 各留下了一行输出，却没有多读一条消息。](figures/rows.svg)

<details>
<summary>对照例题 · 挪动中间边界，跟踪同一条消息</summary>

| 条件 | 结果与判断 |
|---|---|
| 第三项 1 | 边界 \[0, 1, 1, 3, 3\]。 行 0 \[2, -1\] · 行 1 \[0, 0\] 空段 · 行 2 \[2, 6\] · 行 3 \[0, 0\] 空段 · 平方和的一半为 22.5。 |
| 第三项 3 | 边界 \[0, 1, 3, 3, 3\]。 行 0 \[2, -1\] · 行 1 \[2, 6\] · 行 2 \[0, 0\] 空段 · 行 3 \[0, 0\] 空段 · 平方和的一半为 22.5。 |

</details>

这里很容易借用大模型服务中处理变长序列的经验。展平后的 token 配上累积长度，也能用相邻边界恢复某条序列的范围。现在比以往更应该在意空段。一份科学网格通常把每个接收行和外部的物理对象绑在一起。末尾没有邻居，并不取消它在下一轮状态表中的位置。即使出现的最大接收行号为 2，也需要返回四行。

先用普通列表写一份刻意简单的参照。它不依赖任何要比较的框架实现。在这里消息顺序已知，所有元素都是可以精确表示的小整数。

```python
from oracle import small, ref
case = small()
y = ref(case["x"], case["ptr"], case["c"])
assert y == [[2, -1], [0, 0], [2, 6], [0, 0]]
assert sum(v*v for row in y for v in row)/2 == 22.5
```

[oracle.py](lab/oracle.py) 给每个接收者单独开一行零表，从左边界到右边界逐项累加。后来如果 Python 封装与 C++ 扩展都调用同一份库函数，互相比对仍可能一起犯错。这份列表参照给了我们一条更短、能手算的路径。

<a id="s10-1-3"></a>

### 10.1.3　把形状、地址和可写者放进约定

现在团队需要的是一个能被调用的接口。我们为本章原型规定下面的范围。它们是这个实现的选择，其他设备、精度和布局需要各自验收。

| 项目 | 本章的选择 |
|---|---|
| `x` | CPU 上普通有步幅的二维张量，FP32 或 FP64，$E\ge0$，$C>0$ |
| `ptr` | 同设备一维 int64，至少一个元素，允许非连续读取 |
| 数据关系 | 首项为 0，末项为 $E$，每项位于 $[0,E]$，相邻项不下降 |
| 返回值 | $[R,C]$，类型和设备与 `x` 相同，默认连续排列，存储偏移为 0 |
| 写入权限 | 不改任何输入，返回值不与任一输入共享存储 |
| 求导 | 消息可求导，整数边界不求导。训练版本还要明确能否穿过第一轮反向 |

有两种边角输入要特别分开。若 `x` 为 $[0,2]$，`ptr=[0,0,0]`，这是两个都没有消息的接收者，应返回 $[2,2]$ 的零表。若 `ptr=[0]`，才表示连接收者也没有，结果为 $[0,2]$。两者在内存里都可能没有任何输入数据可读，输出形状仍然不同。

再看一个诱人的快捷返回。只有一个接收者，只有一条消息，`ptr=[0,1]`。从数值看，直接返回 `x` 完全正确。可调用者拿着结果作下一次原位更新时，输入也随之被改写。如果这个操作声明返回的是独立结果，就已经违约。我们会让注册机制在这份最小输入上抓住它。

![图 10-4　两个程序都返回 7。对结果再加 6，观察旧输入是继续保有 7，还是也变成了 13。](figures/alias.svg)

写到这里，团队有了一张外部约定，却还没有一个安全的调用顺序。哪些条件可以只看形状证明，哪些必须读到实际的下标值？下一步先把它们分开。

<a id="s10-2"></a>

## 10.2　边界应该在谁第一次读取以前验证

<a id="s10-2-1"></a>

### 10.2.1　一张形状正确的坏表

把刚才的边界换成 $[0,2,1,3,3]$。长度为五，首项和末项都正确，全部元素也在 0 到 3 之间。若只查最小值、最大值与输出形状，它能顺利通过。

从左往右读。第 0 行说它拥有消息 0 与 1。第 1 行说它应该从 2 开始，到 1 之前结束。第 2 行又说它从 1 开始。这份声明已经无法把消息分成互不冲突的区间。若程序碰巧用一个空循环跳过倒退的第 1 行，第 1 条消息就可能在两行中重复出现。对同一输入，另一个实现若将相邻边界之差当作重复次数，则会得到负数。

还有一份表 $[1,2,2,4,4]$。把它减去原来的 $[0,1,1,3,3]$，每项恰好多 1。它的相邻差仍是 $[1,0,2,0]$，没有负数，总和也是 3。如果先把边界换成长度、再去验证长度，起点和终点的信息已经丢失。

![图 10-5　上面两份边界的长度向量相同，下面一份边界首尾正确却发生倒退。请分别指出最先应当拒绝的条件。](figures/invalid.svg)

我们把条件分给两段程序。[rows.metadata](lab/rows.py) 只查看设备、类型、布局、秩、通道宽度和边界个数。`rows.checked` 还要在这个 CPU 入口读取实际边界，把它们作为整数交给[列表验证器](lab/oracle.py)。先核对起点与终点，再逐项核范围和单调性。检查通过以后，后续程序才能合法使用这些值。

```python
from oracle import validate
for ptr in ([0, 2, 1, 3, 3], [1, 2, 2, 4, 4]):
    try:
        validate(ptr, 3)
    except ValueError as err:
        print(str(err))
    else:
        raise AssertionError("invalid row partition")
```

这里没有先计算整张 `diff` 再看符号。对可信的小整数这样做容易理解，面对数据来源不明的极端整数，则应该先判断两个数本身是不是落在允许范围。这样一来，相邻差的合法上界已经由 $E$ 限定。

<a id="s10-2-2"></a>

### 10.2.2　别把需要检查的证据先丢掉

某设备入口需要使用 32 位编号。工程师建议在数据刚进入程序时就把所有编号转成 int32，随后走一遍普通验证。我们只用三个数检验这项建议。

```python
import torch
from oracle import validate
p = torch.tensor([0, 2**32 + 1, 3], dtype=torch.int64)
try:
    validate(p.tolist(), 3)
except ValueError as err:
    assert str(err) == "range"
else:
    raise AssertionError
narrow = p.to(torch.int32)
assert narrow.tolist() == [0, 1, 3]
validate(narrow.tolist(), 3)
```

真实输入的中间项是 4,294,967,297。本机转换后只留下 1。第二次检查完全按规则执行，但它面对的是另一个对象。再把转换后的数放宽到 64 位，也找不回原来那个超出范围的值。

![图 10-6　两条路径最后都看见了 1，只有上面一条还来得及发现原编号不合法。](figures/narrow.svg)

<details>
<summary>对照例题 · 决定什么时候转换整数</summary>

| 条件 | 结果与判断 |
|---|---|
| 原编号 2³² + 1，先换成 int32 关 | 原值 4,294,967,297，进入验证的数值 4,294,967,297。 拒绝这项请求。 |
| 原编号 1，先换成 int32 关 | 原值 1，进入验证的数值 1。 这项满足 \[0, 3\] 的范围条件。 |
| 原编号 2³² + 1，先换成 int32 开 | 原值 4,294,967,297，进入验证的数值 1。 误放行。高位已经丢失。 |

</details>

正确的顺序是保留原始位宽，先确定外部编号怎样映射到局部行，验证完整结构，再证明拟传给下一级的局部数值可表示。若有必要，在试验中将转换结果再放宽，与原来的**合法局部值**逐项比较。即使行号能缩窄，设备为特征访问计算的字节偏移仍然可能需要更宽的类型。第 6 章中索引值的类型和内部寻址的类型是两个独立条件。

[边界集](lab/bounds.py)还放进了 int64 最小值与最大值、空的边界向量、零个接收者却存在输入消息、通道宽度为零、下标错误类型与维数、消息类型不符等请求。无效数据只交给带有检查的入口。实验并不需要把错误地址送进数值循环去观察会发生什么。

<a id="s10-2-3"></a>

### 10.2.3　现成的 segment_reduce 能替我查到哪里

先读 [torch.segment_reduce 的接口](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html)。它可以用分段长度，也可以用边界偏移表示分组。对合法输入，本章用 `reduce="sum"`，沿第 0 维聚合。两种输入约定的例子如下。

```python
import torch
from testing import sample
x, p, g, v = sample()
from_ptr = torch.segment_reduce(x, "sum", offsets=p)
from_len = torch.segment_reduce(x, "sum", lengths=p.diff())
assert torch.equal(from_ptr, from_len)
assert from_ptr[-1].tolist() == [0, 0]
```

要判断适配器能否省去自己的校验，沿这个版本的 [SegmentReduce.cpp](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L394-L431) 读具体分支。它处理轴号、检查是否给了可用的分组输入，并把消息表准备成连续布局。走 offsets 路径时，入口检查设备、轴与相对维数等条件，随后取得连续的边界表，调用相应的分派入口。这里看不到本章要求的全部结构验证。

对照同文件的 [lengths 路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L432-L458)，在对应的检查开关下，还会核对最小长度与总长度。这也无法恢复前面那个“整体平移一格”的原始边界错误。我们给定的是一份外部的行边界协议。无论选择下面哪一个入口，都要先兑现自己的协议。不要仅凭参数里有 `unsafe=False` 就对所有形式的输入作相同推断。

这里另有一个测量细节。CPU 外层将 `ptr` 读成列表便于说明和复核，花费随行数变化。若将同样的写法直接套到需要异步执行的设备上，一次取回可能引入主机等待。把检查放到数据生产者还能证明结构合法的位置，或者用已验证、由自己持有的结构，往往比在模型的每一层里重复读取更合适。等到 10.8 节我们会检验这种优化需要什么所有权。

<a id="s10-2-4"></a>

### 10.2.4　同一个值，换一种地址

为第 26 章准备一份型别更接近上机验证的输入。八行的消息数依次是 0、1、2、5、32、97、1、2。先在纸上相加，得到九个边界

$$
[0,0,1,3,8,40,137,138,140].
$$

每条消息有 37 个 FP32 分量。紧排的一行 $37\times4=148$ B。我们也构造一张每行有 75 个位置的缓冲，只取列 1、3、5，直到 73。这个视图形状仍为 $[140,37]$，元素步幅为 $(75,2)$，起点偏移为 1。相邻两行起点现在相距 300 B。若一个内核执意把它当成每行相隔 148 B，连取数位置都已经错了。

![图 10-7　只画前几项与相邻两行的起点。看清第一个元素相对底层缓冲的偏移，再算到下一行要跨几个字节。](figures/layout.svg)

边界表也用相同思路做出步幅为 2 的只读视图。完整例子、上游向量和预期梯度都在 [fixtures.json](../../part04-cann-and-kernels/ch26/lab/fixtures10.json)。五个算例各取两种浮点类型，再各测紧排和间隔布局，共 20 份合法输入。每次检查输入没有被改写，输出不与两项输入共享存储，输出步幅正确，逐项结果和反向都与列表参照一致。另有 13 项错误输入、设备元数据错配和单项段的别名负例，详见[边界记录](lab/README.md#data-bounds-json)。

用一份非连续输入测通过，还要区分两种实现。有的内核真正按步幅读，有的先安排拷贝，后面的循环只见到紧排表。两种都可以满足眼前的数值协议，成本却不同。只要把调用从模型移到算子内部，复制就可能从图上消失，却仍在实际执行。这是选择封装方式时要问的下一件事。

<a id="s10-3"></a>

## 10.3　从一组原生操作到一个新名字

<a id="s10-3-1"></a>

### 10.3.1　先拿两份现成的程序作对照

给后端团队打开需求单以前，先试现有的 `segment_reduce`。它能沿连续的行边界消费消息，原始模型也许已经可以直接用。对本章允许的空输入，我们在入口做一个小分支。按行数和宽度新建零表，再加上 `x.sum()*0`，使空输入仍有一条回到调用者的求导关系。在这个分支里 `x` 没有元素，求和是零。

第二份对照来自第 9 章。知道每个接收行有多少条消息，就能把它自己的行号重复相应的次数。把 $[1,0,2,0]$ 交给只接收重复次数向量的 `repeat_interleave`，返回 $[0,2,2]$。这三项就是三条消息各自的接收行。用一份全零底表和 `index_add` 完成归并。

```python
import torch
from testing import sample
from rows import checked
x, p, g, v = sample()
checked(x, p)
ids = torch.repeat_interleave(p.diff(), output_size=x.size(0))
y = x.new_zeros((p.numel()-1, x.size(1))).index_add(0, ids, x)
assert ids.tolist() == [0, 2, 2]
assert y.tolist() == [[2, -1], [0, 0], [2, 6], [0, 0]]
```

不要把这里的 `repeat_interleave` 与重复输入值的重载弄混。上面只给一个整数次数向量，返回的是被重复的**位置号**。第 2 行出现两次，第 3 行出现零次。若之后又用 `ids.max()+1` 确定行数，尾空行就会消失。程序从 `p.numel()-1` 得到完整输出大小。

![图 10-8　两条路径都从五个边界得到四行输出。下面一条还生成三个接收编号，这份中间量什么时候值得留下？](figures/routes.svg)

原生段和需要 $R+1$ 项边界。后一条在计算时还要一份长度 $E$ 的行号表，外加形成它的中间工作。140 条消息、每个行号 int64，整份行号有 1,120 B，而九个边界仅有 72 B。两者的价值取决于复用。如果下游已经要按行号取上游梯度，或者同一拓扑要交给几十层计算，提前登记这份行号可能很有价值。若每一步都要重建，必须重算它的准备成本。

这里还藏着一个会改变选择的要求。这两份调用在本机的一次反向都正确。但当用户再要求穿过第一次反向继续求导，两条程序给出的结果不同。我们会在同一份测试表里看到具体的停止位置。

<a id="s10-3-2"></a>

### 10.3.2　什么时候值得让编译器只看见一个操作

现在有了两份可运行的实现。要不要再引入一个自定义操作？请先在纸上画出这个节点应该包住的范围。

如果模型只是几项已有张量操作的组合，编译器看到乘法、归并、逐元素激活，才有机会判断哪些中间量可以不写出，哪些相邻工作可以合并。若边界里面实际是一段框架不能直接追踪的外部库调用，或团队准备给不同设备提供相同语义的独立实现，一个清晰的新入口能让上游只依赖它的参数与返回约定。[PyTorch 自定义算子教程](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)和[开发者对不同边界的讨论](https://dev-discuss.pytorch.org/t/custom-ops-under-torch-compile-autograd-function-vs-torch-library-custom-op/3338)可以帮助定位这项选择。

这里先做一个受控实验，**保持真正的前向计算不变**，仅给它一个新的名字。这样才能看清接口多承担了什么。本章把接口、真实实现与梯度申明分在 [rows.py](lab/rows.py) 中。下面是独立的演示名字，避免与正式程序的注册发生冲突。

```python
import torch
from rows import real
from testing import sample

@torch.library.custom_op("demo10::row_sum", mutates_args=(), device_types="cpu")
def row_sum(x: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
    return real(x, ptr)

x, ptr, g, v = sample()
with torch.no_grad():
    assert row_sum(x, ptr).tolist()[2] == [2, 6]
print(torch.ops.demo10.row_sum.default._schema)
```

按这里的类型标注，框架得到的形式为 `(Tensor x, Tensor ptr) -> Tensor`。它没有把 CPU、行数计算或端点单调性全写进名字。`mutates_args=()` 说明两项实参都不应被改写。`device_types="cpu"` 限定实际登记的设备。示例到这里仅演示推理调用。若马上拿它训练，我们还没告诉框架要怎样反向。

沿[装饰器生成定义的代码](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L148-L174)读。未显式传入 schema 时，它根据类型和修改声明推断签名，建立 `CustomOpDef`，再将真实函数交给 `register_kernel`。[登记入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L607-L641)会创建具体的操作重载，并安装假实现与 Autograd 所需的转接函数。调用定义对象时，[`__call__`](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L697-L698)将请求送到这个重载。第 6 章里的 Dispatcher 又一次成为选择执行路径的位置。

![图 10-9　注册时创建的几个入口服务于不同调用者。一次实数计算、一次形状推演与一次反向，各自找哪个入口？](figures/register.svg)

注意，安装转接函数不等于用户已经提供了正确的规则。若缺失假实现，有些操作在真实 CPU 上能算，却在追踪时失败。缺失反向时，带梯度的请求也可能直到反向才失败。用一条成功返回的推理调用证明训练可用，遗漏了整条交付路线。

<a id="s10-3-3"></a>

### 10.3.3　为什么一行一项也必须认真测别名

打开 [register_kernel 的后端包装](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L342-L373)。真实函数返回以后，还要根据这个操作的声明检查别名约束。在本版的函数式定义里，若偷偷把一个输入原样交回，调用者得到的关系和注册时承诺的不一致。

[alias 负例](lab/bounds.py)对大多数输入执行原生操作，只在一个接收者、恰好一条消息时直接返回 `x`。普通的三条消息用例永远走不到那个分支。给它一个 $[1,1]$ 的张量，值为 7，边界为 $[0,1]$，这个快捷返回在当前构建里触发运行时错误。修复以后，正常操作给出独立的结果 7，我们在结果上加 6，原输入仍为 7。

这一条验证还应覆盖空张量。两个独立的零长度张量可能都没有实际数据地址，不能只比较 `data_ptr()` 就说它们别名。试验在固定版本里使用内部别名查询，并同时核对输入版本、原值和输出布局。布局不匹配未必改变这一次值，却可能使下游选择错误的内存访问方式。

<a id="s10-3-4"></a>

### 10.3.4　给同一份签名接上真正的 C++ CPU 实现

现在把内部数值循环换掉，保留完全相同的行与返回约定。[row_cpu.cpp](lab/row_cpu.cpp) 中先检查输出需要的形状和全部边界。通过后创建独立零表，再逐行累加。以下是核心部分，省略了上面的边界验证和类型分派。`p` 指向已核验的连续 int64 边界，`a` 和 `b` 分别是二维的输入与输出访问器。

```cpp
for (int64_t r = 0; r < R; ++r) {
    for (int64_t e = p[r]; e < p[r+1]; ++e) {
        for (int64_t c = 0; c < C; ++c)
            b[r][c] += a[e][c];
    }
}
```

这个原型让 CPU 访问器使用真实元素步幅，不把 `a[e][c]` 简化为无条件的 `data[e*C+c]`。边界即使原来不是连续布局，也先在它自己的位置准备好。空段在零表中保留一行，循环一次也不执行。这里没有为多核做任务切分，性能测量会限定单线程。

下一步是让框架知道这个实现属于谁。源文件中把定义与实现分开写。

```cpp
TORCH_LIBRARY(rowcpu, m) {
    m.def("reduce(Tensor x, Tensor ptr) -> Tensor");
}
TORCH_LIBRARY_IMPL(rowcpu, CPU, m) {
    m.impl("reduce", TORCH_FN(row_sum));
}
```

[编译程序](lab/extension.py)从当前 PyTorch 安装中取得头文件、动态库和 ABI 设置，用 C++17、`-O2` 建立共享库。加载时通过 `torch.ops.load_library` 执行注册。随后在 Python 一侧给 `rowcpu::reduce` 提供与前一条实现相同的假实现和反向。可对照[官方 C++ 与 CUDA 扩展教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。本章实测的是 C++ CPU 版本，后面的设备验收需要另交不同的实现和证据。

这里形成了两个很好的对照。一个方向，在相同的原生数值调用外增加 Python 自定义边界。另一个方向，保留外部语义，换成一个独立写出的 CPU 循环。两者在记录里应当有什么不同？

![图 10-10　原生段和、Python 注册和 C++ 注册。把外部操作名与内部实际计算分开，找出哪两条仍在使用同一份前向。](figures/cpu.svg)

<a id="s10-3-5"></a>

### 10.3.5　图外看不见的复制还在不在

[observe.py](lab/observe.py) 把每份实现放在相同的小层里。先将消息乘 2，归约以后做 ReLU。用 `make_fx` 取操作级表示，图上能看见这些主要计算。

| 路径 | 两个逐元素操作之间可见的内容 |
|---|---|
| 原生 | `aten.segment_reduce.default` |
| 普通组合 | 切片、相减、`repeat_interleave`、建零表、`index_add` |
| Python 注册 | `rowbook.reduce.default` |
| C++ 注册 | `rowcpu.reduce.default` |

表中为便于辨认省略了部分辅助节点。对照[原始图和事件](lab/README.md#data-events-json)，Python 注册让编译器在这一层看到了一个新入口。它的内部究竟发生什么，可以在另一次调用里沿实际 CPU 事件向下查。我们给这一次调用送入上一节那个 $[140,37]$、步幅 $(75,2)$ 的输入，带上一次指定上游的反向，去掉周围的倍乘与激活以隔离原因。

| 路径 | 看到的 `copy_` 输入形状 | 上一级工作 |
|---|---|---|
| 原生 | 两次 $[140,37]$ | 前向与反向都准备连续数据 |
| 普通组合 | 一次 $[8,37]$ | `index_add` 从零底表准备结果 |
| Python 注册 | 一次 $[140,37]$ | 内部原生前向处理 |
| C++ CPU | 未见上述 `copy_` 事件 | 手写循环按实际步幅读 |

回头看[原生前向](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L408-L425)和[原生反向](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L497-L516)。两边都准备了消息的连续版本。我们的 Python 注册仍然调用相同前向，但它接下来的反向将使用行号取数，无须再次读取原始消息。C++ 版本没出现这类拷贝，也不等于它不读写数据。外部事件看不到的循环仍要完成逐项读取与累加。

![图 10-11　对照三次 140×37 的复制与一份 8×37 底表复制。为什么不能把所有 copy_ 都归给消息布局？](figures/copies.svg)

封装以后，一个模型图上可以只剩一个清晰的节点。代价是一般图变换不再直接看见它内部的取数、计算与归并。若想让外层编译器把前面的倍乘或后面的激活与它一起处理，需要明确提供分解、专门的降低规则，或另找复合实现。单凭 FX 图里一个名字变成了另一个名字，还没有证明任何一次融合发生或消失。

现在这项新操作能在 CPU 上做出正确的结果。但图编译器有时只有张量的形状与类型，连第一条边界的数值都拿不到。下一步给它一份不必读数据的回答。

<a id="s10-4"></a>

## 10.4　没有数据时，给编译器什么答案

<a id="s10-4-1"></a>

### 10.4.1　四行两列是怎么知道的

试着挡住 `ptr` 的所有数值，只留在屏幕上两项元数据。

| 输入 | 大小 | 类型 | 步幅 |
|---|---|---|---|
| `x` | $[3,2]$ | FP64 | $(5,2)$ |
| `ptr` | $[5]$ | int64 | $(1)$ |

只要接受本章的约定，返回行数就是 $5-1=4$，通道数是 2。返回值独立且按默认连续布局排列，步幅应为 $(2,1)$，存储偏移为 0。这个判断与哪一行为空、哪两条消息去同一处都无关。恰好能在程序还没有真实输入值的时候完成。

PyTorch 的 FakeTensor 可以带着形状、步幅、类型与设备等信息参与计算推演，不提供本次运行的真实数值。编译器可借此推断下游该怎样连接。自定义操作内部的循环或外部库一般不会自动为这种推演给出答案。我们需要在 `register_fake` 登记一份实现。它要把合法输入的返回元数据写出来。

```python
import torch
from rows import metadata
def fake(x, ptr):
    metadata(x, ptr)
    return x.new_empty((ptr.size(0)-1, x.size(1)))
```

为什么是 `new_empty`？结果的类型和设备沿用 `x`，大小按两项元数据组装，新的默认布局符合真实实现。若输入是一张有间隔的视图，直接照抄输入步幅反而可能出错。若 `ptr` 长度是符号量，上式也保留了结果行数与输入长度的关系。不要在这里把 `ptr` 转成列表、读最后一个元素或者按数据筛掉空行。

![图 10-12　遮住两个张量的全部数值。先独立写出五项返回元数据，再判断哪些关于输入的断言无法完成。](figures/fake.svg)

[正式的注册代码](lab/rows.py)把设备、类型、秩、布局和可检查的尺寸条件放在共享的 `metadata` 内。真实路径另做值域验证。假实现中检查合法输入的可见前提，不能替用户担保某次实际请求的端点。把 $[0,2,1,3,3]$ 换进去，假实现仍然可以建立四行两列的输出描述，真实入口必须拒绝。这两件事完全可以同时成立。

<a id="s10-4-2"></a>

### 10.4.2　一个返回 SUCCESS 的错误假实现

请先预测下面这行错误代码会被谁发现。它先创建一张 $[2,4]$ 的表，然后转置。最终形状确实是 $[4,2]$，类型、设备、偏移也与正确版本相同。只有步幅从 $(2,1)$ 变成了 $(1,4)$。

```python
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from shapes import wronglayout
from testing import sample
x, p, _, _ = sample()
x = x.detach()
with FakeTensorMode() as mode:
    guess = wronglayout(mode.from_tensor(x), mode.from_tensor(p))
real = wronglayout(x, p)
assert guess.shape == real.shape == (4, 2)
assert guess.stride() == (1, 4)
assert real.stride() == (2, 1)
```

第 5 章的地址式可以把这个错误变得具体。给位置 $(2,1)$，真实表读到的元素偏移为 $2\times2+1=5$。假实现给出的偏移是 $2+4=6$。前一份数据本来在第 5 个偏移，后者却指向另一行。真实下游会不会因此出错，还取决于后端怎样使用这份元数据。但它已经不满足这里的布局约定。

[shapes.py](lab/shapes.py) 将这个错误与一个行数少 1 的错误并排，固定只运行 `opcheck` 中的 `test_faketensor` 子项。这样可以区分究竟是哪一项检查给了判断。两轮结果一致。

| 假实现 | 声称的输出 | 真实输出 | 当前 CPU 子项 |
|---|---|---|---|
| 正常 | $[4,2]$，步幅 $(2,1)$ | $[4,2]$，步幅 $(2,1)$ | 通过 |
| 少一行 | $[3,2]$，步幅 $(2,1)$ | $[4,2]$，步幅 $(2,1)$ | 报形状不符 |
| 先创建再转置 | $[4,2]$，步幅 $(1,4)$ | $[4,2]$，步幅 $(2,1)$ | 通过 |

![图 10-13　同一个逻辑下标在两种步幅里落到不同元素。两个表都只有八项，检查元素总数也不能发现。](figures/stride.svg)

<details>
<summary>对照例题 · 寻找相同逻辑下标的物理位置</summary>

| 条件 | 结果与判断 |
|---|---|
| 行 2，列 1 | 坐标 (2, 1)，紧排偏移 5，假实现偏移 6。 偏移相差 1 个元素，FP64 相差 8 字节。 |
| 行 3，列 1 | 坐标 (3, 1)，紧排偏移 7，假实现偏移 7。 这一项恰好相同。试试改变行号。 |
| 行 2，列 0 | 坐标 (2, 0)，紧排偏移 4，假实现偏移 2。 偏移相差 2 个元素，FP64 相差 16 字节。 |

</details>

文档中确实将步幅列为要比较的元数据之一。为什么本机观察不同？不要停在打印结果上，顺着当前安装包的检查路径往下查。

先看 [fake_check](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/fake_tensor.py#L5-L12)。它在交叉检查模式里运行操作。再看 [CrossRefFakeMode 的参数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_utils.py#L206-L223)及其[输出比较](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_subclasses/fake_utils.py#L281-L299)，`check_strides` 默认确实打开了。继续追入[元数据比较](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_prims_common/__init__.py#L183-L194)，到了 `check_significant_strides`。最后看[实际进入逐维判断的条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_prims_common/__init__.py#L208-L242)，这一版本默认传递 `only_cuda=True`。两份逻辑设备都为 CPU 时，没有进入预期的逐维步幅比较。

这条路径才解释了那个看似矛盾的成功状态。我们没有关闭检查，也没有在 GPU 上重测相同故障。对确实要求默认连续结果的接口，保留一组直接的 `stride()`、`storage_offset()` 与 `is_contiguous()` 对照。若版本升级改变了此处行为，首先重新核对[实际记录](lab/README.md#data-shapes-json)和对应源码，不要把一个平台上曾经出现的盲点写成永久规则。

<a id="s10-4-3"></a>

### 10.4.3　如果产品说“空的行不要给我了”

这是一项经常以节约传输为由提出的小改动。我们给新的操作另起名字 `nonempty`，仅考察推演与导出。先不谈原来的外部编号如何恢复，单看结果行数。

| 同样的输入元数据 | 每行消息数 | 保留全部行 | 只返回有消息的行 |
|---|---|---:|---:|
| $[0,1,1,3,3]$ | 1，0，2，0 | 4 | 2 |
| $[0,1,2,2,3]$ | 1，1，0，1 | 4 | 3 |
| $[0,0,0,0,3]$ | 0，0，0，3 | 4 | 1 |

现在三份输入看上去都是消息 $[3,2]$、边界 $[5]$，但输出行数分成三种。仅有输入长度的代数表达式已经给不出答案。即使把 $R$ 本身设为动态输入维，也没有回答在同一个 $R$ 下实际会留下几行。

![图 10-14　相同的三条消息分给四行。数一数有几个非空段，判断新长度从哪一份数据产生。](figures/compact.svg)

假实现可以通过 `torch.library.get_ctx().new_dynamic_size(min=0)` 请求一个符号整数。它代表结果中要到运行时才知道的长度。这里下界允许零，整个接口还要支持没有消息的输入。真实程序要保证这个长度满足所声明的条件。不能随手把某个训练批次恰好出现的长度当成上界。

沿 [new_dynamic_size](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/fake_impl.py#L149-L170) 和[它对形状环境的检查](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/fake_impl.py#L198-L219)可以看见使用条件。在本次没有相应形状环境的普通 FakeTensor 模式下，压缩操作报告 `DynamicOutputShapeException`。转到严格导出试验时，同一压缩操作能得到带符号大小和范围检查的程序。结果模块对表里的三份输入分别给出 2、3、1 行。保留空行的原操作始终给出四行。

这项实验只表明当前导出入口能表达这组数据相关输出。后端能否在运行时分配、复用或调度这样的结果，仍需另验。更实际的一个问题是，若产品仍要求每行能送回原对象，压缩后还要附一份新位置到旧编号的映射。本章的 `nonempty` 为隔离形状问题，特意没有实现映射和训练。它不能直接替换原接口。

有时保留固定上界的数据表，另带有效标记，会让每个消费者都更简单。有时输出确实稀疏到值得付出动态分配和恢复顺序的成本。至少先把两条路线的输出约定写清，才能决定哪项改动值得继续。

<a id="s10-5"></a>

## 10.5　让梯度沿原来的三条边回来

<a id="s10-5-1"></a>

### 10.5.1　只画一张四行三列的归属表

把本章的输入再画一次。横向写三条消息，纵向写四个接收者。一条消息交给某一行，就在那一格填 1。边界 $[0,1,1,3,3]$ 对应

$$
A=\begin{bmatrix}
1&0&0\\
0&0&0\\
0&1&1\\
0&0&0
\end{bmatrix},\qquad Y=AX.
$$

这张表只是验证工具。在真实程序里，三个归属行号 $[0,2,2]$ 就可以表达所有非零位置。既然每条消息只属于一行，把它沿第一维分配给接收者，再按通道相加就够了。

现在请下游提供一张上游梯度表。用不相同的值填满所有行，包括两行空接收者。我们希望即使把第 1 行和第 2 行读反也能立即发现。

$$
G=\begin{bmatrix}5&-2\\7&3\\-3&4\\9&-1\end{bmatrix}.
$$

先问第 1 条消息的第一个分量。若它增加一点，第 2 行的同一分量也增加相同的量，其他行不变。下游对该分量给出的影响是 −3，因此消息应收到 −3。第 2 条消息也到同一个地方，它同样应该收到 −3。不能将 −3 平分给二者，那是另一种前向规则。

按这个逻辑沿 $A$ 的每一列找唯一的 1，逐项读回整行 $G$。这件事写成矩阵形式，就是给 $G$ 左乘 $A^\mathsf{T}$。

$$
\bar X=A^\mathsf{T}G
=\begin{bmatrix}5&-2\\-3&4\\-3&4\end{bmatrix}.
$$

![图 10-15　沿行看前向相加，沿列看反向读取。第 1 行和第 3 行的上游都非零，却没有任何消息接收它们。](figures/transpose.svg)

<details>
<summary>对照例题 · 改变空行的上游，观察谁会收到它</summary>

| 条件 | 结果与判断 |
|---|---|
| 行 1 第一项 7，让行 1 接走第二条消息 关 | 行 1 上游 \[7, 3\]，接收编号 \[0, 2, 2\]。 三份消息梯度依次为 \[5, -2\]、\[-3, 4\]、\[-3, 4\]。 |
| 行 1 第一项 100，让行 1 接走第二条消息 关 | 行 1 上游 \[100, 3\]，接收编号 \[0, 2, 2\]。 三份消息梯度依次为 \[5, -2\]、\[-3, 4\]、\[-3, 4\]。 |
| 行 1 第一项 7，让行 1 接走第二条消息 开 | 行 1 上游 \[7, 3\]，接收编号 \[0, 1, 2\]。 三份消息梯度依次为 \[5, -2\]、\[7, 3\]、\[-3, 4\]。 |

</details>

这种反向有两点对系统设计特别重要。第一，所有读取位置都由边界决定，与消息数值无关。为了给 `x` 返回梯度，我们不必因为这份公式就保存全体消息。第二，相同的上游行要读几遍，取决于它的行长。长行在前向引起归并，在反向引起重复读取。前向和反向要考察的访问模式不同。

<a id="s10-5-2"></a>

### 10.5.2　最小的保存约定

实际的训练版本需要一个设置上下文的函数和一个反向函数。用前面的真实实现与假实现注册操作后，再把这两个函数登记给它。

```python
import torch

def setup_context(ctx, inputs, output):
    x, ptr = inputs
    ctx.save_for_backward(ptr)
    ctx.count = x.size(0)

def vjp(ctx, grad_output):
    ptr, = ctx.saved_tensors
    repeats = ptr[1:] - ptr[:-1]
    ids = torch.repeat_interleave(repeats, output_size=ctx.count)
    return grad_output.index_select(0, ids), None
```

这里保存了一个张量和一个尺寸。`ptr` 是真实输入的边界，需要由保存机制跟踪。`ctx.count` 来自消息表的第一维，没有用 `ptr[-1].item()` 去取相同的数。反向返回两项，第一项与消息表同形，第二项为 `None`，说明本例没有给整数边界定义梯度。边界不求导和它在反向以前可以被重用，是两件完全不同的事。

[实际的定义](lab/rows.py)里，语句 `value.register_autograd(backward, setup_context=setup)` 把这两部分交到同一个定义对象。为检查它是否真的采用这份规则，先在 Python 中直接调用。

```python
import torch
from rows import correct
from testing import sample
x, p, g, v = sample()
y = correct(x, p)
dx, = torch.autograd.grad(y, x, g)
assert dx.tolist() == [[5, -2], [-3, 4], [-3, 4]]
assert (y * g).sum().item() == 30
```

再看上游的 [CustomOpDef.register_autograd](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/custom_ops.py#L596-L605)。它检查当前声明是否允许这样的注册，将给定的反向函数与上下文函数留给后续调用。刚接触这一段时，读者可能会问，只看到它向两个字段赋值，到底谁会来读？

回到 10.3 节定义新操作的那一刻。框架已经用 [make_autograd_impl](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L24-L52) 建立包装。去看[真正进入的选择处](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L90-L115)，若当前开启梯度且输入要求梯度，程序会使用生成的自动微分函数。否则可以直接走无梯度的前向调用。第一次带梯度的前向里，框架将当前 Autograd 层从后续键集中排除，重新分派给更低层的操作，取到结果后再调用用户提供的 [setup_context](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L52-L71)。

![图 10-16　从 Dispatcher 进入生成的 Autograd 包装，完成真实前向以后才保存边界。等参数侧发起反向，再读回同一份边界。](figures/setup.svg)

在[生成的 backward](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_library/autograd.py#L73-L88)中，可以看到框架取出先前登记的函数，调用它，随后还要处理框架自己带入的元数据位置。用户只需按对外的两个实参交还梯度，不要再为分派键手工多返回一项。本例的输出节点名字是 `GeneratedBackwardFor_rowbook_reduce_defaultBackward`，可以在[运行记录](lab/README.md#data-tests-json)里与原生的 `SegmentReduceBackward0` 对照。

C++ 扩展定义来自共享库，没有使用上面的 Python 装饰器。加载后我们对实际重载调用 `torch.library.register_autograd`。沿[公共登记接口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1234-L1251)看，也可以找到生成自动微分包装、挂到 Autograd 键上的步骤。由此可知，两份数值内核可以各自独立，它们却有可能**共用同一个错误的反向程序**。

<a id="s10-5-3"></a>

### 10.5.3　决定只存边界以后，反向要多做什么

给定行长 $[1,0,2,0]$，我们要求 `repeat_interleave` 产生三个接收编号。为什么特地写了 `output_size`？在这一版本的[共同入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.h#L18-L45)中，会先取得重复次数的连续表示与累计值。若没有给出结果长度，路径需要从累计值末端读取一个数来确定输出大小。若给了已经由输入形状确定的 $E$，就可以用它准备结果。对异步设备，[接口说明](https://docs.pytorch.org/docs/2.10/generated/torch.repeat_interleave.html)也提示这能避免为确定输出形状而发生的流同步。

对 CPU 的一个有效输入，[compute_cpu](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.cpp#L18-L38)能够用累积区间将每个输出位置填成当前行号。例如第 2 行的重复次数为 2，累计到 3，于是把位置 1 与 2 都填成 2。程序在这里还会检查给出的结果长度与最终累计值。这个检查只与当前操作有关，不能代替整张 `ptr` 的验证。整体平移的反例连相邻差都没改变。

![图 10-17　从边界取差，沿行长作累计，再填接收编号。左侧输入本来已经有一个与总长度相同的尺寸。](figures/repeat.svg)

现在出现一项可以交给运行时的选择。我们可以只保留九个边界，在一轮反向中生成 140 个编号。也可以让拓扑生产者在上游建立一次编号表，交给前向和反向共同使用。前者留的长寿命对象小，后者可能少做重复工作。若拓扑随每一步变化，前后两次使用必须绑定同一版关系。若图编译器认为生成操作可以提前，这笔临时存储还可能活得比预想更久。

<a id="s10-5-4"></a>

### 10.5.4　不改变数据值，仍然能让反向失败

假设一个异步数据管线看到旧的边界已经完成归约，准备把这块缓冲交给下一批。先模拟一次最轻微的复写。第一次前向后，把本来就是 1 的第二个边界再写成 1。

```python
import torch
from rows import correct
from testing import sample
x, p, g, _ = sample()
y = correct(x, p)
p.view(-1)[1] = 1
assert p.tolist() == [0, 1, 1, 3, 3]
try:
    torch.autograd.grad(y, x, g)
except RuntimeError as err:
    assert "version" in str(err)
else:
    raise AssertionError("missing saved tensor check")
```

[第二份边界记录](lab/README.md#data-bounds-json)给出保存时版本 0、读取时版本 1 的错误。普通有版本计数的张量通过视图写入后，读者仍然可以观察到改动。第 7 章介绍过，引擎正常解包时会按[保存的版本核对](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/csrc/autograd/saved_variable.cpp#L160-L194)。这里没有通过外层保存钩子改变它的工作方式。

把 `ptr` 挂成一个随意的 Python 属性，想让这个错误消失，并不会使新旧关系一致。若真实的下一批刚好把边界改成 $[0,1,2,3,3]$，第 1 条消息在反向时就可能被错误地送给另一个接收者。原来应读第 2 行的 $(-3,4)$，现在读到第 1 行的 $(7,3)$。两种行号都合法。

![图 10-18　当下一批仍然有四个接收者和三条消息，形状与首尾都查不出跨版本错配。沿第二条消息比较前后两份行号。](figures/revision.svg)

先给这张图写下一项责任，反向完成以前，谁保证手里的这份关系仍然属于当初那次前向？编译器能帮你处理许多存储关系，但无法从一组相同的长度猜出外部网格哪一帧已经更换了邻居。

<a id="s10-6"></a>

## 10.6　两倍的反向，为什么能通过二阶检查

<a id="s10-6-1"></a>

### 10.6.1　让三份实现只在一行上有差别

现在重现评审报告。三个操作分别叫 `rowbook::reduce`、`rowbook::double`、`rowbook::cut`。它们都有相同的前向、假实现与上下文设置，都接受相同的两个输入。后两份是故意构造的错误程序。保留这样的负例可以帮助回答一个很实际的问题，今后哪项测试失效时，团队会最晚在什么时候发现？

| 程序 | 反向给消息的返回值 | 预期故障 |
|---|---|---|
| `reduce` | `dx` | 参照候选 |
| `double` | `dx * 2` | 数值被重复放大 |
| `cut` | `dx.detach()` | 第一次梯度数值正确，继续求导的关系断开 |

每次都先算 10.5 节定义的 `dx`。其中两倍错误可以代表在两处都加回了同一份贡献。切断错误则可以代表某个底层调用虽然给出了正确的数字，却没有留下可继续求导的连接。

先运行 [testing.py](lab/testing.py) 中的核心三项，固定双精度，固定一份不对称的上游梯度。这里 `gradcheck` 与 `gradgradcheck` 只将消息当成待微分的输入，边界保持不变。

```python
import torch
from rows import correct, double, cut
from testing import sample
for op in (correct, double, cut):
    x, p, g, _ = sample()
    registration = torch.library.opcheck(op, (x, p), raise_exception=False)
    def f(z):
        return op(z, p)
    first = torch.autograd.gradcheck(f, (x,), raise_exception=False)
    second = torch.autograd.gradgradcheck(
        f, (x,), grad_outputs=(g.requires_grad_(),), raise_exception=False)
    print(op._name, list(registration.values()), first, second)
```

请先写下预测，再看[第一次运行](lab/README.md#data-tests-json)与[第二次运行](lab/README.md#data-tests-json)。

| 实现 | 默认 `opcheck` 四项 | `gradcheck` | `gradgradcheck` |
|---|---|---|---|
| 正确注册 | 全部通过 | 通过 | 通过 |
| 两倍反向 | 全部通过 | 失败 | 通过 |
| 切断回传 | 全部通过 | 通过 | 失败 |
| 原生段和 | 此处未跑注册检查 | 通过 | 本机构建报告反向操作的导数未实现 |
| 原生编号加归并 | 此处未跑注册检查 | 通过 | 通过 |

这个结果会迫使我们放弃一种直觉，后面一列检查更高的阶数，所以它必然覆盖前面一列。要读懂这张表，先把每列究竟调用了谁标出来。

![图 10-19　给三个程序盖住名字，先从三项结果反推出可能的失效位置。第二列与第三列哪一项更强？](figures/checks.svg)

<details>
<summary>对照例题 · 逐项揭晓登记与独立检验的结果</summary>

| 条件 | 结果与判断 |
|---|---|
| 反向 乘二，再看独立斜率与整图 关 | 通过的注册子项 4。一阶 失败，局部二阶 通过。 |
| 反向 正常，再看独立斜率与整图 关 | 通过的注册子项 4。一阶 通过，局部二阶 通过。 |
| 反向 乘二，再看独立斜率与整图 开 | 通过的注册子项 4。一阶 失败，局部二阶 通过。 真实前向的斜率 -3，收到 -6。参数收到 90，整图二阶 56。 |

</details>

<a id="s10-6-2"></a>

### 10.6.2　注册检查从哪里取得期望答案

从 [torch.library.opcheck 的定义说明](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1625-L1657) 读四项默认检查，再看[内部选择列表](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/generate_tests.py#L149-L171)。这四项测试各自有一项不可替代的责任。

**声明。** `test_schema` 检查实际调用是否符合声明中的修改和别名关系。例如，一个声明返回新表的操作直接把输入还给调用者，即使逐项数字全对，接口仍然不合格。

**求导登记。** `test_autograd_registration` 检查求导公式是否接在正确的分派位置。本章三个操作都用了合法入口。把乘数从 1 错写成 2 并不会使登记位置改变。

**假张量。** `test_faketensor` 让实数值调用和元数据调用相互对照。10.4 节已经看到，在一份具体的构建上，即使检查说明列出了步幅，实际能够发现的失配仍需要用反例确认。

**图中与图外的一致性。** `test_aot_dispatch_dynamic` 对比立即执行与相应图执行的结果和适用的梯度。在[具体帮助函数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/testing/_internal/optests/aot_autograd.py#L116-L160)里，可以看见它如何将输出组成供求导的量，再分别调用原程序与编译程序，比较两边的结果。若两边都调用我们的两倍公式，它们完全可能一起给出两倍。

为了把框架测试和开头的报告接起来，我们又做了[一项独立实验](lab/shared.py)。直接用一个标量乘所有消息，算行和，再算平方和的一半。让这个标量参与求导，第一次照常运行，第二次把整个目标交给 `torch.compile`，指定 `fullgraph=True` 与 `backend="aot_eager"`。这个后端足以检查图中与图外的梯度。后面的机器代码调度另做实验。

读[两条执行记录](lab/README.md#data-shared-json)中的 `twice`。损失的求导节点从 `DivBackward0` 变为 `CompiledFunctionBackward`，损失都是 22.5，参数梯度两次都是 90。现在单独问一句，给这个标量增加一点点，损失真的会以 90 的斜率变化吗？

![图 10-20　两条运行路线在求导处重新汇合到同一份用户规则。编译前后相同，证明的是哪一条横向关系？](figures/shared.svg)

这四项通过，支持把它作为一个能被这些框架机制处理的操作继续调查。若作者把表头直接写成“梯度已经验证正确”，请他把[接口对两类检查的区分](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/library.py#L1685-L1693)也读完。测试的覆盖面还随输入而变。只用不求导的输入，或只用不含空行的样本，根本没有启动我们最关心的几条路线。

<a id="s10-6-3"></a>

### 10.6.3　在前向上加一点，手工推翻 90

我们让这个算子完成一个可以逐格验证的标量任务。仍用上节的 $G$，把输出与它对应位置的乘积相加，记作 $F(X)$。原始值为 30。只把 $X$ 的第 1 行第 0 列从 3 改成 $3+h$，其他位置不动。这个变化只会加到输出的第 2 行第 0 列，那里对应的 $G$ 是 −3。因此 $F(X+hD)=30-3h$，$D$ 只在被选的那个位置为 1。

把增量换成相反数再算一遍。两次都只调用真实前向。相减后除以 $2h$，应当得到 −3。这个数字不依赖用户登记的反向程序。

```python
import torch
from rows import double
from testing import sample
x, p, g, _ = sample()
d = torch.zeros_like(x)
d[1, 0] = 1
h = 2.**-10
def value(z):
    return (double(z, p)*g).sum()
with torch.no_grad():
    numerical = (value(x+h*d) - value(x-h*d)) / (2*h)
reported, = torch.autograd.grad(value(x), x)
assert numerical.item() == -3.
assert reported[1, 0].item() == -6.
```

![图 10-21　两次前向给出斜率 −3，登记的反向却送回 −6。两条路径第一次分歧发生在什么时候？](figures/difference.svg)

[gradcheck 的原理说明](https://docs.pytorch.org/docs/2.10/notes/gradcheck.html)可以帮助你将这项手算扩大到更多输入和输出。本例使用很小的、可精确表示的数和双精度。面对真实的低精度输入、分段不可导点、共享地址和随机过程，还需要另行处理舍入、扰动步长、可微性和重放条件。软件版本与条件不同，不能照抄一个误差阈值。

现在让一个共享标量参数 $a$ 同时缩放三条消息。模型输出为 $aY$，损失为其平方和的一半。因为 $Y$ 的平方和是 $2^2+(-1)^2+2^2+6^2=45$，得到

$$
L(a)=\frac{45}{2}a^2,\qquad L'(1)=45.
$$

这也解释了[重启进程后](lab/README.md#data-shared-json)用两次真实前向差分得到的 `forward_fd=45`。把 $a=1$ 交给原生路径与三份注册。前向都是 22.5。正确实现交回 45，错误版本交回 90。按学习率 0.01 执行一步下降，参数分别从 1 走到 0.55 和 0.10。此时即使还没有比较完整的参数曲线，也已经可以拒绝改动。

回到原始 B 图。我们的[整段连接试验](lab/testing.py)先按原编号取源特征，乘输入权重，再按接收行排序。正确梯度为 $[-7,17,-7,1,10,7]$。两倍反向给出 $[-14,34,-14,2,20,14]$。它解释了同一份错误怎样穿过置换、取数和乘法，最后到达 89 号边。

<a id="s10-6-4"></a>

### 10.6.4　为什么 gradgradcheck 给刚才的程序放行

这次需要真的走进[双重检查的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/gradcheck.py#L2271-L2297)。它构造了一个新函数。新函数先调用给定操作，再根据传进来的上游做 `autograd.grad(..., create_graph=True)`，把得到的梯度作为自己的输出。然后它把这个新函数连同原输入与上游一起交给 `gradcheck`。

换成这张四行三列的表，框架此时检查的对象可以记成 $B(X,G)$。在正确程序里，$B(X,G)=A^\mathsf{T}G$。在错误程序里，实际交出去的函数为

$$
B_{\rm bad}(X,G)=2A^\mathsf{T}G .
$$

它不依赖 $X$ 的数值，对 $X$ 的导数为零。它对 $G$ 的变化却十分明确。若把第 2 行的上游第一项增加 $h$，这个错误的反向会让两条消息的相应梯度各增加 $2h$。在这个**反向函数**上做数值差分，结果是 2。让 Autograd 沿它内部合法的乘 2 与取行继续求导，结果也是 2。二者相符。

![图 10-22　上半图扰动真实消息看前向，下半图扰动上游看登记的反向。第二条差分没有重新检查第一条等式。](figures/gradgrad.svg)

这也解释了为什么切断版本恰好给出相反的测试结果。拿一份新的 $G$ 重新调用切断版反向，它会给出真正的 $A^\mathsf{T}G$，第一次梯度数值正确。沿同一次调用继续追问输出怎样依赖 $G$，那条关系却已经被 `detach` 切断了。[本次 gradgradcheck](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.gradcheck.gradgradcheck.html)明确给了要求梯度的上游，因此这个差别能被看见。

如果你在写验收脚本，请为这两类故障各留一份负例。任一项测试突然变成“不管哪种坏版本都通过”，先检查这一次是否真的送入了可求导的参数和非平凡上游。

<a id="s10-6-5"></a>

### 10.6.5　同一个二阶问题，为什么能测到 14、28 和 56

现在把最难忘的一组数字算出来。固定平方损失 $L(X)=\tfrac12\lVert AX\rVert^2$，范数取所有元素的平方和再开方。选择一个方向

$$
V=\begin{bmatrix}1&2\\-2&1\\5&-1\end{bmatrix}.
$$

以输入方向为单位改变 $X$。第 0 个接收行的变化为 $(1,2)$，第 2 个接收行的变化为 $(-2+5,1-1)=(3,0)$。把 $A(X+hV)=AX+hAV$ 代入损失。沿 $h$ 做二阶导，答案为 $\lVert AV\rVert^2=1+4+9=14$。这是第一条独立参照。也可以只跑三次前向，用中心二阶差分核对。

```python
import torch
from rows import double
from testing import sample
x, p, _, v = sample()
def objective(z):
    return double(z, p).square().sum()/2
h = 2.**-10
with torch.no_grad():
    numerical = (objective(x+h*v) - 2*objective(x)
                 + objective(x-h*v)) / (h*h)
assert numerical.item() == 14.
```

第二条路线，调用错误的反向得到**报告中的一阶梯度**。它等于 $2A^\mathsf{T}AX$。在两份邻近的输入上各重新运行这个程序，再对返回的一阶梯度作差分，得到 $2A^\mathsf{T}AV$。展开为三行 $[(2,4),(6,0),(6,0)]$。沿 $V$ 再点乘，答案是 28。这里的一阶程序已经错了一次，差分忠实反映了它造成的变化。

第三条路线，用框架沿平方损失连续做两次求导。第一次反向得到 $2A^\mathsf{T}Y$。给它一个方向 $V$，沿着这段反向对 $Y$ 传回 $2AV$。但 $Y$ 本身是自定义操作的输出。要继续回到消息 $X$，框架再次调用同一份错误的反向，结果变成 $2A^\mathsf{T}(2AV)$。最终方向值为 56。

```python
import torch
from rows import double
from testing import sample
x, p, _, v = sample()
loss = double(x, p).square().sum()/2
dx, = torch.autograd.grad(loss, x, create_graph=True)
hv, = torch.autograd.grad(dx, x, v)
assert hv.tolist() == [[4, 8], [12, 0], [12, 0]]
assert (hv*v).sum().item() == 56.
```

![图 10-23　沿三条路径各数一遍错误乘数。只取前向、差分已报梯度、递归调用两次反向，得到三份不同的数。](figures/three.svg)

<details>
<summary>对照例题 · 沿每条路径统计遇见几次错误规则</summary>

| 条件 | 结果与判断 |
|---|---|
| 反向乘数 2 | 每次回传乘 2。由小例的依赖关系推算。 前向差分 14 · 已报梯度差分 28 · 连续两次回传 56 |
| 反向乘数 4 | 每次回传乘 4。由小例的依赖关系推算。 前向差分 14 · 已报梯度差分 56 · 连续两次回传 224 |

</details>

| 检验问题 | 只靠哪条计算得到 | 正确版 | 两倍版 |
|---|---|---:|---:|
| 真正损失的方向曲率是多少 | 三次前向 | 14 | 14 |
| 当前程序报告的梯度如何变化 | 两次独立的一阶求导后差分 | 14 | 28 |
| 框架沿当前求导图再走一次会得到什么 | 一次前向，连续两次反向 | 14 | 56 |

还记得局部 `gradgradcheck` 吗？在那里，$G$ 是交给这段反向的独立输入。这里 $G=Y$，它还要经由原操作回到 $X$。多出来的这条依赖，恰好让同一个错误有机会再发生一次。看到 14、28、56 三个数字，就能知道下一份测试应该避开哪一段共享实现。

<a id="s10-7"></a>

## 10.7　为什么反向会抢在前向检查之前取数

<a id="s10-7-1"></a>

### 10.7.1　从一个参数列表找出真正跨图的东西

把两倍错误修好以后，评审还没有结束。回到之前的保存设计。`setup_context` 只留下一张很小的边界表，反向才根据它形成编号。假如你负责内存规划，会不会据此给这份训练图只预留五个 int64 的长期空间？

先做一个能直接检查这件事的实验。[partition.py](lab/partition.py) 用 AOTAutograd 记录同一份平方损失的联合图，再分别交给两个分区函数。所谓分区，就是给已经有前向与反向依赖的图选一条交接界线。哪些值要在前向产生、带到反向去，哪些工作可以放到反向再算，会改变界线两边的程序。实验在分区以后给两边各安装一份 FX 解释器。解释器在节点执行前记录它的完整名字，随后照常运行。

这次只观察分区，不生成机器代码。前向可见的用户输出是损失标量，实际前向图的返回项要多一些。先看 [default_partition](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1013-L1047)。读[第一份图记录](lab/README.md#data-graphs-json)中的 `default_custom.fw.code`。从两个占位输入开始，`primals_1` 是消息，`primals_2` 是边界。归约、平方、求和、除以 2，末尾的返回项是

```text
return (div, primals_2, reduce)
```

其中 `div` 是 22.5，`primals_2` 保留输入边界，`reduce` 是归约后的四行结果。后者将被平方损失的反向使用。虽然我们的归约反向不需要原消息和输出，**下游的反向可以有自己的需要**。因此只查自定义操作里的 `save_for_backward` 仍然不能决定整张图的存储量。

![图 10-24　从前向图的三个返回值分别追到读者。哪一项给调用者，哪两项留给下一张图？](figures/default.svg)

再看对应的 `bw.code`。它从损失的上游得到四行权重，再取边界的两个切片，相减、重复位置号，最后调用 `index_select`。原始函数里写的那段返回程序，确实出现在这次分区所得的反向图里。

<a id="s10-7-2"></a>

### 10.7.2　同一张联合图可以切在另一处

现在把同一份训练交给 [min_cut_rematerialization_partition](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2951)。阅读它时先记住，这种分区允许在保存和重新计算之间作选择。具体策略还会看可用的操作、大小、成本估计和配置。[保存集合选择处](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3011-L3026)给了继续调查的入口。我们这里不靠函数名推断它一定省空间，直接读本次输出。

```text
return (div, reduce, repeat_interleave)
```

边界没有原样跨过去。它被取了两个切片，作差、生成重复的行号，**已在前向图中**。反向接到的是 $[0,2,2]$。沿这一分支读完，反向直接按收到的行号取对应的上游，不再负责生成它们。

| 在这次分区里 | 默认方案 | 最小割方案 |
|---|---|---|
| 实际用户损失 | 22.5 | 22.5 |
| 供平方损失反向的结果 | $[4,2]$ 的归约结果 | 同左 |
| 供归约反向的结构 | 5 项原始边界 | 3 项接收行号 |
| 在哪一侧生成三项编号 | 反向 | 前向 |
| 消息梯度 | $(2,-1),(2,6),(2,6)$ | 同左 |

![图 10-25　用同一组输入数值，将切分线向右移过构造行号的一段。反向的输入从五个边界变成了什么？](figures/cut.svg)

<details>
<summary>对照例题 · 在两次分区实录中寻找行号</summary>

| 条件 | 结果与判断 |
|---|---|
| 分区 默认 | 在反向图里找到 aten.repeat\_interleave.Tensor。 前向末行 · return (div, primals\_2, reduce) · 消息 1 梯度 \[2, 6\]。 |
| 分区 最小割 | 在前向图里找到 aten.repeat\_interleave.Tensor。 前向末行 · return (div, reduce, repeat\_interleave) · 消息 1 梯度 \[2, 6\]。 |

</details>

在小例子里，这份边界本来就比编号多两项。若调用者已经持有原表，保留它的引用未必需要额外申请一份 40 B 的新存储。反过来，新生成的编号即使逻辑上只有 24 B，可能是一笔实实在在的新增分配。换成 140 条消息、九个边界，逻辑大小关系还会反过来。换了规模，应当重新取图，不能断言这个分区器总选同一侧，更不能直接拿两种表的逻辑差做实测峰值。

下面这段检查直接问已记录的图。要进一步复查，读者可以改 `sample` 的形状，重新生成两份图，并核对每份前向末尾真正返回了哪些项。

```python
import json
from pathlib import Path
q = json.loads(Path("work/first/graphs.json").read_text())
name = "aten.repeat_interleave.Tensor"
a, b = q["default_custom"], q["cut_custom"]
assert name in a["bw"]["nodes"] and name not in a["fw"]["nodes"]
assert name in b["fw"]["nodes"] and name not in b["bw"]["nodes"]
assert a["gradient"] == b["gradient"]
```

<a id="s10-7-3"></a>

### 10.7.3　进入 Inductor，原来的节点名字消失了

到这里为止，最小割前向图里先出现自定义归约，后出现 `repeat_interleave`。若你沿文本顺序读，会认为输入边界至少已经在归约函数内部被检查过一次，构造编号时可以放心了。这个判断要再过一关。

看两项工作各自读取的输入。求和用到消息表和边界。生成接收行号只需要边界和消息数。两者之间并没有“先用求和结果，再据此计算接收行号”的数据关系。把验证埋在一个编译器不能展开的函数内部，也不自动给另一位使用者建立一条数据依赖。

[compile_cpu.py](lab/compile_cpu.py) 用两个全新的本地编译缓存分别取一次真实 Inductor 输出，限定完整捕获与静态形状。先跑通正确输入，核对损失和梯度。再到生成的 Python 调度包装里找关键调用。不要只搜 `repeat_interleave`。这份构建有一条[重复编号的分解规则](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L1194-L1214)。满足相应条件时，它可以把这个操作写成累计和、位置序列、右侧插入点查询以及边界处理。在给定的静态结果长度下，本次记录走到了这条表达。

把实现中的核心拿出来手算。行长为 $[1,0,2,0]$，累计长度 $[1,1,3,3]$。给消息位置 0、1、2 各找第一个**严格大于**它的累计长度所在的位置。0 对应第 0 行。1 跨过两个相等的 1，找到第 2 行。2 也是第 2 行。若用左侧插入点，1 就会落在前一段的右边界上。

```python
import torch
lengths = torch.tensor([1, 0, 2, 0])
ends = lengths.cumsum(0)
positions = torch.arange(3)
assert torch.searchsorted(ends, positions, right=True).tolist() == [0, 2, 2]
assert torch.searchsorted(ends, positions, right=False).tolist() == [0, 0, 2]
```

![图 10-26　把每条消息的序号放进累计长度表。遇到两个 1 时，正确的右侧查询要从哪个位置继续？](figures/search.svg)

读[生成包装的首轮原件](lab/README.md#data-compiled-json)。前向执行片段中，第一段生成代码先准备差和位置，随后调用 `aten.cumsum.default`，再调用 `aten.searchsorted.Tensor`，之后才出现 `rowbook.reduce.default`。返回时把后续需要的结果留给反向。用第二个独立缓存得到的[另一份记录](lab/README.md#data-compiled-json)可以复核这组先后关系。

| 观察的位置 | 构造接收行号与归约的关系 |
|---|---|
| 原始 Python 训练程序 | 求和先跑，反向时才要求行号 |
| 默认分区所产生的 FX 图 | 分别在前向与反向中 |
| 本次最小割分区所得的 FX 图 | 同在前向，按解释器顺序求和在前 |
| 本次 Inductor 生成的执行包装 | 行号准备的一部分先于自定义求和 |

不要把这四份记录当成从一次执行中截取的四个连续镜头。两个分区是独立的受控实验，Inductor 另走自己的编译流程。可以直接证明的是，最后一份实际程序中的索引准备已经先消费了这张边界表。若一项检查必须发生在所有消费之前，放在归约实现里面已经太晚。

<a id="s10-7-4"></a>

### 10.7.4　报错信息没有变化，怎样证明执行顺序变了

我们选用整体平移一格的边界 $[1,2,2,4,4]$ 复核。它不符合本章约定，真实求和函数会先查到端点错误。它的差仍为 $[1,0,2,0]$，因此提前发生的行号准备只会接触合法的长度和总数。无需让非法下标抵达底层归约。

直接执行和编译执行自然情况下都报告 `endpoints`。只保留异常类型和文本，读者完全看不出这两次有先后差别。为此程序在生成包装的几个调用行记录了执行前的到达顺序。它另做一项控制，在走到生成的 `searchsorted` 这一行时，由观察器主动抛出名叫 `TeachingStop` 的异常。这个名字特意和真实库错误区别开来。对照的作用是验证谁有机会先停止程序。

![图 10-27　上方是没有注入中断的观测，下方在查询前主动停止一次。两份自然报错相同，抵达它之前走过的路却不同。](figures/order.svg)

<details>
<summary>对照例题 · 对同一个平移输入重放调用行</summary>

| 条件 | 结果与判断 |
|---|---|
| 执行方式 编译，在生成包装的查询行主动停止 关 | 生成包装中的到达记录 · aten.cumsum.default → aten.searchsorted.Tensor → rowbook.reduce.default · ValueError endpoints |
| 执行方式 即时，在生成包装的查询行主动停止 关 | 生成包装中的到达记录 · 没有观测到这些调用行 · ValueError endpoints |
| 执行方式 编译，在生成包装的查询行主动停止 开 | 生成包装中的到达记录 · aten.cumsum.default → aten.searchsorted.Tensor · TeachingStop controlled stop before search |

</details>

立即执行没有走到生成包装的这条查询，结果仍是端点错误。编译执行先收到教学中断，尚未进入自定义操作。撤掉中断，恢复原来的端点错误。这份试验验证了先后关系，不能拿注入的异常去报告某个真实内核故障。

还有一项完全不用注入的对照。[plan.py](lab/plan.py) 先用五项边界导出静态模块，然后给直接调用和导出模块相同的六项输入 $[1,1,2,2,3,4]$。该请求既违反原始端点约定，也与导出时的边界长度不符。立即执行先报 `endpoints`，导出模块先报 `p.size()[0] == 5` 的守卫失败。再换回长度五但整体平移的边界，守卫允许进入，里面又会拒绝端点。

于是，线上一次异常最先报在形状、下标准备或归约函数，并不能独立说明最早失去保证的位置。首先要查，这一份输入究竟在什么地方第一次被确认可以给所有下游使用。

<a id="s10-8"></a>

## 10.8　由调用者持有已验证的关系

<a id="s10-8-1"></a>

### 10.8.1　把边界挡在所有消费者之前

上一节暴露的困难，是上游希望一次验证就能给整段执行提供保证，验证代码却只属于其中一个节点。下一位程序员建议把 `validate` 移到外面，写成两行，先检查 `ptr`，再把同一份 `ptr` 交给模型。

这样做先解决了调用次序，却还要确认能否保住检查结论。设生产者和消费者共享这张表。检查通过后，生产者在下一帧原位更新它。新的表甚至仍然合法。消费者读到的是另一份关系。**你验证的那份数据，必须就是接下来实际消费的那一份。**

本章的 [Plan](lab/plan.py) 针对同一个 CPU 进程内、可明确交接所有权的情况，选择以下实现。

1. 先检查类型与大小，在调用方保证输入暂时稳定时取得边界的独立副本。
2. 在副本上检查原始位宽、端点、范围和单调性。记下消息数、接收行数与拓扑修订标识。
3. 从已验证的副本一次性生成接收编号，保存在对象内部。之后的计算入口接收这份编号，避免在候选程序内部再从外部边界派生索引。
4. 每次提交核对修订、消息数和输入约束。对外提供的编号查询只还给调用者一份副本。参与数值计算的是内部的那一份。
5. 若拓扑发生变化，生成新的计划，保留旧计划直到原来的读者全部归还。

![图 10-28　外部输入改变以后，旧请求仍沿自己的编号表执行。新修订必须用另一份计划，不能就地覆盖正在使用的那一份。](figures/snapshot.svg)

<details>
<summary>对照例题 · 在下一批请求中尝试复用</summary>

| 条件 | 结果与判断 |
|---|---|
| 新拓扑的处理 拒绝旧修订 | 在进入执行器前拒绝。原因 topology revision。 |
| 新拓扑的处理 重建计划 | 行 1 应返回 \[3, 4\]，实际返回 \[3, 4\]。 新计划与请求一致。 |

</details>

先用两轮拓扑测试它。消息数量不变，只有一条消息的目的行改变。

```python
import torch
from plan import Plan
from testing import sample
x, p, g, v = sample()
first = Plan(x, p, "r1")
p[2] = 2
second = Plan(x, p, "r2")
assert first.ids().tolist() == [0, 2, 2]
assert second.ids().tolist() == [0, 1, 2]
assert first.apply(x, "r1")[1].tolist() == [0, 0]
assert second.apply(x, "r2")[1].tolist() == [3, 4]
try:
    first.apply(x, "r2")
except ValueError as err:
    assert "revision" in str(err)
else:
    raise AssertionError
```

[实际记录](lab/README.md#data-plan-json)里，用 `aot_eager` 执行的数值函数接收消息、准备好的编号和接收行数。我们还将一个故意无效的输入交给计划构造器，再放一个只负责登记到达次数的消费者。计数列表保持为空。真正值得检查的是，有没有一个非法输入有机会越过入口并在任何地方被提前使用。

<a id="s10-8-2"></a>

### 10.8.2　给计划对象写清它的能力边界

这个原型靠三个条件成立。第一，生产者能保证复制期间没有写入竞争。若由另一个线程或设备流异步发布新数据，取得快照以前仍需有就绪依赖。复制本身不能让一段正在改变的内存变成同一时刻的完整记录。

第二，修订标识由可信上游提供。若连接枚举、点序、合批关系或输入消息的排列发生变化，新的标识必须能反映它。即使边界数组字节完全相同，只要消息顺序已经不再指向那些接收者，也必须拒绝复用。当前 `Plan` 不能从数值张量识别它实际对应哪一次外部采集。

第三，内部执行者承诺只读。计划不把内部编号直接作为外部查询结果，仍会将真实索引传给被信任的计算函数。[负例](lab/README.md#data-plan-json)用一个故意违约的消费者在索引上原位加 0。下一次提交时，版本检查拒绝它。这个观察只说明普通 PyTorch 修改在该例中能被发现。它不能追溯性地修复已经执行的工作，也不能替代线程同步、设备上的生命周期管理或对外部指针写入的限制。

![图 10-29　修订号、拷贝快照、版本计数分别检查哪一件事？逐一遮住它们，构造一种其余检查都能通过的错误。](figures/guard.svg)

静态形状还不等于静态拓扑。若每一批都恰好有八行、140 条消息，却有不同的身份与连接，行号表仍需重建。相反，如果只改变每条边上的数值而接收关系不变，结构计划有机会跨层或跨步复用。下面给这项机会标上真实的时间范围。

<a id="s10-8-3"></a>

### 10.8.3　一份包装到底贵多少

对照[随书计时程序](lab/compare.py)，我们用同样的输入，准备了七个入口。比较的两个终点分别为拿到前向结果、拿到前向与给定上游对应的消息梯度。第二个终点包括反向，但**不包括**损失网络与参数更新。这一小段要回答的是接入边界增加了什么，不负责预报整个训练作业的时间。

| 记录中的名字 | 计时开始时已经具备 | 计时以内的工作 |
|---|---|---|
| `native` | 已验边界 | 直接调用原生段和 |
| `checked` | 原始边界 | 逐次检查后调用相同段和 |
| `custom` | 原始边界 | Python 注册、同一检查和前向、登记的取行反向 |
| `composition` | 已验边界 | 逐次生成行号并用原生组合 |
| `cached` | 持有已验证计划 | 检查修订、形状、版本，再用已备行号 |
| `rebuild` | 原始边界 | 每次取快照、验证和建立计划，再执行 |
| `cpp` | 原始边界 | 已加载的 C++ 注册，内部核验与累加，登记的取行反向 |

公平的比较应先选同一个问题。例如，比较 `native` 和 `checked` 可以问多做一次主机检查要付多少。比较 `checked` 与 `custom` 的前向，可以研究相同数值程序多一层注册包装的影响。把反向也算上，后一对已经换过反向实现，差值还包含不同的保存和读取。比较 `cached` 与 `rebuild` 只能说明同一拓扑连续复用的价值，不能把重建成本从每次都变化的请求里删掉。

这次在 AArch64、单线程、PyTorch 2.10.0+cpu 上测试。小例子为 140 条消息、37 通道、八个接收者。大例子把同一行长模式重复 32 次，得到 4,480 条消息、256 个接收者，仍为 37 通道。输入为相同的 FP32 小整数。另有一组只改小输入的布局，保持数值不变。每份请求用全部输出值和预期的上游读回作核对。计时范围外先记录建计划的成本，各路径分别记录第一次观测，然后预热三轮，再交错运行 21 轮。小例每个计时段调用十次，大例三次，按调用次数折回单次。首次观测包含进程内已有操作造成的环境状态，不能称为从零启动整个服务。

![图 10-30　先把已经完成的准备画在计时框左侧。比较时只在含义一致的两条线上求差。](figures/boundary.svg)

从[进程一](lab/README.md#data-timing-json)抽出中位数，单位为微秒。下表中“前后向”都使用指定的非均匀上游，未测完整迭代。

| 路径 | 小输入前向 | 小输入前后向 | 小输入间隔布局前后向 | 大输入前后向 |
|---|---:|---:|---:|---:|
| 原生已查 | 5.33 | 32.48 | 42.64 | 261.20 |
| 逐次查验 | 12.02 | 40.71 | 52.14 | 311.98 |
| Python 注册 | 23.93 | 95.22 | 107.31 | 306.51 |
| 重新生成编号的组合 | 23.13 | 55.58 | 57.31 | 369.17 |
| 已有计划 | 16.13 | 46.84 | 47.83 | 356.58 |
| 重建计划 | 36.27 | 73.25 | 74.26 | 432.08 |
| C++ 注册 | 11.57 | 76.15 | 78.51 | 227.17 |

这张表足以拒绝“有新的操作名就更快”。对于小的紧排输入，带相同检查的两份前向分别为 12.02 和 23.93。按每轮配对，`custom` 减 `checked` 的差值中位数为 11.89 微秒。[第二个进程](lab/README.md#data-timing-json)重排后为 11.79 微秒。这里的“包装成本”包含当前执行方式中为经过新接口所做的工作，不能当作所有 Dispatcher 调用固有的固定收费。

再看带反向的大输入。这两条路径的同轮差中位数变成 −3.80 和 −3.61 微秒。数据很接近，且反向已不同。若有人取大输入这一列，声称 Python 包装本身能省几微秒，就把上面第一份对照的问题换掉了。C++ 版本在本机该形状下有继续评估的理由，但它在小输入上并没有给出同样的排序。

![图 10-31　把小输入和大输入各画成一组。限定需要继续求导以后，哪些看起来很快的数还要先排除？](figures/cost.svg)

<details>
<summary>对照例题 · 拆开前向与一次回传，复查每轮配对差</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 一，消息 140 紧排，包括一次反向 关，同轮差 注册减查验 | custom 中位数 23.93，checked 中位数 12.02 微秒。 21 轮逐轮相减，差的中位数 11.89 微秒。这次比较没有计完整的训练步。 |
| 进程 二，消息 140 紧排，包括一次反向 关，同轮差 注册减查验 | custom 中位数 24.05，checked 中位数 12.14 微秒。 21 轮逐轮相减，差的中位数 11.79 微秒。这次比较没有计完整的训练步。 |
| 进程 一，消息 140 有间隔，包括一次反向 关，同轮差 注册减查验 | custom 中位数 28.46，checked 中位数 16.24 微秒。 21 轮逐轮相减，差的中位数 12.14 微秒。这次比较没有计完整的训练步。 |
| 进程 一，消息 140 紧排，包括一次反向 开，同轮差 注册减查验 | custom 中位数 95.22，checked 中位数 40.71 微秒。 21 轮逐轮相减，差的中位数 54.37 微秒。两边的反向也有差别。 |
| 进程 一，消息 140 紧排，包括一次反向 关，同轮差 重建减复用 | rebuild 中位数 36.27，cached 中位数 16.13 微秒。 21 轮逐轮相减，差的中位数 20.22 微秒。这次比较没有计完整的训练步。 |

</details>

<a id="s10-8-4"></a>

### 10.8.4　给每条候选写出进入条件

如果你维护通用框架，可以先把[选择函数](lab/observe.py)当作一份可以被质疑的保守起点。未通过完整输入检查的请求不进入任何候选。在本章 CPU 输入范围内，普通值或只需一次反向，先保留原生段和。若请求还要继续求导，已经观察到原生段和在这份构建上的限制，可以先用原生编号组合。固定的关系且可由上游持有时，再测试已准备编号的路线。

这张表把可用性筛选安排在比较成本之前。比如在这份大输入里，C++ 探针有可观的比较价值。若要将它变成产品默认，还需用生产的行长分布、编译选项、版本覆盖与线程条件重测。若当前的普通组合已经完成用户要求，且这段工作只占端到端少量时间，维护一个新的跨版本接口就未必是最好的投资。原型的作用，是让团队能先以明确的条件拒绝不合格路线，再提出下一次有区分力的试验。

<a id="s10-9"></a>

## 10.9　从力训练走到设备验收

<a id="s10-9-1"></a>

### 10.9.1　算出来的力完全正确，为什么参数只收到一半

现在让这个分段操作进入一份更接近真实科学软件的请求。看 [MACE 的力计算](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L49)和 [NequIP 中从能量取得梯度的入口](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L229)。程序从能量向位置求导并取负，训练时还要考虑是否构造这一次导数的求导图。读到这里，维护算子的工程师需要追问，应用是只交付一次力的预测，还是要让力的误差参与参数训练？

用一个刻意简单的标量模型把区别留在纸上。让三个输入坐标为 $q=(2,3,-1)$，一个参数 $a=2$，消息为 $aq$。仍用相同边界，只有第 0 行和第 2 行非空。定义能量为输出平方和的一半，力为能量对输入坐标的负梯度，最后以力的平方和的一半训练参数。这只是一个合成的导数验收任务，不承担具体材料的物理建模。

两条非空行分别为 $aq_0$ 与 $a(q_1+q_2)$。因此

$$
E=\tfrac12 a^2(q_0^2+(q_1+q_2)^2),\qquad
F=-a^2(q_0,\ q_1+q_2,\ q_1+q_2).
$$

代入本例，能量是 16，三个力分量都是 −8，损失是 96。现在先不要运行任何自动微分代码。固定坐标后，力损失为 $6a^4$。对参数的导数为 $24a^3$，在 2 处应该是 192。我们有了一份不依赖任何登记规则的答案。

![图 10-32　参数 a 在两处影响力。一处沿消息缩放返回，另一处通过与能量有关的上游返回。只截掉后一处会少多少？](figures/force.svg)

<details>
<summary>对照例题 · 在同一份力训练记录里换一份反向</summary>

| 条件 | 结果与判断 |
|---|---|
| 路径 截断 | 能量 16，力 \[-8, -8, -8\]，力损失 96。 真实目标差分约 192.00005。 实际参数梯度 96。 |
| 路径 组合 | 能量 16，力 \[-8, -8, -8\]，力损失 96。 真实目标差分约 192.00005。 实际参数梯度 192。 |

</details>

[force.py](lab/force.py) 还用普通数字做了一份数值复核，先扰动坐标，由两次能量差求每个力分量。再扰动参数，由两份力损失求参数梯度。两层中心差分得到约 192.000046。这个小误差与本章选择的有限步长有关。接下来再看[完整的对照结果](lab/README.md#data-force-json)。

| 实现 | 能量 | 三个力分量 | 力损失 | 参数梯度 |
|---|---:|---|---:|---|
| 原生段和 | 16 | −8，−8，−8 | 96 | 继续求导时报错 |
| 原生编号组合 | 16 | −8，−8，−8 | 96 | 192 |
| 正确注册 | 16 | −8，−8，−8 | 96 | 192 |
| 两倍反向 | 16 | −16，−16，−16 | 384 | 1,152 |
| 切断回传 | 16 | −8，−8，−8 | 96 | 96 |

为什么切断回传以后还有一份非零梯度？设 $z=A(aq)$。第一步求力时，程序要用到 $-a(A^\mathsf{T}z)$。最外面的 $a$ 来自消息对坐标的导数，括号里的量来自归约反向，里面还有一份通过 $z$ 传来的 $a$。若后者被 `detach`，第一次求力的数值没有变。下一轮对参数求导时只剩下外面那份变化。在这个对称的小例子里，两条贡献本来相等，因此恰好只剩一半。真实网络里的比例可以完全不同。

两倍版更有意思。第一次求力已经多了因子 2，所以送回的力损失上游也多了因子 2。再对参数求导，沿着外面的 $a$ 有一份放大两倍的贡献，穿过 $z$ 的另一条会再次经过错误归约反向，变成四倍。将原先各为 96 的两项乘上相应倍率，同时计入力损失传回的额外因子 2，得到 $2(2\times96+4\times96)=1152$。不要拿前一次故障的倍数去猜整网误差。要沿每一条仍能返回的路径数。

这个案例给后端验收增加了一条很具体的要求。对需要力梯度的模型，应交付原始标量、位置导数、导数形成的损失与最终参数梯度。只收到一张“力的最大误差为零”的报告，仍然不能批准训练路线。

<a id="s10-9-2"></a>

### 10.9.2　把 CPU 注册与设备承诺分开

本章的 `rowbook::reduce` 与 `rowcpu::reduce` 都有清楚的 CPU 限定。把一个 CPU 操作带入昇腾环境，哪几项最容易被误读？

第一项是“导入扩展后看见了这个名字的 PrivateUse1 行”。调用 [backend.py](lab/backend.py)，在首次导入扩展前后各查一次分派表。现场为 PyTorch 2.10.0+cpu 与 torch_npu 2.10.0.post7。下面取其中与前后向有关的几项。

| 操作 | 导入后在 PrivateUse1 的直接登记 | 本次有效项 |
|---|---|---|
| `rowbook::reduce` | 无 | 后端兜底 |
| `aten::segment_reduce` | 无 | 后端兜底 |
| `aten::_segment_reduce_backward` | 无 | 后端兜底 |
| `aten::repeat_interleave.Tensor` | 有 | 专用登记 |
| `aten::index_add` | 有 | 专用登记 |
| `aten::index_select` | 有 | 专用登记 |

到[扩展的兜底实现](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268)复查，会看到调用前还有[允许性判断](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/framework/utils/CpuFallbackUtils.h#L16-L35)。出现兜底项不能给我们一份本次请求已经回到主机、复制花了几微秒的证据。也不能把这项登记写成 CPU 自定义核已经有了 NPU 实现。如果要把它作为原生设备算子交付，仍要有匹配的设备实现、分派登记和可核验的实际调用。

第二项是“能立即分派，编译子图就能接住”。在本机版本，对应 `repeat_interleave.Tensor` 的[插件清单](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L4286-L4306)能定位到相关重载。转到实际安装的[直接图转换器](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/repeat_interleave.py#L4-L9)，却看见了明确的未实现分支。用八项重复次数的元数据和固定结果长度 140 实际调用，本次得到 `NotImplementedError`。对 `rowbook.reduce.default` 和 `aten.segment_reduce.default`，探针在同一入口没有取得对应的直接转换属性。

![图 10-33　同一个重复读取操作，一边有设备登记，一边在直接转换时停止。沿不同的入口决定接下来该补什么。](figures/backend.svg)

第 9 章已经看到，前端可以在到达这个位置之前重写程序。即使一项直接转换失败，也不能独断完整编译栈必然失败。反过来，看到一份离线图成功，也要问它究竟跳过了哪些工作。

<a id="s10-9-3"></a>

### 10.9.3　给已有路径一份可以接住的请求

如果拓扑固定，试着从已经确认的接收行号开始。主机先验证九个边界，准备 140 个接收编号。前向给八行、37 列的全零表做一次 `index_add`，反向用同一份编号从八行上游取回 140 行。这样一份交接故意把边界取差与行号生成移到部署前或每次拓扑更新时。它的适用条件由 10.8 节的所有权保证提供。

```python
import torch
from oracle import wide
from rows import checked, owners
q = wide()
x = torch.tensor(q["x"], dtype=torch.float32, requires_grad=True)
p = torch.tensor(q["ptr"])
g = torch.tensor(q["upstream"], dtype=x.dtype)
checked(x, p)
ids = owners(p, len(x))
y = torch.zeros_like(g).index_add(0, ids, x)
dx, = torch.autograd.grad(y, x, g)
assert ids.tolist() == q["receiver"]
assert y.tolist() == q["y"] and dx.tolist() == q["dx"]
```

这份输入由[纯列表生成器](lab/oracle.py)产生。第 0 行为空，第 1 行只有一项，另有长度 97 的长行和紧邻它的单项行。对于严查地址的实现，可以先核对长行开始于消息 40，结束于 137 之前。第 6 行只消费消息 137，最后一行消费 138 与 139。整张结果有 296 个 FP32 数值，紧排占 1,184 B。它与第 20 章会讨论的几份局部量读写字节可能出现相同数字，记账时应分开问谁在读、谁在写。

[实际 FX 记录](lab/README.md#data-backend-json)中，前向可以看到 `index_add.default`，输入梯度经过 `index_select.default` 与形状展开。把这三个节点按同样的依赖和类型交给转换器，能得到 18 项的离线 GE 子图。沿[索引加法转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L30-L62)可查索引类型调整、源广播和底表保护。反向的[按行读取](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L11-L15)可以定位到 `GatherV2`。本例最后的 `expand` 没有再增加一个独立的 GE 节点，可以对照[对应转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/expand.py#L12-L23)看相同形状时的处理。

![图 10-34　主机持有的 140 项行号分给两位读者。哪些工作不在这张离线子图的 18 个节点里面？](figures/ge.svg)

<details>
<summary>对照例题 · 更换一个入口，再问证据支持什么</summary>

| 条件 | 结果与判断 |
|---|---|
| 入口 重复读取的设备查表 | PrivateUse1: registered at ../torch\_npu/csrc/aten/RegisterNPU.cpp:34993 \[kernel\] · 这一步没有测得设备运行耗时。 |
| 入口 重复读取的直接转换 | NotImplementedError: torch.ops.aten.repeat\_interleave.Tensor ge\_converter is not implemented! · 这一步没有测得设备运行耗时。 |

</details>

这里的交付非常有限。先在 CPU 上验证了张量结果，再按一份可能的前后向表达给直接转换器送元数据。输入检查、行号的生成与搬运、真实图优化、通信、设备执行和完成等待都没有包含在 18 这个数字中。若图每一帧都变，为每一层重新上传一份编号表，刚才的提案需要重新计费。

<a id="s10-9-4"></a>

### 10.9.4　同一个测试集，CUDA 和昇腾分开签收

有人在 CUDA 的段归约源码里搜到 `DeviceSegmentedReduce`，于是把它填进了本章 37 列样本的性能报告。先查[CUDA 的 offsets 入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L588-L605)，再回到[根据输出秩选择实现的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L473-L516)。当前修订在输出秩大于 1 时有单独的 `segment_reduce_forward_kernel` 路线。我们的输出是 $[8,37]$。只用一个一维标量样本看过另一个分支，并不能说明这份请求的行为。对生成编号的操作，还可另从 [Repeat.cu](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Repeat.cu#L42-L68) 看当前流与具体调用。

[设备探针](lab/device.py)接收目标设备和一种待查路线，先用同一份 CPU 参照验证编号，再分别记录前向、第一次反向和平方损失二阶作用。输出读回与运算范围分开，每个阶段保留进入记录。若程序在某一层失败，日志应能说明最后成功的工作。已验证的是 CPU 上的预备编号和普通组合，当前昇腾设备查询返回 −8020，没有取得 GPU 或 NPU 真机活动。

给适配团队的第一份材料应当包括以下内容。

| 验收对象 | 要求交回 |
|---|---|
| 精确输入 | 九个边界、140 项编号、37 列消息和实际布局，注明结构何时改变 |
| 计算结果 | 所有输出、消息梯度、需要时的二阶方向与力损失参数梯度 |
| 实现位置 | 实际请求经过的重载、布局与设备，捕获后的节点及分解方式 |
| 运行约束 | 每一项申请与释放、输入最终读者、流与事件依赖、工作空间和交付时刻 |
| 对照条件 | 同一上游起点与完成终点，一条现有组合和候选实现，明确未通过时走哪里 |

至此我们已经有了能带到第 26 章的[测试件与交接说明](lab/contract26.md)。第一步查现有实现能否在完整的用户请求里通过，第二步才是判断是否值得设计新的设备核。若需要保留可微的反向路径，还要把那一项写到验收单最上面。

<a id="s10-10"></a>

## 10.10　实验课　给注册成功的操作做第二次验收

<a id="s10-10-1"></a>

### 10.10.1　把独立的答案放在桌上

按[实验手册](lab/README.md)准备环境。从独立章节包中的 `ch10` 目录执行，`trial` 应是新目录。默认流程不编译共享库，也不假定机器有设备。具备 Linux C++ 工具链和相应 CPU 构建时可以选择第二组命令。目录中已有两套完整的作者记录，可以先读后做。

```bash
python lab/run.py trial

python lab/run.py full_trial --cpp --inductor
```

**第一组，验证声明。** 先只读[列表参照](lab/oracle.py)和[五份输入](../../part04-cann-and-kernels/ch26/lab/fixtures10.json)。在纸上给空输入的两种形状写出预期值。再看 [bounds.py](lab/bounds.py) 中的快捷返回，找出哪一份数据能单独暴露别名错误。若愿意加一个新的检查，可以改变输入的列步幅，要求保留原值并返回独立的默认连续输出。

**第二组，交换答案的来源。** 保持真实前向，换成两倍和截断两份反向。先核对[注册与数值结果](lab/README.md#data-tests-json)，再单独用三次前向计算方向二阶差分。若一份程序的 `gradgradcheck` 通过，一阶差分却不一致，指给同伴看这两份测试在哪一行开始比较不同的函数。

**第三组，追查何时消费。** 把[两个分区](lab/README.md#data-graphs-json)中的 `fw.code`、`bw.code` 并排，只在纸上描出边界向量和接收行号。再查[实际生成的调度片段](lab/README.md#data-compiled-json)。区分静态形状约束、自然报错和故意的提前中断。各写下一条只由源码得出的候选、一条从图上看到的依赖和一条经过真实运行的次序，避免把三种证据相互代替。

**第四组，决定由谁继续投入。** 对一份只要求一次梯度的动态拓扑和一份同时要求力训练的固定拓扑，分别从[现场调用](lab/README.md#data-events-json)、[两进程之一的计时](lab/README.md#data-timing-json)与[力反例](lab/README.md#data-force-json)中取数。向同伴说明哪条路径得先被排除，哪一项性能判断还需要上机。把条件写进推荐意见，不能只留一个操作名。

<a id="s10-10-2"></a>

### 10.10.2　练习

**1　一个空位能去掉吗。** 取三条标量消息 2、3、−1，边界 $[0,1,1,3,3]$。按原定义返回的四项是什么？若将五个边界改成 $[0,0,1,3,3]$，返回值发生怎样的变化？只比较总和是否足够？

**2　验证器的次序。** 上游交来 $[0,2^{32}+1,3]$。下游希望每个行号只占四个字节。除了原值的范围，还要验证哪些条件？为什么直接把原始边界换成长度，也可能放过另一类错误？

**3　取错了上游。** 把 10.5 节上游中的空行 1 改成 $(100,200)$、空行 3 改成 $(-50,80)$。对消息梯度有何影响？若将中间边界从 1 改成 2，使接收编号变成 $[0,1,2]$，哪一项会变化？

**4　猜一份假的返回布局。** $X$ 形状为 $[140,37]$、步幅 $(75,2)$、偏移为 1，边界有九项。写出正确输出的五项元数据。若假实现按转置方式构造，给出一种形状正确、步幅错误的答案。为什么不应只跑默认的注册测试？

**5　找到反向规则第一次出错的位置。** 一项程序通过了四项注册检查和第一次数值梯度，双重反向测试却失败。至少提出两种不同的原因，再提出一组能区分它们的实验。若数值结果仍然正确，能否先用于只交付推理值的场景？

**6　改一个乘数。** 将错误的两倍反向改成三倍。对 10.6 节的平方损失，参数 $a=1$ 时它会报告多大的参数梯度？沿给定 $V$，只用真实前向差分、对已报一阶梯度差分、连续按图求两次导，分别得到什么数？

**7　发生一次隐形提前。** 代码审查只看到 `repeat_interleave` 写在反向函数里。你还需要检查哪些位置，才能判断前向时它是不是已经读过边界？哪一项证据能证明末尾的 `ValueError` 不能替代入口验证？

**8　结构没有变化吗。** 连续两个网格的行边界完全相同，第二批在主机端交换了第 0 和第 2 条消息的外部身份，特征跟着身份走，行号表没有改。沿用了第一份计划。给出一个错误样例，并说明修订标识至少应该覆盖什么。

**9　到底省下哪一次复制。** 对 140×37 的间隔输入，原生路径和 Python 注册前向都需要准备紧排消息。为什么两条路径在反向时还会相差一次复制？如果目标变成每段最大值，还可以直接沿用求和的反向吗？

**10　换成另一份能量。** 假设 $q$ 仍为 $(2,3,-1)$，但将参数取为 $a=1$。重新求能量、力、力损失和正确的参数梯度。若在返回消息梯度时截断后续求导，力损失的梯度应该是多少？为什么只检查有没有非零梯度不够？

**11　给设备实现交一份试验。** 上游承诺行长模式为 $[0,1,2,5,32,97,1,2]$，输入行宽为 37。某候选内核内部希望按 40 列操作。写出紧排表每行的合法字节数。若工作数据已经填充到 40 列，如何检验它没有把本地行距当成外部行距？先前正确的 CPU 参照能回答哪些问题，还缺哪些证据？

<a id="s10-10-3"></a>

### 10.10.3　解答与复查

**1**　原来是 $[2,0,2,0]$，后来是 $[0,2,2,0]$。总和都是 4。若这两行还对应固定节点，改动已经将第一条消息送给另一位接收者。可以再给第 0 行与第 1 行不同的上游系数，核对第一条消息的梯度是否随之变化。

**2**　先核对整张表的秩、类型、设备、首尾、单调性以及与输入总数的关系。这个例子的中间项已经超出三条消息的范围。转 int32 后再检查，原值会丢失。合法局部编号即使可表示，也需核对目标实现的偏移运算与输入跨度。若改用相邻差，只给 $[1,2,2,4,4]$ 与 $[0,1,1,3,3]$ 即可证明两者都生成 $[1,0,2,0]$。长度协议本身不再表达起点，不能代替边界验证。

**3**　原结构下，空接收行的两项上游再大也没有消息读取，三行梯度仍为 $(5,-2),(-3,4),(-3,4)$。改为第二份结构后，第 1 条读取新上游 $(100,200)$。若只改变空行的上游，原结构的结果也发生了改变，应当先查段的归属与查找左右端点。

**4**　设类型为 FP32、设备 CPU。正确大小 $[8,37]$，默认连续步幅 $(37,1)$，偏移为 0，FP32，CPU。可以把 $[37,8]$ 的连续表转置成形状正确但步幅为 $(1,8)$ 的结果。当前观察过的 CPU 交叉检查对这种步幅差可能放行。还需单独断言布局，并给输入和结果安排独立的写后读取，验证不会意外共享。

**5**　第一种可能是在自定义反向显式 `detach`。第二种是反向中调用了一个有数值实现但没有进一步导数的操作。前者在本例的平方损失上返回不带求导关系的梯度，后者可能直到对反向节点继续求导时才报未实现。用可求导的上游、检查第一次梯度的依赖，再实际执行一次二阶方向与独立差分。若确实只交付推理值，前向、布局、设备和生命周期检查都通过后，可以只在明确限定的推理入口评估。不能由此给训练入口放行。

**6**　同一条错误规则给参数 $3\times45=135$。真实前向没有改变，中心二阶差分仍是 14。对报告出来的梯度差分，得到 $3\times14=42$。连续按图计算又用到一次三倍规则，得到 $3^2\times14=126$。最后两项之间的区别，来自第二次是否又经过了同一个自定义操作的反向。

**7**　先查联合图，确认编号只依赖边界和尺寸。再读分成的前向、反向两张图和前向返回列表，看谁实际交过界。最后查执行后端的分解、生成包装与真实到达顺序。本次编译记录在进入 `rowbook.reduce` 前已有累计和与右侧插入点查询。即使两条路线最后都报端点错误，这两个前置消费者已经读取过输入。

**8**　拿 $[2,3,-1]$ 作样本。第一条归属行 0，最后一条归属行 2。若两条消息及其应有的去向一起调换，新的消息顺序为 $[-1,3,2]$，相应的接收编号应为 $[2,2,0]$。沿用 $[0,2,2]$ 得到 $[-1,0,5,0]$，正确按身份回送时应为 $[2,0,2,0]$。要么按新的关系重新排序，要么显式传入逐条编号。修订应识别图与批次关系、源与目标的有序编号、边枚举顺序及其属性排列。只比较边界字节无法证明这些事情。

**9**　此次原生反向入口还要准备连续的数据表。登记的求和反向利用行号从上游直接取数，无需原始消息值，少了这份连续化。若改成最大值，梯度应根据最大值的来源分配，还要约定并列最大值与空行。只按行长重复上游，会把本不该收到梯度的普通消息也包括进来。

**10**　代入 $a=1$，能量为 4，力为 $(-2,-2,-2)$，损失为 6，正确梯度 $24a^3=24$。切断其中一条依赖后只剩 12。两份程序都能交出非零梯度，只有检查具体数值与独立参照才能辨别。

**11**　每行外部数据只有 148 B，内部 40 项 FP32 占 160 B。检查第 0 行与下一行的起点、最后一个合法元素、97 项长行两边的短段以及整个输出两侧的保护区。用随列号和行号同时变化的数值，避免整表相同掩盖行距错误。输出保护区能发现一部分越界写，不能证明从未多读输入。还需检查候选实际使用的地址范围、尾部读取和写回策略，并在相应的调试与硬件环境分别验证。CPU 列表给出了应交付的值、行号和梯度，不能代替设备合法访问与真实完成时间的证据。

<a id="s10-11"></a>

## 10.11　本章总括　给每个答案标出来源

回到评审会上那份全绿的报告。我会在 90 旁边写下 45，再给这两个答案各画一条来路。

90 来自登记的反向。立即执行用它，编译后又用它。C++ 前向和 Python 前向纵然各自独立，只要它们共用同一份梯度规则，还是可以一起给出 90。就连那项通过的局部二阶测试，也是在认真核对这份错误规则怎样随上游变化。

45 则来自三条消息本身。第一条消息到第 0 行，另两条都到第 2 行。把它们加好，四行平方和就是 45。一个参数同时缩放三条消息，损失随它按平方变化。我们不必先相信任何一份反向代码，就能算出参数为 1 时的斜率。只需要这条路，前面那一排互相支持的结果就必须接受重新审查。

![图 10-35　遮住程序名字，先找证据是否共用一份规则。再画一条绕开被测实现、能够推翻结论的路线。](figures/closing.svg)

把这次经历带到下一份自定义操作前，可以在白板上留下三句话。

**在第一位消费者以前，谁确认输入可以交付？** 边界的类型、范围、顺序、版本与数据的所有权，不能依赖某一个可能更晚才执行的内部检查。如果搬动了编译边界，就重新查一次谁先读。

**在最后一位读者离开以前，谁还需要这份数据？** 带梯度的程序里，一张整数表也可能活过前向。交付一次力的值与用力训练模型，最后一位读者并不相同。问清最后要返回的导数，再决定哪些东西能够提前释放或重建。

**在批准改动以前，哪一个答案不依赖这份改动？** 对值有手算与逐项参照，对反向有真实前向的扰动，对二阶有可以独立算出的方向问题。对性能也要做同一件事，找一条仍能完成相同请求、计时范围可比的现有实现。

到这里，给第 26 章的交付物已经可以被另一位工程师独立接走。九个边界、140 个接收编号、真实布局、预期结果、两条错误反向和一份独立二阶参照。至于是否应该写新的设备实现，留给它在实际平台和完整工作单中回答。

再想一步。如果换到另一个框架，执行单位从一个操作变成一段由多步组成的模拟，图里的循环可能完全变了样。用户期待的终点、允许的误差和应该传回的梯度，还能不能沿刚才那条独立路线验证？下一章会把同一段模拟交给 PyTorch 与 JAX，继续这个问题。

**测试的力量取决于哪里可能出现不同的答案。给最重要的结论，留一条不经过被测实现的路。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [PyTorch 与计算框架](../README.md) · [上一章](../ch09/README.md) · [下一章](../ch11/README.md)
