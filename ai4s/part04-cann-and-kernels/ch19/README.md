# 第 19 章　不规则访存与 Gather、Scatter 算子

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [CANN、硬件架构与领域算子库](../README.md) · [上一章](../ch18/README.md) · [下一章](../ch20/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [19.1 同一行 37 个数，究竟散在哪里](#s19-1)
- [19.2 能否用一列内存表示 37 列编号](#s19-2)
- [19.3 前向读了三次，反向该写几次](#s19-3)
- [19.4 在 ATen 中找出谁决定分工](#s19-4)
- [19.5 输出还在昇腾上，计算却去了哪里](#s19-5)
- [19.6 让读和写各换一次接口](#s19-6)
- [19.7 重排六条边，怎样把梯度还给原来的参数](#s19-7)
- [19.8 读得近了，为什么交付更晚](#s19-8)
- [19.9 在 UB 里按原顺序取数](#s19-9)
- [19.10 让计划在过期以前收回成本](#s19-10)
- [19.11 实验课　验收一份改动边表的申请](#s19-11)
- [19.12 本章总括　把一条边走两个来回](#s19-12)

</details>

你正在给一层网格模拟程序减小分配开销。输入是一张节点表，输出也是节点表。一位同事预先申请好输出缓冲，把每次新建结果的调用换成带 `out=` 的调用。所有数值都对，结果也确实落到了预留的地址。再看性能报告，原先负责写入的设备计算任务消失了。

这算优化成功吗？

在本章的昇腾实机上，原来花约 90 微秒的工作变成了 863 微秒。与此同时，另一个看似更浪费的实现把一列编号扩成了 37 列，却让完整训练步更快了。

**本章要解决的是，拿到一张已有的边表，应该先改调用接口，调整编号次序，还是为取数写一个专用内核。** 我们会沿一次读和两次写找到上述两个现象的原因，做一份能把状态和梯度送回原位的排序程序，再让一段真正在片上取数的 Ascend C 程序参加比较。最后假定网格每隔几步就要更新，看哪项投入来得及收回。

<a id="s19-1"></a>

## 19.1　同一行 37 个数，究竟散在哪里

<a id="s19-1-1"></a>

### 19.1.1　先把三种顺序分开

第 18 章结束时，网格上的点在移动，点之间的连接偶尔改变。现在把时钟停在其中一步。给每个点一行特征 X。表中第 e 条边有两个编号，s[e] 指向源点，d[e] 指向接收点。沿边取出源行，乘本步的边权 w[e]，得到消息 M[e]。把消息按 d 相加，得到接收点的新值 Y。这里先让 Y 的初值为零。

![图 19-1　沿一条边同时读三种顺序。若交换两条边的执行次序，哪张表的行号可以不变](figures/orders.svg)

<details>
<summary>对照例题 · 沿原边号找两种位置</summary>

| 条件 | 结果与判断 |
|---|---|
| 原边号 3 | 原边 3 取源点 0，乘 3，投给 1。按源排序后的处理位置为 0。 |
| 原边号 5 | 原边 5 取源点 2，乘 4，投给 2。按源排序后的处理位置为 4。 |

</details>

在 [MeshGraphNets](https://arxiv.org/abs/2010.03409) 一类工作负载中，更新边状态以后还可能继续用它。只返回 Y 足够应付某些推理片段。在另一些片段，下一层还要按原边号取 M。本章不实现整张模拟网络，只把这两种交付分别保留下来。为了能独立验证，逐边计算仍取上章的标量乘法。

想象一份只有六条边的表。把第 3 条边挪到最前，源点 0 的那一行没有在节点表中移动。原来的边权 3 却必须跟过去。若输出要交还逐边的消息，算好的第一份消息最后还得回到原来的第 3 行。**物理存放点的次序、处理边的次序、应用认领结果的次序**可以彼此不同。下一次有人建议“把图排一下”，先让他指明改动其中哪一种。

|原边号 e|源点 s[e]|接收点 d[e]|权重 w[e]|
|---:|---:|---:|---:|
|0|2|0|1|
|1|1|0|2|
|2|2|1|−1|
|3|0|1|3|
|4|3|3|−2|
|5|2|2|4|

这张表已经给出了两种重复。边 0、2、5 都要读源点 2。边 0、1 都要给接收点 0 送数。前一种重复可能省读取，后一种要求把贡献都留下来。请在这张表旁边给两种重复各画一种圈。到反向传播时，两个圈的职责会掉转。

<a id="s19-1-2"></a>

### 19.1.2　用一行程序还原每个字节地址

把源表暂时换成 8 行 37 列。每个位置存 FP32，占 4 B。我们特意让三张表从 Python 看形状相同、内容也逐项相同。第 2 行第 3 列都是 77。三份程序会去同一个偏移取它吗？

```python
from lesson import layouts
for name,x in layouts().items():
    a,b = x.stride()
    start = x.storage_offset()
    pos = start + a*2 + b*3
    print(name, (a,b), start, x[2,3].item(), 4*pos)
    assert x[2,3] == 77
    assert x[2,3].data_ptr() - x.untyped_storage().data_ptr() == 4*pos
```

步幅是某个下标加一时，在存储中向前走几个元素。用 a、b 表示行和列的步幅，h 表示第一个逻辑元素距底层存储开头的元素数。若底层存储的起点为 A，行 r 列 c 的第一个字节地址是

$$
A + 4(h+ra+cb).
$$

如果拿到的是张量 `x.data_ptr()`，它已经指向该视图的第一个元素，不能再加一次 h。若某个内核把 PyTorch 的步幅直接当字节数，也会走错。先用一张 h 不为零的表做测试，可以同时抓住这两个问题。

![图 19-2　只取逻辑行 2 的前四列。格子中的数是相对存储起点的字节偏移，比较第一个位置和每次前进的距离](figures/steps.svg)

<details>
<summary>对照例题 · 从步幅复查每一列</summary>

| 条件 | 结果与判断 |
|---|---|
| 布局 连续，行 2，列 3 | 步幅 \[37, 1\]，从存储首地址加 308 B，从视图首地址加 308 B。整行触及 5 格。 |
| 布局 转置存放，行 2，列 3 | 步幅 \[1, 8\]，从存储首地址加 104 B，从视图首地址加 104 B。整行触及 37 格。 |
| 布局 连续，行 7，列 3 | 步幅 \[37, 1\]，从存储首地址加 1048 B，从视图首地址加 1048 B。整行触及 5 格。 |
| 布局 连续，行 2，列 36 | 步幅 \[37, 1\]，从存储首地址加 440 B，从视图首地址加 440 B。整行触及 5 格。 |

</details>

[构造程序](lab/lesson.py) 先按行连续存放，得到步幅 (37,1)。再把转置结果连续化，然后转置回来，得到步幅 (1,8)。最后从一张宽 76 的底表中，从第 1 列起隔一列取一个，得到步幅 (76,2) 和起点偏移 1。把 r=2、c=3 代入，三种偏移依次为 308、104、636 B。

注意第二种做法中间的连续化。连做两次转置而不在中间改变存放方式，最后会回到原来的步幅。这样的测试根本没有覆盖你以为测过的转置布局。

<a id="s19-1-3"></a>

### 19.1.3　到底有多少块地址可以共用

先做一道与执行设备无关的地址题。假定每份底表的起点都在 32 B 边界上，把地址空间按 32 B 划格。给每个有效数的首字节偏移除以 32，向下取整。这里每个数按四字节对齐，不会跨格。我们只问这一行的所有有效数合起来触及多少个不同的格。

|布局|行 2 第一个数的偏移|最后一个数的偏移|不同的 32 B 区间数|
|---|---:|---:|---:|
|连续|296|440|5|
|转置存放|8|1160|37|
|隔列取|612|900|10|

```python
from lesson import layouts,rows_of
for tag,x in layouts().items():
    row = rows_of(x,2)
    print(tag, row["bytes"][:4], len(row["blocks"]))
assert rows_of(layouts()["plain"],2)["blocks"] == [9,10,11,12,13]
```

转置存放时，相邻两列的同一行恰好相隔 32 B，每列占一个新格。若下一次改为取相邻八行的同一列，八个数却可以落在同一格中。所以评价布局之前必须先说清同时取哪一组数。

![图 19-3　固定四条边，各做一次读和一次按行投递。左侧圈住重复的源行，右侧圈住重复的目标行](figures/motifs.svg)

<details>
<summary>对照例题 · 分开看地址覆盖和重复</summary>

| 条件 | 结果与判断 |
|---|---|
| 编号 重复源 | 源 \[2, 2, 2, 0\]，读侧 20 → 10。目标 \[0, 1, 2, 3\]，写侧 22 → 19。每侧先逐行累计，再求并集。 |
| 编号 重复目标 | 源 \[0, 1, 2, 3\]，读侧 22 → 19。目标 \[2, 2, 2, 0\]，写侧 20 → 10。每侧先逐行累计，再求并集。 |

</details>

再回到连续表。对四条边分别算每行的格数，再把四份格子编号放在一起去重。把写侧也这样画一次，只表示要去哪些位置。暂时忽略权重和底表初始化。

|源行序列|目标行序列|读侧逐行合计 → 并集|写侧逐行合计 → 并集|
|---|---|---:|---:|
|2，2，2，0|0，1，2，3|20 → 10|22 → 19|
|0，1，2，3|2，2，2，0|22 → 19|20 → 10|
|0，2，4，6|1，3，5，7|22 → 22|22 → 22|

为什么四个不同的连续行也从 22 变成了 19？前四行一共 592 B，整段只覆盖 19 格。相邻两行交界处可能共用一格，逐行计数会重复算它。读侧碰同一格和写侧更新同一元素又是两件事。两条边分别写第 0 行末尾和第 1 行开头时可以共用一格，却没有给同一个数加两次。

第 18 章按每条加载指令分别数过扇区。本节的并集把不同指令乃至不同边一起去重，给出的是指定范围内的地址覆盖。若一行被拆给两条指令，又或相同地址被反复读取，发出的请求可能多得多。不能把 19 格乘 32 就报成一次设备的实测流量。

<a id="s19-1-4"></a>

### 19.1.4　把编号也列进账单

让图恢复到 4096 个点、32768 条边、37 列。先问按边取出一张特征表的代价。每次请求一整行，源编号用 int64，索引表占 32768 × 8 = 262144 B。按使用次数计，要取 1212416 个 FP32，共 4849664 B，还要产生一张同样大的结果表。若每个源点被读八次，原节点表本身只有 606208 B。

![图 19-4　把取表前后的对象分开数。标着八次使用的源表，和真实展开后的边表，分别应该向谁申请空间](figures/bill.svg)

<details>
<summary>对照例题 · 两张编号表要存几份数</summary>

| 条件 | 结果与判断 |
|---|---|
| 列数 37，用 32 位编号 关 | 两端向量 524,288 B，连续展开需要 19,398,656 B。一份浮点消息 4,849,664 B。 |
| 列数 128，用 32 位编号 关 | 两端向量 524,288 B，连续展开需要 67,108,864 B。一份浮点消息 16,777,216 B。 |
| 列数 37，用 32 位编号 开 | 两端向量 262,144 B，连续展开需要 9,699,328 B。一份浮点消息 4,849,664 B。 |

</details>

把聚合也算进来，还要一份目的编号、每边一个权重、接收结果 Y。若单独保存加权消息，M 又是 4849664 B。每份表都各有用途，不能把这些数字相加就称作峰值。决定峰值还要看哪几份同时存在。

此处最值得继续追问的是那张只有 262144 B 的编号表。若某个接口要求为每个标量提供一个编号，按 37 列展开后，编号反而会是浮点结果的两倍大。它真的需要一块那么大的内存吗？

<a id="s19-2"></a>

## 19.2　能否用一列内存表示 37 列编号

<a id="s19-2-1"></a>

### 19.2.1　先分清“一起换行”和“各自换行”

假设气象程序里有三座观测站。列 0 是温度，列 1 是风速。这里只关心两列从哪一行取，不讨论量纲和插值。若两个变量都从第 2 站取，接着都从第 0 站取，一列站号就够。若第一个位置的风速来自第 1 站，温度仍取第 2 站，两列就得分别指路。

![图 19-5　先把两列绑在一起选站，再只换一个风速站号。第二种请求还能用一个行号表示吗](figures/station.svg)

<details>
<summary>对照例题 · 只换第一个位置的风速站</summary>

| 条件 | 结果与判断 |
|---|---|
| 风速站号 2 | 温度取站 2，风速取站 2。结果 \[21, 8\]。可用统一行号 2。 |
| 风速站号 0 | 温度取站 2，风速取站 0。结果 \[21, 4\]。需要分列取数。 |

</details>

```python
import torch
x = torch.tensor([[12.,4.], [18.,5.], [21.,8.]])
i = torch.tensor([2,0])
by_row = x.index_select(0,i)
same = x.gather(0,torch.tensor([[2,2],[0,0]]))
mixed = x.gather(0,torch.tensor([[2,1],[0,0]]))
assert torch.equal(by_row,same)
assert mixed.tolist() == [[21.,5.],[12.,4.]]
```

[`index_select`](https://docs.pytorch.org/docs/2.10/generated/torch.index_select.html) 用一维向量选择某一轴的切片。轴为零时，选中的行连同它的全部列一起过来。重复给一个编号，就有两份对应的输出。返回的结果有自己的存储，改它不会顺手改掉源点的特征。

[`gather`](https://docs.pytorch.org/docs/2.10/generated/torch.gather.html) 允许每个结果位置有自己的编号。还是沿轴 0 取数，结果第 e 行第 c 列从 `X[I[e,c],c]` 读。编号只替换被选中的那一轴，另一轴继续使用结果坐标 c。最终形状跟着 I 走。给它 [E,1]，就只会得到一列，哪怕 X 有 37 列。

两者相等有一个用代码就能审查的充分条件。I 的列数和 X 相等，同一行的所有 I[e,c] 都等于行编号 i[e]。只有列数和形状相等还远远不够。若特征碰巧全为一，连错站都可能被单次输出比较掩盖，所以测试输入要让不同位置可以辨认。

<a id="s19-2-2"></a>

### 19.2.2　让列步幅等于零

从一维 i 出发，`i[:,None]` 新增一个长度为一的轴，`expand(-1,F)` 再把这一轴展示为 F 列。[expand 的约定](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html) 允许这些列指向同一处存储。回到上节的地址式，令列步幅 b 等于零，不论列坐标怎么变，地址都是同一个。

```python
import torch
i = torch.tensor([2,0,2],dtype=torch.long)
v = i[:,None].expand(-1,37)
p = v.contiguous()
for q in (i,v,p):
    print(q.shape, q.stride(), q.numel()*q.element_size(),
          q.untyped_storage().nbytes())
assert v.stride()==(1,0) and p.stride()==(37,1)
assert v[0,0].data_ptr()==v[0,36].data_ptr()
assert p[0,0].data_ptr()!=p[0,36].data_ptr()
assert torch.equal(p,v)
```

![图 19-6　把二维下标写在纸上，顺箭头找到实际存放编号的位置。哪两格一改就会同时改变](figures/zero.svg)

<details>
<summary>对照例题 · 让同一列沿两个视图走</summary>

| 条件 | 结果与判断 |
|---|---|
| 列 36，连续化 关 | 第 1 行第 36 列编号为 0，偏移 8 B。存储共 24 B。 |
| 列 0，连续化 关 | 第 1 行第 0 列编号为 0，偏移 8 B。存储共 24 B。 |
| 列 36，连续化 开 | 第 1 行第 36 列编号为 0，偏移 584 B。存储共 888 B。 |

</details>

这里 v 逻辑上有 111 个 int64，却只用了原向量的 24 B。p 用了 888 B。两个形状都可以交给 `gather`。要是后面还有人想给每一列更新不同的编号，就不能继续让这些位置共用存储。先确定谁要写，再决定是否创建独立副本。

把这个例子放大到 32768 条边。每一端都有自己的编号向量。两端一共占 524288 B。若两端各自展开并连续化，连续的两张表另需 19398656 B。假设原向量仍然保留，新增的就是这整笔空间。若只用视图，底层仍可共用原来的两份编号。这个计算限于用户可见的张量。后端若再为某个接口准备临时表，还得去执行记录里找。

<a id="s19-2-3"></a>

### 19.2.3　四份程序怎样才算公平

回到逐边加权的模型。我们准备四种实现。第一种使用行号读取、行号加回。第二种用扩展视图做逐元素读取和加回。第三种把两张连续编号表预备好，调用时只用它们。第四种把连续化也放进本次调用。

|随书名称|送入取数操作的编号|本次还要为编号做什么|
|---|---|---|
|row|[E]，步幅 1|直接传已有向量|
|view|[E,37]，步幅 (1,0)|传已有扩展视图|
|ready|[E,37]，步幅 (37,1)|读预制的两张表|
|convert|[E,37]，步幅 (37,1)|先把两份视图各连续化一次|

![图 19-7　把编号准备放到计时线的两侧。哪一对回答连续化的费用，哪一对回答执行入口的变化](figures/four.svg)

看 [route.py](lab/route.py) 的 `route` 函数。它先把几种写法共用的输入备好。row 的计时调用没有用到扩展视图。view 和 ready 的差别是提交的张量本身，ready 和 convert 才是同一种接口下准备时机的对照。这里把模型的一步规定为交出接收结果和两份梯度。我们还没有要求把 M 当作单独输出。这项要求会在后面加回来。

用 [首轮真机记录](lab/README.md#data-device-json) 和 [第二份记录](lab/README.md#data-device-json) 先看一个现象。输入驻留在 950DT 上，每项独立提交，末尾同步。先单独记测量环节的首次调用，再热身四轮。31 轮中每轮打乱四条路径的先后。下表列出到完成的中位数，单位微秒。

|测量|row|view|ready|convert|
|---|---:|---:|---:|---:|
|第一份|451.93|306.71|309.25|329.71|
|第二份|457.67|316.96|316.99|343.93|

若先问“准备好连续表能否省去临时转换”，答案从最后两列看得见。若再问“既然如此，要不要常驻近二十兆字节的编号”，还得让第三列和第二列比。保留大表的好处在这两次试验中都很难看出来。

最左边却留下了更大的疑问。用的编号最少，为什么从它切换到 view 能省下这么多时间？不要先去查读带宽。两种程序除了读法不同，加回的写法也换了。训练还会再做一次方向相反的传递。

<a id="s19-2-4"></a>

### 19.2.4　先做一份值得信任的答案

后面会同时改动编号、顺序和底表。如果唯一的参考实现和候选共用同一种索引算子，一个共同的失误就会让两边一起通过。本章用 [独立参考](lab/shared.py) 在 CPU 的双精度数组中逐项累加，`numpy.add.at` 对重复下标保留每份贡献。最后转成 FP32，与候选的输出和梯度分别逐项比较。

模拟大表中的特征、边权、上游梯度都取小整数除以 8。两个这样的数相乘可用 1/64 为单位表示。对本章每点八条边的例子，数值远小于 FP32 丢掉这些单位的位置。这样做让我们先有机会严格追问“究竟漏掉哪一条边”。它也特意排除了普通浮点相加换序带来的舍入差。第 19.7 节会把这个条件撤掉。

现在把 37 列缩到 2 列，开始检查最容易写错的那次传递。

<a id="s19-3"></a>

## 19.3　前向读了三次，反向该写几次

<a id="s19-3-1"></a>

### 19.3.1　先在纸上完成一次网格更新

取 19.1 的六条边。源表四行依次是 (2,1)、(5,3)、(4,−2)、(1,9)。消息第 e 行等于选出的源特征乘该边权重。前向的两张输出都得交出去。

```python
from shared import toy
import torch
s,d,x,w,dy,dm = toy()
m = x.index_select(0,s)*w
y = torch.zeros_like(x).index_add_(0,d,m)
print(m.tolist(), y.tolist())
assert y[0].tolist() == [14.,4.]
```

第 0 条边用权重 1 取源点 2，贡献 (4,−2)。第 1 条边用权重 2 取源点 1，贡献 (10,6)。同到接收点 0，合起来是 (14,4)。若接收点原来有一份要保留的状态 B，正确输出应是 `B[0]+(14,4)`。初始化时用了哪张底表，决定着每次求和的起点。

![图 19-8　先算前两条边，再沿原边号填余下四行。Y 中看不到两条消息的分界，M 中仍看得见](figures/six.svg)

这里的 `index_add_` 修改的是一张刚申请的零表。改为在 x 本身上加会改变模型含义，也可能破坏反向需要的输入。即使要复用输出缓冲，每次使用前也得恢复本步的起点。反复执行一条没有清零的命令，算出的将是跨步累计。

<a id="s19-3-2"></a>

### 19.3.2　一条边为什么会收到两份梯度

本步的 Y 会送到后续节点计算，M 也会送到下一次边更新。设后续程序已经给了我们两张表。D 是对 Y 的梯度，四行依次为 (1,3)、(2,4)、(1,0)、(1,1)。H 是 M 直接交给后续使用而收到的梯度，六行从 (0,1) 到 (10,11)，按整数递增。

先捏住第 0 条消息的第 0 列，让它增加一点点。它会使 Y 的第 0 行第 0 列等量增加，另外还会使直接交付的 M 在这个位置等量增加。两条路径的作用要相加。这就是这条边实际应收到的反馈 A。对于所有边，

$$
A[e,c]=D[d[e],c]+H[e,c].
$$

请注意下标。前向沿 d 把多条消息加给一行，反向只要沿同一个 d 取回那一行的反馈。每条贡献都以系数一进入和，所以不用再按这一行的边数分摊。没有单独交出 M 时去掉 H 即可。

![图 19-9　从第 2 条边出发，沿两条反馈路径找回 (6,9)。应该在合并之前还是之后乘边权](figures/two.svg)

<details>
<summary>对照例题 · 把消息的第二个使用者拿走</summary>

| 条件 | 结果与判断 |
|---|---|
| 边号 2，不单独交 M 关 | 反馈 \[6, 9\]。送给源点 2 的贡献 \[-6, -9\]。这条边的权重梯度 6。 |
| 边号 5，不单独交 M 关 | 反馈 \[11, 11\]。送给源点 2 的贡献 \[44, 44\]。这条边的权重梯度 22。 |
| 边号 2，不单独交 M 开 | 反馈 \[2, 4\]。送给源点 2 的贡献 \[-2, -4\]。这条边的权重梯度 0。 |

</details>

现在单看源点 2。它被三条边读过。第 2 条边的权重是 −1。源行每增加一单位，这条消息反而减少一单位。于是每条边送回源点的反馈要乘它自己的权重。

|边 e|取回 D 的哪一行|H[e]|相加得到 A[e]|乘 w[e] 后送回源点 2|
|---:|---|---|---|---|
|0|0，(1,3)|(0,1)|(1,4)|(1,4)|
|2|1，(2,4)|(4,5)|(6,9)|(−6,−9)|
|5|2，(1,0)|(10,11)|(11,11)|(44,44)|

表里的三次标量乘法已经做完，接下来是沿表格纵向相加。第一个特征收到 1−6+44，第二个收到 4−9+44，都等于 39。

权重本身也可能需要更新。一条边只有一个标量 w，它同时改变两列消息。第 2 条边用的源特征是 (4,−2)，对应权重梯度为 6×4+9×(−2)=6。六条边即使共享源点，也各有自己的权重梯度。把它们都塞进源点 2 的一个位置会丢掉参数身份。

```python
from shared import toy, gold, check
import torch
q = toy()
a = q.dy[q.d] + q.dm
dx = torch.zeros_like(q.x).index_add_(0,q.s,a*q.w)
dw = (a*q.x[q.s]).sum(1,keepdim=True)
check((dx,dw), gold(q)[-2:])
assert dx[2].tolist()==[39,39]
assert dw.flatten().tolist()==[-4,33,6,27,99,22]
```

<a id="s19-3-3"></a>

### 19.3.3　一份能骗过测试的错误实现

假如只看前向，拿到源行后读了几次就产生几份输出。有人直觉上把它倒过来，想把每份梯度按源编号写回原位。先故意用一个次序完全确定的循环模拟覆盖写。

```python
from shared import toy
import torch
q = toy()
pieces = (q.dy[q.d]+q.dm)*q.w
def overwrite(ids):
    z = torch.zeros_like(q.x)
    for e in ids:
        z[q.s[e]] = pieces[e]
    return z[2].tolist()
assert overwrite(range(6)) == [44,44]
assert overwrite(reversed(range(6))) == [1,4]
```

![图 19-10　同样三份贡献，顺序覆盖、逆序覆盖和真正相加。遮住结果，先预言哪种写法能承受重排](figures/overwrite.svg)

<details>
<summary>对照例题 · 换最后一个写者</summary>

| 条件 | 结果与判断 |
|---|---|
| 操作 累加 | 源点 2 的反馈 \[39, 39\]。三份贡献都留下了。 |
| 操作 顺序覆盖 | 源点 2 的反馈 \[44, 44\]。丢了另外两份贡献。 |

</details>

如果测试集里每个源编号只出现一次，从零开始的覆盖与累加恰好相等。用重复编号，两个串行次序已经得出不同答案。并行实现还不能假定是哪条边最后写。请对照 [scatter_ 的重复索引警告](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_.html)。在输入梯度的问题中，我们需要的是三项之和。仅仅把写入顺序固定下来救不了错误的操作。

<a id="s19-3-4"></a>

### 19.3.4　只给一个目的列会发生什么

现在把两个接口放在一起。`index_add_(0,d,M)` 需要每条边一个接收编号。`scatter_add_(0,J,M)` 则让每个参与更新的位置去查 J，结果是往 `B[J[e,c],c]` 加上 `M[e,c]`。后者可以让同一条边的不同列落入不同的行。若请求确实逐行一致，才可以用前者代替。

```python
import torch
d = torch.tensor([2,2,0])
m = torch.tensor([[1.,3.,5.],[2.,4.,6.],[3.,7.,9.]])
b = torch.zeros(4,3)
one = b.scatter_add(0,d[:,None],m)
allcols = b.scatter_add(0,d[:,None].expand_as(m),m)
assert one[2].tolist()==[3,0,0]
assert allcols[2].tolist()==[3,7,11]
assert torch.equal(allcols,b.index_add(0,d,m))
```

上面两次调用都能成功。第一次 J 只有一列，循环遍历的也只有这一列。第二次显式扩展才让三列都参与。与普通的逐元素乘法不同，[`scatter_add_` 的规则](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_add_.html) 不在 index 和 src 之间做这种自动广播。文档还把对源张量的反向实现限定在两者形状一致的情形。对第一种写法要求 m 的梯度，本次 CPU 实验得到了 [3,1] 与 [3,3] 不匹配的错误。

![图 19-11　两份编号表共享完全相同的三个整数。左边只投递第一列，右边才把另两列送到同一行](figures/columns.svg)

<details>
<summary>对照例题 · 底表和编号形状一起检查</summary>

| 条件 | 结果与判断 |
|---|---|
| 编号 只一列，底表初值 3 | 第 1 行 \[3, 3, 3\]，第 2 行 \[6, 3, 3\]。 |
| 编号 显式展开，底表初值 3 | 第 1 行 \[3, 3, 3\]，第 2 行 \[6, 10, 14\]。 |
| 编号 只一列，底表初值 8 | 第 1 行 \[8, 8, 8\]，第 2 行 \[11, 8, 8\]。 |

</details>

若真正要使用非零底表，试着把 b 的每个位置改成 3，这时接收点 2 应该交出 (6,10,14)。后文比较六种写法会使用非零底表。这样，悄悄省略一次复制或用清零替代复制的候选都会失败。

<a id="s19-3-5"></a>

### 19.3.5　从梯度登记追到下一次调用

现在把纸上推导交给框架。PyTorch 2.10 的 [index_select 求导登记](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L901-L904) 指向 [index_select_backward_symint](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1876-L1889)。对于这里的普通张量，先建立与源表一样大的零表，再按原编号做 `index_add_`。[gather 的登记](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L730-L733) 则交给 [gather_backward](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2085-L2102)。默认稠密梯度下，普通张量走 `scatter_add_`。稀疏梯度和张量子类另有分支。

沿另一端回查，[index_add 的 source 梯度](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L853-L860) 要根据目标编号取数，本例缩放系数 alpha 为一。[scatter_add 的 src 梯度](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L1499-L1503) 也按相应编号做 gather。索引本身不参与求导。

![图 19-12　从一次取行和一次归并，画出反向新增的取行与归并。把读取接口改掉，哪一侧的写入也随之改变](figures/adjoints.svg)

这给了我们一个可以在设备记录上检验的预测。前向只换取数接口，前向加回不动，训练里仍可能换掉一次写操作。若性能变化最大的是反向的加回，就不能把功劳全算给前向读带宽。接下来的问题是，从 PyTorch 的登记走到实际机器，中间还有几次选择？

<a id="s19-4"></a>

## 19.4　在 ATen 中找出谁决定分工

<a id="s19-4-1"></a>

### 19.4.1　沿着两段相同的 Python 代码往下走

打开 [PyTorch 2.10 的算子目录文件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8373)。这是生成接口和分派代码的一处输入。读索引操作时先按名字找到完整签名，分清返回新张量、原地修改和传入 out 的版本。接着查实现主体。对于结构化算子，多个接口可以借用同一个 out 实现，不能要求每个 Python 名字都恰好对应一份同名的设备源码。

我们先做一个可以在纸上走完的分派实验。X 是 [4096,37]，索引是一维连续的长整型张量，编号取值合法。只沿第 0 维取数。第一张订单有 16 个编号，第二张有 17 个。它们每行都是 37 列，哪一条边界发生了改变？

![图 19-13　沿 CUDA 取行入口逐项检查。保持列宽为 37，只改变编号数。第二张订单从哪里离开第一条路径](figures/select.svg)

<details>
<summary>对照例题 · 沿 2.10 的 CUDA 非空取行分支走</summary>

| 条件 | 结果与判断 |
|---|---|
| 编号个数 16，地址计算超出窄路径 关 | 16 个编号。走小索引候选路径。这里不预测时间。 |
| 编号个数 32，地址计算超出窄路径 关 | 32 个编号。走扩展和 gather\_out 路径。这里不预测时间。 |
| 编号个数 16，地址计算超出窄路径 开 | 16 个编号。走扩展和 gather\_out 路径。这里不预测时间。 |

</details>

在 [Indexing.cu 的输出准备](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1556-L1587) 中找到 `numIndices` 与输出形状。再看 [小索引路径的条件](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1611-L1649)。在这份固定提交里，要检查输出、输入、索引三者的地址计算能否用 32 位完成，还要看编号数是否至多 16。我们的连续小表满足地址条件。

这里的 16 是要选的切片数，与特征宽度 37 分属不同轴。地址计算能否用 32 位完成也不等于索引张量是不是 int32。拿一张 int64 编号表，一样可以选中前面的分支。反过来，一个占很大跨度的视图，即使逻辑上读的数很少，也应先查能访问到的最大偏移。

[小索引内核](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1497-L1534) 外层沿选中的行循环。取出行号后，线程在行内元素上按网格跨度前进。在本例中一次只给出一行的 37 个位置。下一行沿外层循环继续。这种安排可以在同一轮行内迭代中沿用已经读到的行号。若要取的是数万行，一次只暴露一行的并行量就很不合算了。

第 17 个编号进来以后，沿这份源文件的 else 分支继续。它把索引改成其他维度为一的形状，再扩展到结果大小，交给 `at::gather_out`。19.2 节中我们手写过的那次扩展，在这一版 CUDA 的通用取行实现中也能见到。

```python
import torch
x = torch.arange(4096*37).view(4096,37)
for count in (16,17):
    i = torch.arange(count,dtype=torch.int64)
    view = i.view(-1,1).expand(count,37)
    assert view.stride()==(1,0)
    assert torch.equal(x.index_select(0,i),x.gather(0,view))
    print(count, view.untyped_storage().nbytes())
```

上面用 CPU 确认的是两种表达给出相同的数。16 与 17 分别会选择哪一段 CUDA 代码，依据是前述版本的源文件和输入前提。这里没有用 CPU 的执行时间充当 GPU 上两段分支的对照。

<a id="s19-4-2"></a>

### 19.4.2　同一个下标可以加在读地址，也可以加在写地址

跟入 [gather_out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2066-L2083)，它会询问一个针对扩展索引的特殊条件。先记住这里有设备类型判断，稍后在 CPU 一侧核对。在 CUDA 的常规入口，借 [存根注册](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L612-L616) 找到 [gather 与 scatter_add 的设备内核](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L518-L545)。两个入口把方向和操作传给一套公用实现。

![图 19-14　把同一个编号 j 放在读指针和写指针的不同一端。图中只突出被索引的那一维](figures/direction.svg)

在 [处理一个元素的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L155-L172)，先根据迭代位置找到对应的编号并检验范围。以沿行取数为例，列的位置已由当前元素决定，编号乘被索引轴的步幅给出需要附加的偏移。

- 做 gather，把它加到读取的那一侧。结果位置由当前输出坐标决定。
- 做 scatter_add，把它加到写入的那一侧。当前元素提供要加的数，许多不同的迭代位置可能得到同一写地址。

后者的 [加法实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/ScatterGatherKernel.cu#L29-L51) 使用原子加相关路径。它要保证多个并发贡献不会互相覆盖。若同一地址上先后到来的加数改变了顺序，浮点末位却仍可能改变。保护并发更新与规定浮点运算次序是两项独立要求。

这也说明移用 [NVIDIA 关于线程束内合并原子操作的例子](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/) 时要看目的地址。例子里一组工作能共享一次计数器更新。图里 32 个参与者若写同一行的 32 列，它们面对 32 个不同的标量地址。只有找到相同目标、相同列的贡献，才能讨论哪一批加法可以先在组内完成。

<a id="s19-4-3"></a>

### 19.4.3　查清哪一次复制可以消失

从 [index_add_cuda_out](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1456-L1459) 向上找 [index_add_cuda_impl 的开头](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1130-L1154)。若结果和输入底表不是同一张量，先把底表复制到结果。然后才是加法。把输出地址预先交给库，最多能先回答“到哪里写”。底表非零时还欠一次正确初始化。

再往下看 [常规分工选择](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/Indexing.cu#L1193-L1256)，这里也有小索引判断。较大情况下还会根据步幅选择沿哪个方向分配工作。另有一条更早就离开的路。开启确定性算法选项时，这份实现把问题交给累加形式的 `index_put_`。而 [scatter_add 的上层分支](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L2314-L2343) 对 CUDA、XPU 也有确定性处理。只在那个执行原子加的源文件里搜索，容易误以为所有配置都会走到那里。

![图 19-15　先问谁提供底表，再问是否要求确定性，最后才到内核分工。在哪个位置提前返回会使后面的分析失效](figures/branch.svg)

<a id="s19-4-4"></a>

### 19.4.4　把同一个猜想拿到 CPU 上试

既然 CUDA 通用分支可以用扩展的编号来表达取行，能否再从步幅推回“其实每行只需一个编号”？[CPU 的扩展索引判断](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L1994-L2064) 正在做类似的事。

首先是构建和运行条件。此处检查 FBGEMM 以及并行基数排序的可用性，再检查 CPU、浮点输入、维数、是否为空和布局。对散射路径还有一项专门的开销判断，内部通道数过小时不走这条路，这一版使用的界线是 16。它碰巧与 CUDA 小索引分支中的数字一样，量的却是完全不同的对象。这里的 37 列影响这个条件，边数从 16 到 17 并不会替它跨过通道数界线。

进入 [专门的 CPU 取数实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ScatterGatherKernel.cpp#L818-L850) 后，可以看到按行号找到整段，再沿连续维做向量化复制的组织。如果编译条件不成立，或者视图步幅不符合要求，就要看 [普通实现的注册](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ScatterGatherKernel.cpp#L963-L974)。单看 `expand` 一词，无法确定已经走了专门实现。

```python
from shared import load
for file in ("host","device"):
    z = load("work/first/"+file+".json")
    times = z["rep"]["median"]
    print(z["about"]["device"], times["row"], times["view"])
```

[本机单线程 CPU 实验](lab/README.md#data-host-json) 上，row 与 view 的完成中位数为 12202.54 与 19061.10 微秒，方向与前节的 NPU 相反。这里没有对 CPU 分支做插桩，不把具体差额归给某个源码条件。我们要带到下一节的是读源码的方法。找出哪一个属性能使同一份操作改走另一条路，再设计只改变这个属性的输入。

<a id="s19-4-5"></a>

### 19.4.5　先挡住会让比较失去意义的输入

这里还有一处版本差别值得亲自核查。PyTorch 2.10 的 [gather 文档](https://docs.pytorch.org/docs/2.10/generated/torch.gather.html) 和 [scatter_add_ 文档](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_add_.html) 在索引说明中写的是 LongTensor。固定源码中的 [gather 检查](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/TensorAdvancedIndexing.cpp#L159-L180) 与 [scatter 的共同类型检查](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/ScatterGatherChecks.h#L12-L29) 对非空索引允许 Int 和 Long。第二个文件开头还有一条只提 int64 的旧注释。到底可不可以给项目改成 int32？

[类型试验](lab/route.py) 交给四个接口的编号都是 [3,0,3]，每行三列，写操作有非零底表。当前两套环境中 int32、int64 的简单前向都通过。这个结果只覆盖给定版本、接口与形状。若要把索引存储减半，仍要核对最大编号、相应反向、导出图和目标版本。文档、这份源码、这台机器各自支持多大的结论，应分开写。

```python
from lesson import failures
r = failures()
for k,v in r["errors"].items():
    print(k, v.split(":")[0])
assert set(r["errors"]) == {"rank","high","negative","dtype","grad"}
```

还要保留空边、单边和重复边。空索引有机会在完整形状检查前返回，不能靠它证明非空时的类型和维数合法。越界和负编号的错误演示放在 CPU 上。传给异步设备的正式数据在进入计时前已经核实范围。否则错误在以后的同步位置才出现，很容易误怪下一个算子。

<a id="s19-5"></a>

## 19.5　输出还在昇腾上，计算却去了哪里

<a id="s19-5-1"></a>

### 19.5.1　把开头的现场重新搭起来

现在解开开篇的第一个问题。为了让一次复制也露出来，先不做整层。取 1024 个点、8192 条边、37 列。底表每项是 3，消息及目的编号已经在设备上。输入权重不求导。逐元素编号用预制的连续表。让每种写法都交出完全相同的结果，同时保证原来的底表不变。

原来用 `B.scatter_add(0,J,M)`。有人建议预先备好缓冲 R，调用 `torch.scatter_add(B,0,J,M,out=R)`。还可以用第三种方式，先把 B 复制到 R，再原地执行 `R.scatter_add_(0,J,M)`。最后两种方式都复用 R。把三种写法在按行接口上再做一遍，得到六条路径。

![图 19-16　六条路都从 B 出发。把底表复制画进需要它的路径，找出哪两条路都能交到 R](figures/base.svg)

```python
import torch
b = torch.full((4,3),3.)
r = torch.full_like(b,-999.)
d = torch.tensor([2,2,0])
m = torch.tensor([[1.,3.,5.],[2.,4.,6.],[3.,7.,9.]])
j = d[:,None].expand_as(m).contiguous()
expected = b.index_add(0,d,m)
z = torch.scatter_add(b,0,j,m,out=r)
assert z.data_ptr()==r.data_ptr() and torch.equal(z,expected)
r.fill_(-999)
v = r.copy_(b).scatter_add_(0,j,m)
assert v[2].tolist()==[6.,10.,14.] and (b==3).all()
```

注意保留 `expected`。若把第一次返回的 z 直接作为第二次的参照，z 和 r 指向同一处，第二次即使写错也很可能通过。正式的 [写入测试](lab/route.py) 为每个版本单独检查底表、目标指针与独立参考结果。

|从发起到完成，μs|新结果|复制后原地加|指定 out|
|---|---:|---:|---:|
|按行，第一份|175.01|153.04|141.79|
|按行，第二份|185.38|154.57|150.85|
|按元素，第一份|89.80|90.50|862.52|
|按元素，第二份|99.60|97.48|886.89|

只有表格的右下角出了大问题。若罪魁是 R 的分配，为什么分配已经移出计时区间，另一行也用了同一个 R，差距却集中在这个接口？

<a id="s19-5-2"></a>

### 19.5.2　先查完整的算子名

PyTorch 调用会根据算子名、重载名与张量携带的分派键选择实现。torch_npu 使用的一个后端键是 PrivateUse1。请把 `aten::scatter_add`、`aten::scatter_add_` 和 `aten::scatter_add.out` 分开写。第一个返回新值，第二个修改 self，第三个指定输出。名字只相差几个字符，后端的登记却可以完全不同。完整签名见 [ATen 定义](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8505-L8525)。

[查询程序](lab/route.py) 把三个问题分开。后端键有没有直接登记，分派计算后能否找到表项，以及该表项实际写了什么。前两项分别用了 `_dispatch_has_kernel_for_dispatch_key` 和 `_dispatch_has_computed_kernel_for_dispatch_key`，第三项读 `_dispatch_dump_table` 对应的一行。这些是本版调试接口，不适合直接变成服务长期依赖的公共 API。

```python
from shared import load
r = load("work/first/device.json")["registry"]
for op in ("index_add_","index_add.out","scatter_add_","scatter_add.out"):
    row = r["aten::"+op]["PrivateUse1"]
    print(op,row["direct"],row["computed"],row["rows"][0].split("/")[-1])
```

![图 19-17　前两栏一模一样的两条记录，最后却分别落到默认实现和后端回退。把最后一栏遮住会误判哪一次调用](figures/dispatch.svg)

<details>
<summary>对照例题 · 只看布尔值能分辨吗</summary>

| 条件 | 结果与判断 |
|---|---|
| 重载 index\_add\_ | 直接登记 false，计算后 true。 RegisterCompositeExplicitAutogradNonFunctional\_0.cpp:11811 \[default backend kernel\] |
| 重载 scatter\_add.out | 直接登记 false，计算后 true。 VariableFallbackKernel.cpp:266 \[backend fallback\] |

</details>

在本机 torch 2.10.0、torch_npu 2.10.0.post7 中，`index_add_` 和 `scatter_add.out` 的两个布尔值都是 False、True。把最后一列读完。前者来自默认的复合实现，后者来自 `VariableFallbackKernel.cpp` 的 backend fallback。另两个接口 `index_add.out` 与 `scatter_add_` 都有直接的 NPU 后端登记。

一个复合实现可以再去调用已有的设备操作。一个回退表项也可以让分派找到可调用的函数。仅凭第一个 False 宣布设备没有执行，或者仅凭第二个 True 宣布设备支持，都可能让人去改错地方。

<a id="s19-5-3"></a>

### 19.5.3　按源码把两条路分开

先沿按行一侧追。ATen 的 [三个签名](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/native_functions.yaml#L8354-L8373) 中，原地和函数式入口都指向结构化 out 的定义。在昇腾侧，先检查 [op-plugin 的 index_add 配置](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L2696-L2707)，再看 [IndexAddKernelNpuOpApi.cpp](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexAddKernelNpuOpApi.cpp#L22-L52)。在 OpAPI 分支上，输出与底表不是同一张量时要先复制，随后才把 result 作为累加位置交给 `aclnnIndexAdd`。文件开头的兼容性检查也要保留在调用图中。

在 [CANN 9.2.1 公开实现](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/inplace_scatter_add/op_host/op_api/aclnn_index_add.cpp#L465-L487) 中，输入、芯片、确定性等条件还会改变最终调用。我们在正式记录里找到了 `aclnnIndexAdd` 与 `InplaceIndexAdd`，包括刚才没有直接登记的原地写。公开源码提供了可解释这次观察的路径。只凭一次任务名，还不能反推出所有中间条件的取值。

再看按元素一侧。这个版本的 [插件配置](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L4520-L4531) 有返回新值和原地版本。[前者的适配](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/ScatterAddKernelNpuOpApi.cpp#L23-L35) 先复制一份连续底表，后者直接拿 self 定位，把同一地址交给 `aclnnScatterAdd`。而本机指定 out 的版本落到了另一个文件。

![图 19-18　按实际重载把路径接回去。先沿重载查交付给哪个库，最右端再用单独的设备记录作证](figures/fallback.svg)

打开 [VariableFallbackKernel.cpp](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/aten/VariableFallbackKernel.cpp#L248-L268)。`npu_cpu_fallback` 先检查是否允许回退，按操作名判断要不要提示，然后交给框架的 CPU 回退处理。这里有一个容易漏看的条件，已经警告过的操作名可能不再打印。若只在热身后的日志里找警告，很可能什么都找不到。

<a id="s19-5-4"></a>

### 19.5.4　让警告、时间线和结果彼此作证

在 [本次进程的标准错误摘录](lab/README.md#data-stderr-txt) 里能找到完整名字 `aten::scatter_add.out`，也能看到回退到 CPU 的说明。再打开设备记录。正式实验特意把索引准备放在所有采集窗口之外，每次只执行该写法并在末尾等待。`kernel_details.csv` 里没有这条路径的计算任务。时间线上却有四个 `aten::_to_copy` 事件和五个 `AscendCL@aclrtMemcpy` 调用。

```python
from shared import load
from collections import Counter
windows = load("work/first/device.json")["profile"]["windows"]
for tag in ("scatter_in","scatter_out","index_in"):
    w = next(v for v in windows if v["case"]==tag)
    c = Counter(v[0] for v in w["host"])
    print(tag,[v["Type"] for v in w["tasks"]],
          c["aten::_to_copy"],c["AscendCL@aclrtMemcpy"])
```

第一份记录中，指定 out 的一个窗口起止是相对时刻 4932.660 和 6031.230 微秒。紧随其后的原地版本中找到了任务 2193，类型为 ScatterElementsV2。两次独立进程里每种写法各采五个窗口。这套记录能把框架回退、数据移动和没有下发对应计算任务连起来。各层记录会嵌套，不能把四次和五次相加成九次独立传输，也不能单凭次数推出字节量。

![图 19-19　把计算任务和复制调用分两排画。计算行空白时沿主机事件向上查，哪条警告能直接指出责任层](figures/missing.svg)

<details>
<summary>对照例题 · 在同一采集窗口找实际动作</summary>

| 条件 | 结果与判断 |
|---|---|
| 写法 按元素 out，第几次 1 | 计算任务 0 项。框架 \_to\_copy 4 次，同步 aclrtMemcpy 5 次。 |
| 写法 按元素原地，第几次 1 | 计算任务 ScatterElementsV2。框架 \_to\_copy 0 次，同步 aclrtMemcpy 0 次。 |

</details>

若是你接到这张性能单，可以先做一项范围明确的修复。在本例无梯度、底表独立、目标缓冲可写、源与目标不重叠、布局受控时，保留 `R.copy_(B).scatter_add_(...)` 作为候选。若根本无需复用 R，新建结果的版本也值得留下。若维护框架适配，优先查这个 out 重载为何没有对应设备路径，补测别名、错误输出、形状调整和非连续结果后再考虑注册。此时就去重写 ScatterElementsV2，甚至碰不到出问题的那次计算。

还剩下开头另一半疑问。计算都留在设备上以后，为什么一种看起来更大的索引表示反而有优势？要回答它，得继续追到 CANN 如何看待那张视图。

<a id="s19-6"></a>

## 19.6　让读和写各换一次接口

<a id="s19-6-1"></a>

### 19.6.1　两个入口为什么遇到了同一个任务

把纸翻到先前四种表示的实验。先不要比快慢，只找前向取数和反向送回源点那一项各叫什么。

```python
from shared import load
items = load("work/first/device.json")["profile"]["windows"]
for key in ("row","view","ready","convert"):
    w = next(v for v in items if v["case"]==key)
    print(key, [v["Type"] for v in w["tasks"]])
```

|表示|前向读源行|前向加到接收点|反向读反馈|反向加回源点|
|---|---|---|---|---|
|row|GatherV2|InplaceIndexAdd|GatherV2|InplaceIndexAdd|
|view|GatherV2|ScatterAdd|GatherV2|ScatterAdd|
|ready|GatherElements|ScatterElementsV2|GatherElements|ScatterElementsV2|
|convert|GatherElements|ScatterElementsV2|GatherElements|ScatterElementsV2|

这里省略了乘法、初始化与求和等任务。convert 还在前面多出两次 BroadcastTo，分别对应源索引和目的索引。第一份记录中，row 第一次前向读取的任务号是 2156，view 是 2139。两边的 Python 调用不同，为什么都看到了 GatherV2？

沿 op-plugin 的 [index_select](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/IndexSelectKernelNpuOpApi.cpp#L23-L36) 和 [gather](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/GatherKernelNpuOpApi.cpp#L62-L73) 找到 `aclnnIndexSelect`、`aclnnGather`。前者在 [CANN 的按行实现](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_v2/op_api/aclnn_index_select.cpp#L200-L221) 中对适用架构选择 GatherV2。后者还有一次更有意思的选择。

![图 19-20　两个 PyTorch 入口的汇合处。沿右侧分支往回找，是哪个条件让逐元素取数恢复成了按行取数](figures/meet.svg)

打开 [aclnn_gather.cpp 的判断函数](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L361-L376)。它的名字是 `IfMoeUseV2`。熟悉大模型的读者会想到专家路由。这里没有询问模型是不是 MoE。看函数实参，它拿到的是维度、张量和维数，实际检查的是以下几件事。

1. 输入和编号是否都是二维视图，所选的轴是否为 0。
2. 编号的两项视图步幅是否为 1 和 0，底层描述中的存储形状是否只有一维。
3. 取出一行自然会产生的宽度，与请求的输出宽度是否相同。

三个条件放在一起，正好能解释为什么这里有机会恢复出一个行号。每行从头取到尾，所有列使用同一份编号，下一条请求的编号紧挨在后面。对照 [分派位置](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L461-L485) 和 [CalGatherV2](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/gather_elements_v2/op_host/op_api/aclnn_gather.cpp#L407-L437)。在相应的 Regbase 分支里，代码用已有视图偏移创建长度等于请求行数的一维视图，再交给 GatherV2。把编号连续化成每行 37 个相同的整数，恰恰抹掉了这条判断中能直接识别的步幅特征。

这是一处可以从大模型工程借用的现成实现。能否借到它，取决于调用者是否把结构保留到做决定的那一层。

<a id="s19-6-2"></a>

### 19.6.2　让一列编号隔一个位置存一次

上面的解释还欠一个反例。只比较 (1,0) 和 (37,1)，两项步幅都变了。假如真正的条件只是“最后一维步幅为零”呢？

把每个行号都写两次，取偶数位置，再扩展。两张表中的编号逐项相等，最后一项步幅也仍然是零。第一项步幅变成了 2。再做一个变式，先把一维向量写成 [E,1] 的独立张量，再扩展。

```python
from gate import shapes
import torch
tabs = shapes(torch.tensor([2,0,2]),37)
for name,u in tabs.items():
    assert torch.equal(u,tabs["one"])
    print(name,u.stride(),u.untyped_storage().nbytes())
assert tabs["skip"].stride()==(2,0)
```

![图 19-21　每行仍然只有一个不同的编号。让相邻行号之间多隔一个位置，猜哪条设备路径会改变](figures/stride.svg)

<details>
<summary>对照例题 · 保留值，只换布局</summary>

| 条件 | 结果与判断 |
|---|---|
| 索引来源 一维扩展，查看加回 关 | 步幅 \[1, 0\]，存储 262,144 B。任务 GatherV2。 |
| 索引来源 隔一个位置，查看加回 关 | 步幅 \[2, 0\]，存储 524,288 B。任务 GatherElements。 |
| 索引来源 一维扩展，查看加回 开 | 步幅 \[1, 0\]，存储 262,144 B。任务 ZerosLike → ScatterAdd。 |

</details>

[独立试验](lab/gate.py) 用 32768 行请求，先把四种索引准备好，再单独量读和写。普通模式下第一份实测如下。写入还包含建立一张零底表，表中只列零表之后的任务。

|索引的来路|视图步幅|底层字节|取数|写入|
|---|---|---:|---|---|
|一维直接扩展|(1,0)|262144|GatherV2|ScatterAdd|
|列向量复制后扩展|(1,0)|262144|GatherV2|ScatterAdd|
|隔一项再扩展|(2,0)|524288|GatherElements|Slice、BroadcastTo、ScatterElementsV2|
|整张连续表|(37,1)|9699328|GatherElements|ScatterElementsV2|

第三行把“只查最后一项”的推断推翻了。第二行也值得停一下。Python 里在扩展前看见的张量维数和底层库接收到的存储描述是不同层次的属性。这里没有直接截获 CANN 的内部描述符，不能因为上游曾经写出 [E,1] 就断言它一定会被下方的一维存储判断挡住。

一种更具体的工程建议由此出现。若模型每步都从 [E,2] 的端点表切出两列，得到的列向量常常是步幅 2。可以单独试把两份**一维**编号准备成紧排向量，然后再扩展。不要把已经展开的 [E,37] 一股脑连续化。前者复制的是行号，后者复制的是每列的行号。若拓扑变化频繁，还要把这两次一维复制算回每步。

<a id="s19-6-3"></a>

### 19.6.3　同一个动作，库可能已经替你排过序

再沿写侧去找。[aclnnScatterAddGetWorkspaceSize](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L972-L982) 把请求送往加法归约路径，并保留底表。先看 [架构与类型选择](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L602-L626)，再看 [形状条件](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L559-L576)。[展开分支](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L659-L704) 在相应架构下同样要看二维、轴、(1,0) 步幅和存储描述，再从视图恢复编号。进入这里也不只一种结局。

[决定是否使用有序加法的函数](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L86-L106) 会查规模、确定性设置与数据类型。这里 [两项小规模门槛](https://gitcode.com/cann/ops-nn/blob/28d19e078fd2d4144a681eb20ed3261047256d0c/index/scatter_elements_v2/op_api/aclnn_scatter.cpp#L50-L56) 分别是 32 个编号和 512 个更新元素。两个量都不超过各自界线时函数直接返回 false。超过其中一个也只表示还要接着检查，不能就此宣布会排序。

![图 19-22　保持同一份 (1,0) 编号。打开确定性选项后，在原来的一次写回前找新出现的任务](figures/strict.svg)

<details>
<summary>对照例题 · 换确定性策略</summary>

| 条件 | 结果与判断 |
|---|---|
| 启用确定性 关，改为连续表 关 | ZerosLike → ScatterAdd。连发折算 59.538 μs。 |
| 启用确定性 开，改为连续表 关 | ZerosLike → Sort → ScatterAddWithSorted。连发折算 139.238 μs。 |
| 启用确定性 关，改为连续表 开 | ZerosLike → ScatterElementsV2。连发折算 60.193 μs。 |
| 启用确定性 开，改为连续表 开 | ZerosLike → ScatterElementsV2。连发折算 277.33 μs。 |

</details>

```python
from shared import load
groups = load("work/first/gate.json")["groups"]
for mode,z in groups.items():
    w = next(q for q in z["profile"]["windows"] if q["case"]=="one_add")
    print(mode,[r["Type"] for r in w["tasks"]])
    print(z["clock"]["median"]["one_add"])
```

用 `torch.use_deterministic_algorithms` 切换设置，两侧都与同一份参考逐项比较。普通模式得到 ZerosLike、ScatterAdd。开启后变成 ZerosLike、Sort、ScatterAddWithSorted。每项连续做四次再同步，31 轮折算每次的中位数，第一份从 59.54 到 139.24 微秒，第二份从 62.80 到 140.40 微秒。这个数字是本例所选政策的成本。若程序要求确定性，不能为了省时把它关掉。

还要防止一个倒过来的误会。连续索引的两份任务清单都显示 ScatterElementsV2，完成时间仍然可以不同。名字不是全部配置。这里没做所有输入与所有调度下的逐位可重复性证明。读者真正需要记住的是，即便 Python 没有 `sort`，这个请求也可能在执行过程中付排序的钱。

<a id="s19-6-4"></a>

### 19.6.4　只换前向的读，能否改变反向的写

现在做最后一项归因。把读与写各设一个独立开关。r 表示按行，v 表示用 (1,0) 的展开视图。第一个字母决定取源行，第二个字母决定按接收点加回。[factor.py](lab/factor.py) 每次在调用内构造所需视图。这次用有 16384 个点的乱序网格，每点有八条入边。输入常驻设备。推理只交 Y，训练同时交 Y、M 和两份梯度。每种组合先逐项验值，再做 41 轮交错比较。

![图 19-23　把两个开关排成方格。沿横向换写接口，沿纵向换读接口，右上和左下给出了以前没有的对照](figures/switches.svg)

<details>
<summary>对照例题 · 分别换读和写的接口</summary>

| 条件 | 结果与判断 |
|---|---|
| 读用展开 关，写用展开 关，第二份 关 | rr 推理 358.2 μs，训练 655.5 μs。 前向写 InplaceIndexAdd，反向写 InplaceIndexAdd。 |
| 读用展开 开，写用展开 关，第二份 关 | vr 推理 370.32 μs，训练 524.89 μs。 前向写 InplaceIndexAdd，反向写 ScatterAdd。 |
| 读用展开 关，写用展开 开，第二份 关 | rv 推理 161.14 μs，训练 552.12 μs。 前向写 ScatterAdd，反向写 InplaceIndexAdd。 |
| 读用展开 关，写用展开 关，第二份 开 | rr 推理 349.2 μs，训练 652.92 μs。 前向写 InplaceIndexAdd，反向写 InplaceIndexAdd。 |
| 读用展开 开，写用展开 开，第二份 开 | vv 推理 162.62 μs，训练 404.47 μs。 前向写 ScatterAdd，反向写 ScatterAdd。 |

</details>

|组合|推理一 / 二，μs|训练一 / 二，μs|前向接收点加回，μs|反向源点加回，μs|
|---|---:|---:|---:|---:|
|rr|358.20 / 349.20|655.50 / 652.92|200.72|199.56|
|rv|161.14 / 154.19|552.12 / 599.36|53.78|201.22|
|vr|370.32 / 363.65|524.89 / 519.18|200.23|53.86|
|vv|168.89 / 162.62|355.96 / 404.47|53.58|54.54|

最后两列是首份另开采集的训练窗口中每种七次设备任务的中位数。它们只用来辨认变化位置，不能与前两列直接相减。

先沿 rr → rv 走。写接口变了，前向归并时间明显缩短，反向送回源点的那次归并仍在 200 微秒附近。再沿 rr → vr 走，读接口变了，前向投递没动，反向那次归并却从约 200 降到约 54 微秒。这正是 19.3 节从三个重复源点预言的现象。只测前向，会把第二种改动误判为没有研究价值。

最后读两列交付时间。这里推理值得先试 rv，训练值得先试 vv。把一个看似“不规则的读”追到最后，最有力的改善竟出现在它的反向写。这也是后面所有排序试验要面对的竞争者。仅仅赢过 rr，已经不足以说服我们换掉现有实现。

<a id="s19-6-5"></a>

### 19.6.5　把建议放回调用者的两列表

为了测试上面的建议，我们把同一张乱序网格的两个端点按列装入 [131072,2]。现在从第 0 列和第 1 列分别抽出两个步幅为 2 的向量。除了最初造这张输入表，调用者可能承担的转换都得有一笔账。[columns.py](lab/columns.py) 在同一套环境中做了下面几组比较。

|两个端点的准备办法|推理一 / 二，μs|训练一 / 二，μs|
|---|---:|---:|
|直接把切片交给 rr|384.72 / 400.14|704.14 / 707.57|
|直接扩展切片用 vv|219.66 / 236.14|458.99 / 456.70|
|每次紧排两个向量再用 vv|185.97 / 198.92|382.51 / 382.28|
|预先紧排再用 vv|166.35 / 180.25|357.09 / 358.31|
|预先紧排再用 rv|157.38 / 170.38|553.62 / 555.12|

注意第三行。这里明知要复制两份一维向量，也把这两次复制放在时钟里面。因为步幅变了，设备记录从 GatherElements、写入前的 Slice 与 BroadcastTo、ScatterElementsV2，变成前置两项 Slice，随后用 GatherV2 和 ScatterAdd。两次各 41 轮的中位数仍然比直接扩展切片短。

预先紧排时，两份新向量共 2097152 B。单独从两列表生成它们，两轮中位数为 30.55 和 30.08 微秒。若上游本来就能分开产出两端，连这次转换也有机会消失。决定维护何种格式前，先查其他使用者是否仍要两列表。下一节将尝试一项更昂贵的改动，连边的执行次序也一起换掉。

<a id="s19-7"></a>

## 19.7　重排六条边，怎样把梯度还给原来的参数

<a id="s19-7-1"></a>

### 19.7.1　把“排一下”拆成两份可互相检查的表

现在才轮到排序。第 18 章换过节点的物理地址，边的先后没有变。本节让每个点继续住在原来的行，只改处理边的次序。目标是让同一个源点的读取相互靠近，又不改变应用看到的边号。

仍用六边图。按源点做 [稳定排序](https://docs.pytorch.org/docs/2.10/generated/torch.argsort.html)，同一个源点内部保持旧有先后。记 p[k] 为处理位置 k 拿到的**原边号**。把旧源编号排在第一行，依次填空。

|处理位置 k|0|1|2|3|4|5|
|---|---:|---:|---:|---:|---:|---:|
|原来 s[k]|2|1|2|0|3|2|
|排序得到 p[k]|3|1|0|2|5|4|
|新的 s[p[k]]|0|1|2|2|2|3|
|跟着走的 d[p[k]]|1|0|0|1|2|3|
|跟着走的 w[p[k]]|3|2|1|−1|4|−2|

第一位拿到了原边 3。若模型这时要找回原边 3 的消息，从排序后的表里读第 0 行就好。再问原边 0 呢？从排序后的第 2 行读。把每条原边的答案记在 inv[e] 里。两张表之间只有一个规则。

$$
\mathrm{inv}[p[k]]=k.
$$

![图 19-24　从上往下读 p，从下往上找 inv。跟着原边 0 绕一圈，再跟着原边 3 验证一次](figures/permutation.svg)

<details>
<summary>对照例题 · 从原边号找回局部结果</summary>

| 条件 | 结果与判断 |
|---|---|
| 原边 e 0，错用 p 还原 关 | 取排后第 2 行，实际来自原边 0。交付 \[4, -2\]，要求 \[4, -2\]。 |
| 原边 e 5，错用 p 还原 关 | 取排后第 4 行，实际来自原边 5。交付 \[16, -8\]，要求 \[16, -8\]。 |
| 原边 e 0，错用 p 还原 开 | 取排后第 3 行，实际来自原边 2。交付 \[-4, 2\]，要求 \[4, -2\]。 |

</details>

```python
from shared import toy
import torch
q = toy()
p = q.s.argsort(stable=True)
inv = torch.empty_like(p)
inv.scatter_(0,p,torch.arange(len(p)))
assert p.tolist()==[3,1,0,2,5,4]
assert inv.tolist()==[2,1,3,0,5,4]
assert torch.equal(q.w[p][inv],q.w)
assert not torch.equal(q.w[p][p],q.w)
```

刚才还在警告不要用覆盖写，为什么这里敢用 `scatter_`？s 中的 2 出现了三次，p 中的 2 却一定只出现一次。p 是排序得到的原始位置，恰好把 0 到 5 每个数用了一遍。inv 每个位置有且只有一个写者。这个性质让我们能用一次投递生成逆表，无须再对 p 排一次序。

试验刻意选择了一份 p 与 inv 不同的输入。若只交换前两条边，交换两次就会恢复原状。写成 `m[p]` 的错误还原程序反而可以通过。身份测试要包含一个长度至少为三的循环。

<a id="s19-7-2"></a>

### 19.7.2　输出有两张，为什么只有一张需要还原

打开 [engine.py](lab/engine.py) 看 `plan` 和 `apply`。预处理生成新的源、目标和两份位置表。运行时，新的第 k 行从 `X[s[p[k]]]` 取数，乘 `w[p[k]]`，写到 `d[p[k]]`。

拿接收点 0 举例。排序前，边 0、1 各送一份。排序后，第 1、2 个处理位置各送一份。它们投递时用的仍是原接收点编号 0。接收者从来没换位置，所以 Y 直接就是外部要求的顺序。消息表却是按处理位置留下的。要把它交还给下一层，必须按 inv 读回，除非下一层也愿意使用这份新次序。

![图 19-25　同一次排序在 Y 和 M 上分别留下什么。接收点从未改号，边状态却需要逆表](figures/return.svg)

```python
from shared import toy,gold,check
from engine import plan,apply
q = toy()
r = plan(q.s,q.d,"src")
y,m = apply(q,r,True)
check((y,m),gold(q)[:2])
packed = q.x[r.s]*q.w[r.p]
print(packed[r.p][0].tolist(),m[0].tolist())
assert packed[r.p][0].tolist()==[-4,2]
assert m[0].tolist()==[4,-2]
```

另一个常见错法是只重排 s 和 d，权重沿用旧表。新表第 0 条是源点 0 送往接收点 1，正确权重是 3，误用原第 0 个权重就变成 1。本来应该送出 (6,3)，现在只送 (2,1)。若所有边权恰好一样，又会把错误藏住。

<a id="s19-7-3"></a>

### 19.7.3　手工退回权重梯度，再和框架对账

先给排序后的消息表取个局部名字 P。后续边模块按原边号送回 H。P 的第 k 行当初给了原边 p[k]，因此它要取回 `H[p[k]]`。再加上接收点反馈 `D[d[p[k]]]`，便得到这条边的总反馈。

按 19.3 节的办法计算权重梯度，局部得到的是 [27,33,−4,6,22,99]。第一项 27 属于原边 3，不属于参数向量的第 0 项。用 inv 再取一次，才是 [−4,33,6,27,99,22]。输入特征梯度则按新的 s 直接加回原节点表，和 Y 一样不用再重排行。

![图 19-26　从两个上游反馈一起追到权重。先沿 p 找旧反馈，最后沿 inv 把局部答案退回原来的六个参数](figures/weights.svg)

```python
from shared import toy,gold,inputs,check
from engine import plan,train,explicit
q = toy()
r = plan(q.s,q.d,"src")
ref = gold(q)
check(explicit(q,r),ref)
check(train(inputs(q),r,True),ref)
check(train(inputs(q),r,True,"view"),ref)
```

手工路径 `explicit` 显式执行上述两次换序，自动路径 `train` 则让 PyTorch 对前向的 `index_select` 求导。框架只看到一次一般的取数操作，不能仅靠这个算子名知道 p 是无重复的置换。因此有可能为明明没有碰撞的工作也准备一张零表并做加回。这个区别给了编译和算子团队一项新机会。若由上游排序操作保证 p 的唯一性，就可以研究直接用逆表取回。不知道索引来源时，不能把一般的累加偷换成覆盖。

<a id="s19-7-4"></a>

### 19.7.4　排序保留了哪些等价性

稳定排序只保证**相等键之间的顺序**。本章按源点排时，对同一接收者的两条不同源边，原来的先后可能改变。即使按目标排序时保持了目标内部的顺序，并行归并也未必按这个顺序逐个相加。

```python
from lesson import order_error
print(order_error())                 # [0.0, 1.0]
```

用 FP32 从零开始，按顺序加 16777216、1、−16777216。第一步得到 2 的 24 次方，接着加一时，结果落在两个可表示数的正中。按本次舍入规则回到原数，最后得到零。先把正负大数相消，最后加一，结果却是一。参见 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)。

这次差异发生在完全串行的计算中。启用确定性也不能让两种不同的固定求和顺序天生相等。科学模型若需要逐步复现，先定好允许改变的次序和逐步误差边界。实际部署还要把差异带进多步模拟。我们用小二进制分数做的逐项验证，回答的是有没有漏边、写错行或送错梯度。

<a id="s19-7-5"></a>

### 19.7.5　昨天的排列今天还能用吗

考虑一张移动网格，行数和边数都没变。先让所有 X 变号，所有 w 加一。s 和 d 没动。原来的排序表还能用，昨天算好的 `w[p]` 和消息却已经过期。再把第 0 条边的源点从 2 改成 0，直接写回同一块内存。行数、dtype、地址都没动，昨天保存的有序源编号却已经错了。

![图 19-27　把数值、源编号、接收编号三种变化依次送来。哪些对象必须重新生成](figures/valid.svg)

<details>
<summary>对照例题 · 沿着三个版本跟踪同一个接收点</summary>

| 条件 | 结果与判断 |
|---|---|
| 更新 初始，接收点 0 | 版本 1，第 0 行为 \[14, 4\]。 |
| 更新 同地址改源编号，接收点 0 | 版本 2，第 0 行为 \[12, 7\]。 |
| 更新 初始，接收点 3 | 版本 1，第 3 行为 \[-2, -18\]。 |

</details>

```python
from lesson import invalidation
z = invalidation()
print(z["old"][0],z["new"][0],z["last"][0])
assert z["old"][0]==[14,4] and z["new"][0]==[12,7]
assert z["last"][0]==[2,1]
```

[Topology](lab/lesson.py) 给出一种保守办法。由宿主侧组件接管拓扑，接收时复制编号，检查范围。每次替换连接都推进版本，清掉依赖旧编号的计划。调用方承诺不改写借出的计划。若多种设备与数据格式共用缓存，还要分别记录设备、索引类型和计划形式。若外部能绕过所有者直接写入，就没有这种保证。

只改 d 时，按 s 算的 p 其实还可沿用，但缓存的 `d[p]` 必须重建。教学实现选择全部丢弃。若剖析表明重建代价大，再按依赖细分。若把按边的随机掩码、边上的历史量也带进模型，还要规定它们按哪份编号认领数据。至此，排序才有资格参加性能比较。

<a id="s19-8"></a>

## 19.8　读得近了，为什么交付更晚

<a id="s19-8-1"></a>

### 19.8.1　先做一张会让排序付出代价的图

如果把边任意打乱再展示排序多有效，很容易给出过于乐观的建议。现场收到的边，往往已经照顾了某一端。我们准备两道主要考题，同样有 16384 个点、每点八条入边和八条出边、每行 37 个数。

**交叉配对。** 先把目的编号写成八个 0、八个 1，一直写到末行。复制一份完全相同的编号表，固定随机种子打乱，拿去当源编号。这样每个点的读写次数都确定，源与目标之间却很难互相预测。若按源点排得很整齐，原本整齐的写侧有可能被打散。

**乱序网格。** 对接收点 j，让它读距离为 ±1、±63、±64、±65 的八个编号，超出总行数时从另一端绕回。然后对整条边做同一份随机置换。这个小模型借用了网格中相邻接收者往往共享近邻的特点，按一维编号循环构造。没有宣称它精确实现某一物理边界条件。这次源点和目标点在编号上有关系，按一端排序也许会顺带改善另一端。

![图 19-28　把每条边画成平面中的一点。横轴是源编号，纵轴是目标编号。哪一张图按一端排列还会照顾另一端](figures/maps.svg)

<details>
<summary>对照例题 · 换一次排序，检查 256 条边里的端点</summary>

| 条件 | 结果与判断 |
|---|---|
| 输入 交叉配对，次序 原序 | 每组不同源点 254.29，接收点 32.00。两端与计划表共 2,097,152 B。 |
| 输入 乱序网格，次序 原序 | 每组不同源点 254.15，接收点 254.29。两端与计划表共 2,097,152 B。 |
| 输入 交叉配对，次序 按源 | 每组不同源点 32.00，接收点 254.25。两端与计划表共 4,194,304 B。 |

</details>

对每张图都准备四条路。raw 沿原序，src 按源点全局稳定排序，dst 按接收点全局稳定排序，local 只在原来每 256 条边内部按源点稳定排序。第四种不把任何边挪到其他组。排序只改变边的处理位置，点表与原边参数的身份都固定。生成程序和端点规则在 [shared.py](lab/shared.py)，排序、局部范围统计与还原在 [engine.py](lab/engine.py)。

[GNNAdvisor](https://arxiv.org/abs/2006.06608) 提供了联合考虑图结构、特征宽度与处理器分工的思路。[一项在 PyG、DGL 上比较多种重排方案的研究](https://arxiv.org/abs/2409.11129) 把评价延伸到训练时间。这里把改动收得更小，只改边的执行顺序，保留了读写两端都可单独测量的对照。节点重编号、稀疏格式转换与内核分工都还没有加入。

<a id="s19-8-2"></a>

### 19.8.2　不用计时器，先预言方向

把连续 256 条边画在一张纸上，数它们一共引用多少个不同的源点和接收点。再对 512 张纸取平均。若一个源编号在同一张纸上出现八次，计一次。分散在八张纸上，就给每张各计一次。我们人为选择 256 来观察邻近关系，不能据此假定执行库也恰好把 256 条边分给一块。

```python
from shared import load
z = load("work/first/npu.json")["cases"]
for tag in ("cross","shuffle"):
    for name,row in z[tag]["plans"].items():
        print(tag,name,[round(row[k]["unique"]/row[k]["groups"],2)
                        for k in ("s","d")])
```

|输入与次序|每组不同源点|每组不同接收点|
|---|---:|---:|
|交叉配对，原序|254.29|32.00|
|交叉配对，按源|32.00|254.25|
|交叉配对，局部按源|254.29|32.00|
|乱序网格，原序|254.15|254.29|
|乱序网格，按源|32.00|102.00|
|乱序网格，按目标|102.00|32.00|

32 是怎么来的？每个点正好出现八次，256 条连续边按该端排过以后恰好覆盖 32 个点。102 也可以手算。按接收点排时，设一组接收者从 0 到 31。偏移 −65、−64、−63 的三个区间合起来从 −65 到 −32，有 34 个位置。偏移 −1 与 1 合并为 −1 到 32，又是 34 个。正向远处三个区间是 63 到 96，仍然 34 个。负号位置绕到表尾，不产生重复。合起来正好 102。

![图 19-29　32 个相邻接收点的源行覆盖。把每一束里的重叠区消去，留下三个各 34 行的区间](figures/intervals.svg)

局部排序有一项可以事先证明的限制。每张纸上的编号集合完全没变，改变的是纸内的先后。若有人答应只靠组内排序就把每组不同源点从 254 降到 32，拿这个计数可以当场指出问题。它仍有可能改变更小范围内的复用，是否有效留给测量。

<a id="s19-8-3"></a>

### 19.8.3　在两端各放一只表

先沿按行接口 rr，把读和写各自拆出来。[测量脚本](lab/sweep.py) 的 load 只从 X 取行。write 把按相应次序生成的消息提前备好，每次新建零表并加回。infer 做完整推理，包含动态权重换序，暂时假定编号计划已经存在。每一项都和同一输入的参考结果核对。

为分辨短任务，读侧每次连发四次，写侧连发三次，各自在末尾同步后折算。完整推理单独发一次并同步。每种条件都交错做 25 轮。下表是 [第一份单卡实测](lab/README.md#data-npu-json) 的中位数，单位微秒。

|图与排序|读源表|写接收表|完整推理|
|---|---:|---:|---:|
|交叉配对，原序|22.84|149.96|245.35|
|交叉配对，按源|20.84|242.85|356.17|
|交叉配对，局部按源|22.72|152.41|259.27|
|乱序网格，原序|22.72|242.47|348.78|
|乱序网格，按源|20.91|172.19|285.24|
|乱序网格，按目标|20.99|148.98|250.20|

![图 19-30　把两张图同时从原序换到源序。读时间向同一方向动，写时间为什么反向移动](figures/opposite.svg)

<details>
<summary>对照例题 · 保持读写方法，选择工作范围</summary>

| 条件 | 结果与判断 |
|---|---|
| 数据 交叉配对，窗口 取数，单线程 CPU 关 | 中位数，单位微秒。raw 22.843，src 20.84，dst 22.655，local 22.723。 |
| 数据 乱序网格，窗口 取数，单线程 CPU 关 | 中位数，单位微秒。raw 22.723，src 20.915，dst 20.99，local 22.968。 |
| 数据 交叉配对，窗口 加回，单线程 CPU 关 | 中位数，单位微秒。raw 149.96，src 242.85，dst 149.01，local 152.41。 |
| 数据 交叉配对，窗口 取数，单线程 CPU 开 | 中位数，单位微秒。raw 2182.588，src 951.607，dst 2162.51，local 2149.403。 |

</details>

交叉配对上，读取节省约 2 微秒，写入却多用了约 93 微秒。两项测量本来就有不同的提交方式，勿把它们的差直接拿去预测完整推理。看最右一列，用户多等了约 111 微秒。乱序网格上，同一项读取优化与写入改善同时出现。完整推理从 348.78 降至 285.24 微秒。换成目标序还能到 250.20。[第二份记录](lab/README.md#data-npu-json) 的三次序分别为 349.18、287.70、254.19，方向一致。

不能从这个结果反推硬件里究竟发生了几次原子冲突。目标更集中时，相同位置也可能恰好能在局部先合并，或者命中在同一片缓存里。我们已经有证据把主要变化定位到写入阶段，还没有证据把这个阶段内部的某一种机制认作唯一原因。需要自己改变归并分工时，再进第 20 章。

<a id="s19-8-4"></a>

### 19.8.4　加入边状态和反向，名次会不会变

训练步骤要交回 Y、原序 M、X 的梯度和原序边权梯度。再把时间拆成三种。前向创建待求导的图，反向单独使用已经准备好的图并保留它供重复测量，完整步则每次重建并使用新的图。这里的完整步只含这一层和要求的梯度，不含优化器更新。

|乱序网格，rr|训练前向|单独反向|完整步一|完整步二|
|---|---:|---:|---:|---:|
|原序|353.64|415.99|640.99|651.47|
|按源|317.54|366.77|574.03|582.74|
|按目标|277.04|400.29|606.48|613.69|
|局部按源|379.83|470.59|757.98|759.92|

前两列取第一份运行，全部单位为微秒。只看训练前向会选目标序，完整步却是源序更短。反向沿源点加回，给源端的排列提供了另一处用武之地。单独反向有自己的同步，图也来自之前的前向。签收用最后两列直接测得的值。

![图 19-31　把训练里多出的两次换序接回去。哪两个 index_select 在反向多带来一次零表和加回](figures/extras.svg)

查看 [另一次任务采集](lab/README.md#data-trace-json) 中交叉配对的训练路径。原序有 11 项，按源有 17 项。前向多了按 p 取权重、按 inv 取回消息。反向各多一张零表和一次按索引累加。沿计算图补上的六个位置都找得到对应任务。任务数多不能直接说明哪条路慢，乱序网格正好给出了相反的例子。

在 [单线程 CPU 原件](lab/README.md#data-cpu-json) 上，乱序网格按源的完整推理从 15424.57 降至 11107.63 微秒，但带边状态和梯度的整步从 42591.54 升至 60634.91 微秒。若上游只读一次取表基准，很可能同时为两台机器开出同一张错误处方。

<a id="s19-8-5"></a>

### 19.8.5　能否只享受源序的读取，马上回到原来的投递顺序

有个很自然的折中。先按源序取出 X，立刻用 inv 把读到的特征还原到原边序，再按旧的权重和目的表聚合。这样既保持原写入顺序，也不用搬动权重。代价在哪里？

```python
from shared import toy,gold,check
from engine import local_restored,plan
q = toy()
r = plan(q.s,q.d,"src")
check(local_restored(q,r),gold(q)[0])
print(q.x[r.s].shape, q.w[r.p].shape)
```

原来需要先移动 131072 个权重。现在为了还原 37 列特征，要再处理 4849664 个浮点数，一张表就有 19398656 B，而且读和写都要发生。在单独交错的 restore 试验里，交叉配对原序为 246.72 微秒，源序直接投递 358.38，先恢复再投递 253.94。折中救回了大部分损失，仍然没有赢过原序。

![图 19-32　把还原点从权重前移到取行后。一份只有一列，另一份有 37 列，它们各要经过几次全局读写](figures/restore.svg)

如果把相邻的源特征一次搬到片上，在那里按请求顺序挑出来，或许可以连这张大表也不写回去。现在值得试一个小型内核了。先要找到能容在一小块连续源区间里的那一组边。

<a id="s19-9"></a>

## 19.9　在 UB 里按原顺序取数

<a id="s19-9-1"></a>

### 19.9.1　先给专用内核一份有利的输入

上一节的交叉配对很难装进一个小范围。256 条边通常会读遍两百多个分散的源点，最小编号和最大编号可能相隔上万行。若只因为这一组需要 256 行，就从最小编号起连续搬 256 行，很可能漏掉一半以上的请求。

我们换一道更适合片上处理的子问题。假定模型已经按空间小块组织了源表与请求。每包恰有 64 行连续的源特征，收到 128 个取行请求，顺序任意，每个源行在包内恰好用两次。外部要按请求的先后得到 [128,37] 的结果。相邻包的源区间不重叠。这里测的是**从已有源表得到按边排列的特征**。先不乘权重，也不做目标归并，算子的输入和输出都在 GM。

![图 19-33　从第 b 包的全局行号减去 64b，把一次跨全表的读取变成一次可在片上完成的选择](figures/packet.svg)

给第 b 包第 e 条请求写出全局行号 i，局部行号为 `i−64b`。程序先逐包搬入连续的 64 行，再用局部行号从片上取数，按照请求位置直接写出 128 行。若某个局部行号是 64，说明它需要隔壁包的数据。给它取模会变成第 0 行，地址合法而答案错误。此时应当重新分组、增加跨包处理，或者退回原生取数。

<a id="s19-9-2"></a>

### 19.9.2　从行号变成字节偏移

在 Python 里，我们给 `index_select` 一个行号就能取走一整行。Ascend C 的 [Gather 计数接口](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html) 在这里接收的是一份本地偏移表。表中一个数对应一个结果元素，偏移以**字节**为单位。于是第 e 条请求的第 c 列要填

$$
\mathrm{off}[37e+c]=4\bigl(37(i[e]-64b)+c\bigr).
$$

第一包前两个请求取局部行 52 和 44。第一个数从 7696 B 取，第二个是 7700 B，第 36 列在 7840 B。接下来的第 37 号输出位置属于第二条请求，应当回到 6512 B。若顺着上一行继续往后读，错误正好从那条行界开始。

```python
from packet import maps,encode,verify
local,global_ids = maps(1,True)
off = encode(local)
verify(off,128*37)
assert global_ids[:2].tolist()==[52,44]
assert off[[0,1,36,37]].tolist()==[7696,7700,7840,6512]
print(off.max(),off.nbytes)
```

![图 19-34　偏移表第 36 与 37 项恰好位于两行交界处。把 52 当成字节偏移和当成行号会读到完全不同的位置](figures/offset.svg)

<details>
<summary>对照例题 · 判断偏移能否在本包使用</summary>

| 条件 | 结果与判断 |
|---|---|
| 局部行号 52，列 0 | 起点 7696 B。右端不超过 9472 B。 |
| 局部行号 64，列 0 | 起点 9472 B。越过本包，拒绝提交。 |
| 局部行号 52，列 36 | 起点 7840 B。右端不超过 9472 B。 |

</details>

对照 [接口声明](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/include/basic_api/kernel_operator_vec_gather_intf.h#L93-L104) 与 [计数重载的转发](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/kernel_operator_vec_gather_intf_impl.h#L165-L181)，能看到本地偏移表按 uint32 使用。我们的宿主程序用正值 int32 张量装这批位模式，传入之前逐项检查范围与对齐，最大合法起点为 9468 B。不能把一般的有符号负编号借这个转换传给内核。

回到 3510 的 [GatherImpl](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_vec_gather_impl.h#L504-L524)。四字节元素的基址偏移会除以元素宽度。在 [实际向量循环](https://gitcode.com/cann/asc-devkit/blob/89708cdf4b654d2ff5c2b381deee226c44fd0d48/impl/basic_api/dav_3510/kernel_operator_vec_gather_impl.h#L327-L357) 中，再将装入的偏移右移两位，换算成四字节元素下标。把 52 传到这里，它会被解释为从第 13 个浮点位置读。贴着这几行看，抽象接口里的一句“单位为字节”就具体到了哪两个地址会读错。

<a id="s19-9-3"></a>

### 19.9.3　在一个块内安排三块空间

打开 [packet.asc](lab/packet.asc)。每块按循环包数分到一段连续工作。用 rows 接收源特征，table 接收偏移，answer 保存结果。下表是每个工作块每次处理一包时的实际申请，均按单份数据缓冲。

|对象|元素数|单个字节数|申请字节|
|---|---:|---:|---:|
|连续源行|64 × 37|4|9472|
|逐元素偏移|128 × 37|4|18944|
|输出|128 × 37|4|18944|
|合计|||47360|

回忆第 18 章的 148 B。单独搬一行需要考虑对齐。现在一次搬 64 行，9472 已是 32 的整数倍，后两段也都满足条件。可以整体搬入一段紧排数据。没有理由再在每一行后插三个浮点空位。

![图 19-35　两条输入依赖汇合在本地 Gather。输出位置从左向右连续，取数位置由橙色的偏移表决定](figures/ub.svg)

```cpp
auto src=rows.DeQue<float>();
auto off=table.DeQue<uint32_t>();
auto v=answer.AllocTensor<float>();
Gather(v,src,off,(uint32_t)0,YN);
answer.EnQue(v);
rows.FreeTensor(src);
table.FreeTensor(off);
```

这里 YN 是 4736 个元素，基址偏移为零。输出出队后按整段写回 GM。在第 18 章的基础上，多了一个最后读者需要照顾的对象。只要 Gather 还没读完偏移，table 的空间和源数据一样不能覆盖。

这个实现故意采用最容易验证的偏移表。它也有一个显眼的缺点。只为 128 个请求保留 int64 行号原本只需 1024 B，现在要在每一包中读入 18944 B 的偏移。把 64 个源行各读一次省下来的逻辑数据只有 9472 B。尚未估计缓存与取数效率，就不能声称总搬运一定减少。

<a id="s19-9-4"></a>

### 19.9.4　让原生取行和片上取数交同一份结果

[运行程序](lab/packet.py) 用 64 个工作块，各做 1、16 或 32 包。每包局部次序独立打乱。原生一侧直接拿全局行号，用 `index_select(...,out=...)` 写预分配的输出。片上一侧偏移已备好，同样写预留空间。两边都检查每个位置，前后各留 32 个浮点标记，再把输入取负重做一次。连续提交 16 次，末尾同步，取 31 轮折算到每次的中位数，单位微秒。

|包数|原生一 / 二|片上一 / 二|
|---:|---:|---:|
|64|7.18 / 7.24|5.07 / 5.15|
|1024|19.61 / 20.49|16.66 / 17.23|
|2048|32.60 / 32.78|23.30 / 23.40|

这张表说明在给定的包结构和预备条件下，候选有继续研究的价值。还需要排除一个容易忽略的解释。片上版本由直接启动器发出，原生版本走 PyTorch，两边主机工作不相等。再次单独采集每项九个设备任务。以首轮 2048 包为例，原生 GatherV2 的任务中位数为 41.092 微秒，packet_gather 为 39.406 微秒。差距比连发小得多。逐次等完和连续提交改变了队列状态，也可能改变缓存条件。不可把表里的优势全解释成一条向量指令更快。

现在故意把用户的请求跨包打乱，仍旧要按外部次序交付。原生路径改用对应的全局编号。候选先交付包内顺序的暂存表，再做一次 `index_select` 还原。原生和还原的最终结果均独立申请，候选另有预备好的中间表。两边都没有计入发现分组和生成逆表的开销。

![图 19-36　上排每包可以直接写回，下排还要一次跨包还原。把原生路径的直读结果作为同一把尺](figures/lose.svg)

<details>
<summary>对照例题 · 让下游改变请求顺序</summary>

| 条件 | 结果与判断 |
|---|---|
| 包数 2048，需要还原 关，周期相同 关 | 原生 32.604 μs，候选 23.298 μs。连续提交折算。 |
| 包数 64，需要还原 关，周期相同 关 | 原生 7.181 μs，候选 5.071 μs。连续提交折算。 |
| 包数 2048，需要还原 开，周期相同 关 | 原生 47.125 μs，候选 96.821 μs。连续提交折算。 |
| 包数 2048，需要还原 关，周期相同 开 | 原生 32.716 μs，候选 42.904 μs。连续提交折算。 |
| 包数 2048，需要还原 开，周期相同 开 | 原生 46.986 μs，候选 102.824 μs。连续提交折算。 |

</details>

2048 包时，直接按新编号读用 47.125、46.553 微秒。片上取数再还原用 96.82、96.88 微秒。两次都已经慢了约一倍。只要仍须先写出 38797312 B 的包内中间表，再按随机次序读回来，这个版本就不值得为了原本乱序的请求启用。若下游允许接收包内次序，或者能把最终写入合进内核，再做新对照。

<a id="s19-9-5"></a>

### 19.9.5　让所有人共用一张小表会怎样

还有一个诱人的想法。周期性网格上，每一包的邻居模式完全相同，何不把 2048 份表压到一份？第一次比较发现共用表反而慢，但那次同时改变了各包中的行号次序。必须再做一个反例才好下结论。

[同值复验](lab/replicas.py) 先生成唯一的局部次序。甲让所有包访问同一个表首，乙复制 2048 份相同内容，每包访问自己的区间。两者用同一个二进制，整份输入、每个局部偏移值、最终输出和调用次数都相同。两边都在每一包把偏移搬入 UB，甲没有把偏移长期保留在 UB 内。改动的是 GM 中的寻址安排。

![图 19-37　上排所有包读同一段地址，下排读内容完全相同的不同区间。别把少申请的容量当成少执行的搬运次数](figures/replicas.svg)

<details>
<summary>对照例题 · 同值表的容量与时间</summary>

| 条件 | 结果与判断 |
|---|---|
| 方式 一份，第二份 关 | 常驻 18,944 B，设备任务中位数 40.937 μs。 |
| 方式 每包一份，第二份 关 | 常驻 38,797,312 B，设备任务中位数 19.87 μs。 |
| 方式 一份，第二份 开 | 常驻 18,944 B，设备任务中位数 40.956 μs。 |

</details>

|2048 包，同一输出|偏移或编号常驻|连续提交一 / 二，μs|独立设备任务一 / 二，μs|
|---|---:|---:|---:|
|原生行号|2097152 B|34.93 / 32.60|30.062 / 30.121|
|共用一份偏移|18944 B|43.62 / 42.24|40.937 / 40.956|
|每包各一份|38797312 B|23.85 / 23.06|19.870 / 19.744|

```python
from shared import load
import statistics
q = load("work/first/replicas.json")
for k in ("one","copies","native"):
    rows = [u["tasks"][0] for u in q["profile"]["windows"] if u["case"]==k]
    assert len(rows)==13
    print(k,statistics.median(float(r["Duration(us)"]) for r in rows))
```

地址安排变了，差异仍在。到此已经可以否决“共享一份就一定更快”。若继续追问是地址集中、缓存、并发争用还是其他原因，还需要更多证据。可以让每若干包共享一份、逐档改变副本数，或者只在每个工作块开头装入一次偏移。后者会真正减少装入次数。没有这些对照前，先不替硬件指定原因。

这道题给专用内核留下一条清楚的应用边界。优先找已经按包组织、下游也能消费这种次序的程序。申请表空间之前，还得问这些表能服务几个时间步。下一节回到原来的网格，把一次性和每步费用都交给同一只时钟。

<a id="s19-10"></a>

## 19.10　让计划在过期以前收回成本

<a id="s19-10-1"></a>

### 19.10.1　先在纸上报一个会被推翻的次数

我们可以拿第 19.8 节的时延去问应用团队一个现实问题。假定他们暂时只能使用按行接口 rr。收到一份乱序网格，按目标排一次，能否在下次拓扑更新前把时间挣回来？

设应用已经发出 E 个边号，生成两个端点向量需要 G。额外创建排序计划需要 P。原序每步耗时 B，按新序每步耗时 S，包含随本步变化的权重取数与需要的还原。拓扑有效 n 步。先假定这些费用依次发生，彼此不重叠。

|路径|到第 n 个结果时的总耗时模型|
|---|---|
|原序|G + nB|
|建一次|G + P + nS|
|每步重建|G + n(P + S)|

若 B 不大于 S，增加复用次数不会弥补每步损失。若 B 大于 S，要求严格省时，就要让 n 大于 P 除以每步节省。结果恰好是整数时不能直接停在那里，因为此时只是打平。

![图 19-38　在横轴上数已经交付的结果。建表让直线抬高，每步节省改变斜率，两个效应分别画在哪里](figures/pay.svg)

<details>
<summary>对照例题 · 找严格获利的第一个结果</summary>

| 条件 | 结果与判断 |
|---|---|
| 建表微秒 300，每步节省 60 | 建表 300 μs，每步节省 60 μs。从第 6 次开始严格获利。 |
| 建表微秒 600，每步节省 60 | 建表 600 μs，每步节省 60 μs。从第 11 次开始严格获利。 |
| 建表微秒 300，每步节省 150 | 建表 300 μs，每步节省 150 μs。从第 3 次开始严格获利。 |

</details>

在第一份单独计时中，乱序网格目标序建表 147.30 微秒，推理 348.78 对 250.20 微秒。每次省 98.58 微秒。一次不够，两次有希望。这个 P 包含生成 p、构造 inv、按 p 取得新的两份端点。即使只交 Y，当前的通用计划也建了 inv。只做推理时还可以研究删掉这份不需要的逆表。

```python
from shared import load
from math import floor
q = load("work/first/npu.json")["cases"]
for tag in ("shuffle","cross"):
    z = q[tag]["windows"]
    for order in ("src","dst"):
        p = z["build"]["median"][order]
        u = z["infer"]["median"]
        gain = u["raw"]-u[order]
        print(tag, order, floor(p/gain)+1 if gain>0 else None)
```

交叉配对的源序每次都比原序慢，打印 None。这里的“无期限可回收”限于公式的前提，不能用来否决所有规模或别的算子实现。

<a id="s19-10-2"></a>

### 19.10.2　把从边号生成端点也放进计时区间

打开 [lifetime.py](lab/lifetime.py)。输入已经在设备上，包含一份按规则网格排列的源点和接收点表、上游给出的边发出次序，以及两份不同的节点值、权重和上游反馈。我们从上游给定的次序生成实际使用的 s 和 d。每一次测量都做这两次取表，原路径也付同一笔 G。如何从几何坐标搜索邻居不属于这个操作，费用没有混进来。

接着分三种安排。原序直接使用 s 和 d。建一次在第一个结果前建立计划，以后一直用到本轮测量结束。每步重建即使编号没变也重做 p、inv 与两张有序端点表。这个对照可以测出误把数值更新当成拓扑更新的成本。

![图 19-39　让节点值和边权交替变化，编号保持同一版本。三条路线都必须先从上游次序生成两份端点](figures/life.svg)

每一步在两份不同的数值之间交替。沿用的是计划，没有沿用任何上一步的消息、输出或梯度。每次只保留最近一步的结果，调用都提交到同一流。主要试验每一步结束都等完，另外再测八步只在最后等待。这里控制的是可复用期限，不模拟同一轨迹的时间积分精度。

把原序、按源一遍、按目标一遍、逐步按源、逐步按目标各做两套，分别使用 rr 和 vv。两套要交付的张量形状和数值相同。先为每组检查最终结果，再做热身和 23 轮交错计时。每个读数都是整段完成的总微秒数，没有除以步数。

|推理次数|rr 原序|rr 目标排一次|rr 目标每步排|vv 原序|
|---:|---:|---:|---:|---:|
|1|388.83|393.24|389.68|202.11|
|2|831.05|780.49|912.30|468.14|
|4|1493.85|1213.30|1526.68|745.39|
|8|2962.68|2279.64|3031.21|1463.44|
|16|5673.94|4185.18|5705.31|2660.64|

第一步时“排一次”和“每步排”做的是同一件事。两列仍有几微秒差距。这是读表时一个有用的自检，不能把任何两个不完全相同的数都解释成算法差别。不同步数分开计时，第二行也不是把同一个首步读数复制两遍。

<a id="s19-10-3"></a>

### 19.10.3　先问在和谁比

看 [第一份累计记录](lab/README.md#data-life-json) 和 [独立重跑](lab/README.md#data-life-json)。固定 rr，目标序只建一次。按同轮候选减原序配对，单次时差的中位数为 +3.69、+4.81 微秒。两次时为 −53.02、−94.12 微秒，两轮各 23 对都赢。四、八、十六次的方向也相同。**在这两份记录的按行接口、逐步同步和乱序网格条件下，第二次交付是首个稳定获益的观测点。**

另外一次独立复测中。[第三份原始样本](lab/README.md#data-life-json) 在第一步出现相反的符号，配对差为 −2.66 微秒，23 对里赢了 16 对。第二步仍然全部胜出，配对差 −94.41 微秒。所以不能向调用方保证第一次一定亏损。只有一次调用时，几微秒的差不足以支持维护一份新计划。

换一个基准，允许先保留原序改为 vv。只看首轮八次，原来的 2962.68 微秒先降到 1463.44，比花钱建目标序计划的 2279.64 还短。若在 vv 上继续排呢？相比 vv 原序，八次目标序反而多用 188.26、192.27 微秒，十六次多用 254.36、286.57 微秒。实测范围内没有出现可靠回本点。

![图 19-40　遮住下半图时容易批准一份排序计划。恢复另一种现成接口后，再问同一笔建表费值不值](figures/contest.svg)

<details>
<summary>对照例题 · 在自己的接口上判断回本</summary>

| 条件 | 结果与判断 |
|---|---|
| 推理次数 2，两端展开 关，每步重建 关，第二份 关 | 总时间 831.05 → 780.49 μs。配对差 -53.02 μs，赢 23 / 23 对。 |
| 推理次数 1，两端展开 关，每步重建 关，第二份 关 | 总时间 388.83 → 393.24 μs。配对差 3.69 μs，赢 6 / 23 对。 |
| 推理次数 2，两端展开 开，每步重建 关，第二份 关 | 总时间 468.14 → 628.71 μs。配对差 161.97 μs，赢 0 / 23 对。 |
| 推理次数 2，两端展开 关，每步重建 开，第二份 关 | 总时间 831.05 → 912.3 μs。配对差 73.95 μs，赢 1 / 23 对。 |
| 推理次数 2，两端展开 关，每步重建 关，第二份 开 | 总时间 731.8 → 635.18 μs。配对差 -94.12 μs，赢 23 / 23 对。 |
| 推理次数 2，两端展开 开，每步重建 开，第二份 开 | 总时间 361.46 → 577.22 μs。配对差 216.92 μs，赢 0 / 23 对。 |

</details>

```python
from shared import load
from statistics import median
a = load("work/first/life.json")["windows"]
def verdict(window,impl,order):
    q = a[window]["samples"]
    u,v = q[impl+"/once_"+order], q[impl+"/raw"]
    diff = [x[1]-y[1] for x,y in zip(u,v,strict=True)]
    return round(median(diff),2),sum(x<0 for x in diff)
assert verdict("infer_sync_2","row","dst")==(-53.02,23)
assert verdict("infer_sync_8","view","dst")== (188.26,1)
print(verdict("infer_sync_16","view","dst"))
```

这里的十条路径没有枚举所有混合方式。第 19.6 节推理很有竞争力的 rv 就没放在这张累计表内。已有的 vv 原序足以驳回把 rr 的回本结论推广给所有接口的请求。若产品允许选 rv，仍需按它的真实输入与交付方式重测，不能擅自给它也报两步。

<a id="s19-10-4"></a>

### 19.10.4　训练多走几步，结论为什么会摇摆

训练里先看限定 rr 的源序。单独测量很有吸引力，完整一步从 640.99 降到 574.03 微秒。可把建表放回去，连续测到八次，两轮的配对差分别为 +107.83 和 −416.17 微秒。十六次仍是 +24.88 和 −862.80 微秒。直接报告一次“第几步开始回本”，会把另一次运行的相反证据藏起来。

现在只换等待方式。八步都交给设备，最后才同步。rr 源序相对 rr 原序，两次各多用了 983.40 和 967.82 微秒。早先各自等待时部分工作能否重叠、主机是否持续供给、临时值何时释放，都会影响最后的排序。该结果足以说明单次测量的线性外推不能签收这一请求。要指明哪一项导致反转，还需要按批次追踪时间线。

![图 19-41　同样八次训练，把等待从每一步移到最后。保留两轮各自的配对差，不要先合成一个平均数](figures/barrier.svg)

<details>
<summary>对照例题 · 保持八次训练，只改等待位置</summary>

| 条件 | 结果与判断 |
|---|---|
| 只在最后等 关，第二份 关 | 总时间 5371 → 5484.71 μs。配对差 107.83 μs，赢 0 / 23 对。 |
| 只在最后等 开，第二份 关 | 总时间 4387.52 → 5359.04 μs。配对差 983.40 μs，赢 0 / 23 对。 |
| 只在最后等 关，第二份 开 | 总时间 5287.38 → 4878.68 μs。配对差 -416.17 μs，赢 23 / 23 对。 |
| 只在最后等 开，第二份 开 | 总时间 4386.05 → 5346.82 μs。配对差 967.82 μs，赢 0 / 23 对。 |

</details>

更重要的是，在这两个八步末尾才等待的实验中，vv 原序交付分别用 3063.52 和 3092.95 微秒，rr 原序为 4387.52 和 4386.05。把输入接口先选对，比争论 rr 的源序究竟在哪一轮取胜更有价值。

<a id="s19-10-5"></a>

### 19.10.5　把结论交给负责修改的人

评审到这里，已经可以把开头那张性能单分派出去。

|收到的证据|先到哪里改|何时停止这条尝试|
|---|---|---|
|指定 out 后出现回退和主机复制|PyTorch 后端注册和适配，先试确认过别名的原地写法|新版本已具备目标重载，重测无差距|
|同一份端点切片触发了额外转换|端点生产者或框架调用处，比较紧排一维与展开视图|包含复制、保存与更新后没有收益|
|原生按行接口受限，目的无序且反复推理|图执行计划，缓存有序端点，随拓扑版本失效|换可用强基线后或到首次失效前不能回本|
|局部请求本来就能直接成包交付|考察 UB 取数和偏移表示|需跨包还原，或者偏移存储超出预算|
|改源读取只省少量时间，接收侧仍然很长|把读法固定，单独研究谁拥有每个接收结果|没有写侧阶段和完整交付的证据时，先不做专用归约|

这里最容易高估的是一种只和旧实现比过的改动。请在签名前再补一行，写清楚用户今天实际能用的最快途径，以及阻止他们直接用它的约束。若没有这种约束，它才是你应该对照的起点。

<a id="s19-11"></a>

## 19.11　实验课　验收一份改动边表的申请

<a id="s19-11-1"></a>

### 19.11.1　建立一份可以独立重做的记录

你收到的改动只有一句话，“邻居排序以后，取数快了一些”。请用不超过一页纸决定它是否值得合入。左边写应用实际使用的三组信息，谁拥有原编号，谁要保留逐边状态，这张表会活多久。右边留四个位置给证据，修改前的执行任务，修改后的实际任务，最小错例，包含准备与交付的成对时间。

从独立包 ch19 目录开始。阅读 [环境和复现条件](lab/README.md)、[程序入口](lab/run.py)。每次给一个还不存在的输出目录。先用 CPU 读者环境，运行以下命令。

```bash
python lab/run.py local

python lab/run.py sweep --full --seed 192
```

先完成三道独立检查。

第一，把六条边中的一条源编号改掉。保证入边总数不变，比较缓存的旧表和重建后的计划。只看 Y，再加 M、输入梯度、权重梯度。想办法构造一处 Y 不变而 M 已变的错例。正式验收必须能识别它。

第二，给 `packet` 的一包请求添一个本地行号 64。必须在交给设备前拒绝。再把合法表中的某一个偏移改成非四字节对齐的值。单靠检查最大行号能否抓住第二个错误？

```python
from packet import maps,encode,verify,prototype
v,_ = maps(1,True)
assert prototype(1,True)["bytes"] == 18944
o = encode(v)
o[11] += 1
try:
    verify(o,4736)
except ValueError:
    print("字节偏移未对齐，已拒绝")
else:
    raise AssertionError("不可提交")
```

第三，选定 [首份](lab/README.md#data-life-json) 和 [第二份](lab/README.md#data-life-json) 数据中的相同条件。按轮次算差，再找一个改变符号的试验。确认改变的是哪一个条件。如果换了数据、指标和同步方式，就不能只给一个原因。

![图 19-42　把四份证据放回同一份申请。性能排序变化以前，先查输出有没有换人、时间有没有漏算](figures/evidence.svg)

有自己可用的一张 950DT 时，在配套的 CANN、torch_npu 环境下运行下一组。先确认环境变量只暴露已分配的那一张设备。`device` 包含一次专门复现后端回退的无梯度调用，若环境禁止回退，保留报错和版本。不会用它来计算训练梯度。

```bash
python lab/run.py where --npu --only device gate
python lab/run.py card --npu
```

核对调度表时先看安装的扩展版本。若新版本已经补了 `scatter_add.out`，旧的缺口就应重新评估。对新的任务名，先找回当前机器的时间窗口，避免把变化本身当成实验失败。

<a id="s19-11-2"></a>

### 19.11.2　练习

**1　两种起点。** 从 76 列的 FP32 底表取 `x[:,1:75:2]`。要读逻辑行 3 列 5，若内核拿到存储起点，字节偏移是多少？若传来的是视图首地址呢？

**2　一起占一格。** 一张按行连续、表首按 32 B 对齐的 37 列 FP32 表。第 0 行和第 1 行合起来触及多少个 32 B 区间？为什么与逐行相加不同？这两行是否一定互相覆盖写入？

**3　反向读三次。** 保持六边例子的 D 和 w，取消边状态的直接输出。第 2 个源点收到哪几项反馈？给第 2 条边的权重梯度是多少？编号从零开始。

**4　底表不是零。** 用 19.3.4 的三行消息，把底表改为每项 3。若只传 [3,1] 的编号，接收点 2 得到什么？若用正确编号却忘了在复用缓冲前恢复底表，连续两次相加后得到什么？

**5　谁能降成行号。** 两行两列的编号是 [[2,2],[0,1]]。能否把第一列抽出来改用 `index_select`？若测试中两个源点的风速恰好一样，如何避免得出错误结论？

**6　两个 16。** 在本章所读版本中，沿轴 0 选 12 行，每行 8 列。将行数改为 32、宽度仍为 8。又将宽度改为 64。指出 CUDA 取行小索引判断和 CPU 散射扩展判断分别可能在哪一步改变，并给出其他必要条件。

**7　同一个 False。** 同事拿 `index_add_` 后端直接登记为 False 的结果，断定两次归并都在 CPU。如何用本章机器上的三个位置纠正这个判断？

**8　一个交换不够。** 在六边表中用 p 代替 inv 去还原边状态，原边 0 会拿到哪条边的结果？为什么一份只交换两行的单元测试会漏掉它？

**9　局部排序。** 某连续 256 条边读到 251 个不同源点。把这一段内部稳定排序，不跨段。求排序后同一段内的不同源点数。若进一步允许跨段，每个点全图出现八次，最少可能有多少个源点？

**10　片上地址。** 第 3 包的第一个请求取全局第 204 行，结果要读第 7 列。写出包内编号和字节偏移。若把全局编号直接乘 148 交给 UB，会怎样？

**11　严格回本。** 建表 300 微秒，原序每步 210 微秒，排序后每步 150 微秒。忽略重叠。拓扑最多五步就变，是否值得？另一个未排序实现只用 138 微秒时又怎样？

**12　集合天气预测。** 一批集合成员共用观测站到网格的连接。少数源站点被频繁读取，接收点数目大且分配均匀。后天有一批站点迁移，部分观测值每小时变化。按接收点排一次就能解决源端问题吗？列出可以共享的对象、必须重建的对象和两个试验。

<a id="s19-11-3"></a>

### 19.11.3　解答与复查

**1**　相对存储首地址是 (3×76+1+5×2)×4，即 956 B。视图起点已经向后移动 4 B，再加 952 B 即可。若把前者加在视图首地址上，会向后错一个浮点位置。

**2**　总长 296 B，覆盖 10 格。逐行分别是 5 和 6，交界处共用编号 4 的一格。第 0 行结束于字节 147，第 1 行从 148 开始，可以完全没有相同的元素地址。

**3**　三条边 0、2、5 分别给出 (1,3)、(−2,−4)、(4,0)，总和 (3,−1)。第 2 条边的权重用 D[1] 与 X[2] 点积，2×4+4×(−2)=0。若仍算出 6，说明沿用了已经取消的 H。

**4**　只有第一列被更新，得到 (6,3,3)。正确编号每次加 (3,7,11)。若只在第一次前设底表，第二次结束是 (9,17,25)，多留了一次完整贡献。

**5**　不能。第二行的第二个编号指定源点 1，第一列却是 0。可以让不同站点、不同列填入唯一值，还要按逻辑编号验证整行是否恒定。仅仅比一份碰巧相同的输出不足以证明允许改写。

**6**　从 12 改到 32 跨过 CUDA 的小编号数条件，另须满足输入、输出和索引的地址计算要求。CPU 散射这边看内层通道数，8 仍然太小。等到 64 才通过这一项，还要满足构建、排序能力、设备、dtype、布局和维度等条件。两个判断不能互换。

**7**　先读计算后的 PrivateUse1 表项，分清默认实现与后端回退。再看结构化委派和 `index_add.out` 的 NPU 注册。最后回到同一窗口内的 `aclnnIndexAdd` 和 InplaceIndexAdd 任务。遇到 `scatter_add.out` 时，同样查表、回退提示和同步复制，不能沿用另一重载的结论。

**8**　p[0]=3，排后第 3 行来自原边 p[3]=2，误取 (−4,2)。两行互换的排列满足 p 与 inv 相等，故错误代码通过。使用三循环还有一个好处，能同时检查把权重送往新位置和把梯度退给旧参数的方向。

**9**　仍是 251，重排没有改变集合。跨段允许把同一个点的八次读取凑到一起，每段至少需要 32 个点。这个下界没有回答接收点将被分散到哪里。

**10**　第 3 包从全局行 192 开始。局部编号为 12，偏移 (12×37+7)×4=1804 B。直接用全局编号会超过本包 9472 B 的源区。应当在提交前检查局部范围，不能靠输出看起来正常来放过越界。

**11**　每次节省 60，五次恰好抵消建表，严格获利要从第六次起。若拓扑寿命至多五次，放弃。把基线换成 138 后，每步都多花 12，任何正的复用次数都无法回本。

**12**　按接收点排序直接改变的是投递顺序。若源与目标编号相关，也许能间接改善读取，但均匀的接收次数本身没有给这种保证。成员可以共用拓扑版本、排序和逆表，不能共享本来就不同的特征、权重与输出。观测值更新时换值。站点迁移后核查连接和插值权重，若端点改变，重新生成相应计划。先固定写法和交付，比较三种读序的取表与完整时间。再固定读序，分别测原生加回和候选归并，连同梯度和跨成员准备费一起比较。

<a id="s19-12"></a>

## 19.12　本章总括　把一条边走两个来回

开头消失的那项设备工作，现在可以解释了。指定输出缓冲确实让结果回到了指定地址，可所选重载在本机走到了 CPU。那份逻辑上有 37 列的索引也有了解释。列步幅为零，底层可以只存一列编号，后端还能从这个布局中看出按行请求的结构。更换取数接口还改变了反向写回。把这几件事连起来，才知道先去改哪一层。

如果只能带走一幅图，请把手指放到边表中间，沿一条边走两个来回。

![图 19-43　去程把源行交给接收点，回程把贡献交还源点和参数。再沿计划的顺序走一遍，找出哪段路只是把位置换回去](figures/roundtrip.svg)

**第一个来回，跟着值走。** 从哪个源地址读，准备往哪个目标加？反向从目标读反馈，又往哪个源地址加？一个编号出现十次，前向也许可以少读几次，反向却一份贡献都不能丢。沿这条路去查设备记录，往往能发现最慢的写操作早在前向选读接口时就已决定。

**第二个来回，跟着身份走。** 原来第 e 条边被谁拿走，它的权重、下一步状态和梯度交给谁？若只换执行顺序，节点可以留在原地，边上的东西要能认回原编号。问清这段路，才能看出有些排序省下的是几个源行，换来的却是一次整张边表的还原。

回到评审桌上，再在图下写一个期限。下次换数据只需覆盖值，还是连接已经改变？这次等待在单步末尾，还是允许连续提交？有些优化只在执行计划还有效、下游接得住这个顺序、当前接口确实没有更好的现成路径时成立。**让真正要交付的最后一份结果替方案计时。**

现在把条件再变一次。源点已经按空间分块，读法也选好了。调度器说所有接收者合计只有 140 条消息，分给四个工作块平均每块 35 条。你翻开任务表，却看见最忙的块要做 98 条。再整理一次源编号，能让它早些交出结果吗？

下一章保留这份读法，单独改变每一行由谁负责。我们要把最长的一行拆开，又要找一个人把所有部分和正确收回来。

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [CANN、硬件架构与领域算子库](../README.md) · [上一章](../ch18/README.md) · [下一章](../ch20/README.md)
