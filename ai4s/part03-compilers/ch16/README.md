# 第 16 章　Inductor、XLA、TorchAir 与 GE 的实现思路

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch15/README.md) · [下一章](../ch17/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [16.1 先让三条路签收同一份工作](#s16-1)
- [16.2 去 Inductor 里找一条失踪的索引加](#s16-2)
- [16.3 拒绝融合后，为什么只进一次](#s16-3)
- [16.4 沿 JAX 和 XLA 拆开白板上的四项](#s16-4)
- [16.5 让四个执行者指出自己的左邻](#s16-5)
- [16.6 回到昇腾，找出是谁写下了十五项](#s16-6)
- [16.7 哪些节点走到了设备](#s16-7)
- [16.8 少一项任务，为何没省时间](#s16-8)
- [16.9 把一个真正缺失的转换接上去](#s16-9)
- [16.10 实验课　独立审一份优化申请](#s16-10)
- [16.11 本章总括　擦掉数字，还剩什么](#s16-11)

</details>

同事把一段网格模拟的聚合程序搬到昇腾，带来一个相当具体的请求。另一套系统跑这一段只看见 **4 项**，我们这里却有 **15 项**。能不能请编译器组把多出来的十一项消掉？

另一个项目也遇到了麻烦。它反复更新同一张场，每次从左边的格点取一个数。编译器把十六步收进一个循环，图短了很多，跨分片搬运却没见少。现在连该把问题交给算子组，还是交给并行策略组，大家都有分歧。

请暂时别擦掉白板上的两个数字。它们都来自实际记录，也确实对应同一个函数的同一批输入。**要能给同事一个有用的答复，你得把其中一行数据从程序入口跟到设备完成。** 走到一半，索引会改名，循环会变成一个调用，外面写着函数式更新，里面却会出现原地写。

这一章要学会查这些变化。我们用 PyTorch 的一张图走两条路，走到 Inductor 生成的 CPU 循环，也走到 TorchAir 转换后由 GE 构建的昇腾任务。再用 JAX 表达同一项工作，沿 XLA 看循环和通信。最后动手改一个真正挡住执行的转换入口，并决定另一项已经减少设备任务的改动值不值得上线。

<a id="s16-1"></a>

## 16.1　先让三条路签收同一份工作

![图 16-1　在两张记录中分别圈出提交者和接收者。两条路中间都还有一道门](figures/ticket.svg)

<a id="s16-1-1"></a>

### 16.1.1　从两次投给同一行的消息开始

先修的第 11 章讲过程序中的值怎样变成图上的边，第 13 章让我们把会改变的状态显式交给下一步。现在试着把两件事接起来。拿一张四行两列的表，表里原来就有值。三条边各带两列消息，依次送到 2、0、2 号点。先写下你希望交给**下一层**的表。

```python
import torch
b = torch.tensor([[1.,-2.],[7.,1.],[0.,5.],[2.,4.]])
x = torch.tensor([[2.,1.],[-1.,4.],[5.,-2.]])
i = torch.tensor([2,0,2])
y = b.index_add(0, i, x)
assert y.tolist() == [[0,2],[7,1],[7,4],[2,4]]
assert b[2].tolist() == [0,5]
```

第一个参数 0 选中行轴。沿着每条边只读一次目的行号，同一条边上的两列都去那一行。比如第 2 行从 (0,5) 开始，先加 (2,1)，再加 (5,−2)，最后得到 (7,4)。第 1 行没收到消息，仍然要交出 (7,1)。下一层还可以走一条旁路继续读旧表。这个看似多余的要求，稍后会决定一个拷贝能否删除。

![图 16-2　盖住最右一列，分别尝试覆盖写、从零开始加、从旧值开始加。空行和重复行会指出不同的错误](figures/mail.svg)

<details>
<summary>对照例题 · 选一行，逐条收消息</summary>

| 条件 | 结果与判断 |
|---|---|
| 目的行 2，已处理条数 3，从零底表开始 关 | 第 2 行的各次状态 \[0, 5\] → \[2, 6\] → \[7, 4\]。 有旧表的完整目标为 \[7, 4\]。 |
| 目的行 3，已处理条数 3，从零底表开始 关 | 第 3 行的各次状态 \[2, 4\]。 有旧表的完整目标为 \[2, 4\]。 |
| 目的行 2，已处理条数 0，从零底表开始 关 | 第 2 行的各次状态 \[0, 5\]。 有旧表的完整目标为 \[7, 4\]。 |
| 目的行 2，已处理条数 3，从零底表开始 开 | 第 2 行的各次状态 \[0, 0\] → \[2, 1\] → \[7, -1\]。 有旧表的完整目标为 \[7, 4\]。 |

</details>

怎样让训练也能揭穿做错的实现？给输出四行依次配上权重 (1,−1)、(2,3)、(4,−2)、(3,1)，逐元素乘后全部相加。四行贡献 −2、17、20、10，损失 45。如果只给第 0 条消息的第一列加一个很小的量，输出第 2 行的第一列随之增大，损失增量是这个量的四倍。第 2 条消息有同样的权利。即使前向把两条边合并了，反向仍须把同一行权重分别发回两条边。

```python
from reference import fixtures
s = fixtures()
assert s["tiny"]["loss"] == 45
assert s["tiny"]["dx"] == [[4,-2],[1,-1],[4,-2]]
assert s["tiny"]["db"][1] == [2,3]
```

这就是本章从 MeshGraphNets 一类消息传递程序提取的稀疏工作。读者可以回到 [MeshGraphNets 的处理模块](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/meshgraphnets/core_model.py#L39-L56) 认出按接收者汇总的那一步。实际模型还要把聚合结果和节点特征交给更新网络。这里刻意分开**从零开始聚合**和**有旧表的累加**，后者便于考察残差和存储所有权。我们没有在给整个模型测速。

<a id="s16-1-2"></a>

### 16.1.2　把所有后端都很容易猜对的样本换掉

把表放大到 8 行、37 列，有 140 条消息。分给八行的条数依次是 64、31、21、13、7、3、1、0。为什么选这么不整齐的数？最后一行专门检查旧值，倒数第二行检查只投一次，第一行承受 64 路汇入。37 列还会给一次处理 8 个数的代码留下 5 个数的尾巴。

让消息、底表和权重都用连续的 FP32。前两者步幅均为 (37,1)，即同一行右移一列走一个元素，换行走 37 个。消息表占 140 × 37 × 4 = 20720 B，底表和新结果各占 1184 B。目的行号只有 140 个，int64 占 1120 B，换 int32 省 560 B。到此能承诺的只是**一份常驻输入**的变化。请求方手里若还拿着旧索引，还得另算新索引的寿命。

![图 16-3　从行出发找消息。八行各留 64 个槽，浅色槽里填的是 140 号零行的地址](figures/slots.svg)

<details>
<summary>对照例题 · 总容量富余也会装不下吗</summary>

| 条件 | 结果与判断 |
|---|---|
| 每行组数 16 | 每行 64 槽，共 512 槽。逐行溢出 \[0, 0, 0, 0, 0, 0, 0, 0\]。 可容纳，空槽 372 个，逻辑槽值 75,776 B。 |
| 每行组数 20 | 每行 80 槽，共 640 槽。逐行溢出 \[0, 0, 0, 0, 0, 0, 0, 0\]。 可容纳，空槽 500 个，逻辑槽值 94,720 B。 |

</details>

留一条可能更适合规则计算的路。每个目的行分 16 组，每组四个槽，填入发往该行的消息编号。最后给消息表添一条全零消息，编号 140。用它填完 512 − 140 = 372 个空槽。每组先归约四个数，再把每行的十六组加起来。这样的转换把并发写一个位置的问题换成多个位置读同一行的问题。付多少，取决于读完的数有没有整张存下来。

```python
from program import setup, direct, slots
import torch
b,x,i = setup("direct64")[0]
g = setup("slots32")[0][2]
assert g.view(8,64)[6,:4].tolist() == [139,140,140,140]
assert torch.equal(direct(b,x,i), slots(b,x,g))
assert g.numel()*37*4 == 75776
```

换型也有一道容易漏掉的门。编号必须先落在表内，且能由目标整数表示。把 4294967297 先截成低 32 位再检查，会得到极其可信的第 1 行。若输入来自主机，最好在建表时一并验证。逐次对设备张量求最大值再读回主机可能凭空增加同步。第 15 章的结论在这里仍然管用，形状不变却换了目的行，就得重新检查四槽表。

[参考程序](lab/reference.py) 用独立的双循环把消息投过去。第一个样本的值用四分之一作单位，权重用八分之一作单位，连同中间和都落在 FP32 可精确表示的范围内。选择它们是为了让漏一项、写错行容易被发现。直接累加的损失为 −0.34375，零底为 −0.4375。后者完全不读旧表，PyTorch 在允许未用输入时交回 `None`，JAX 对同一无依赖参数给出一张零梯度。即使数值优化器习惯把两者看成相同，检查接口时也要保留区别。换到任意浮点消息，归约顺序改变后的误差还要另测。

<a id="s16-1-3"></a>

### 16.1.3　从一个绕过行尾的数看十六个时间步

第二份工作故意反过来。行内的邻接极其规则，麻烦来自**同一行要读很多代**。8 个独立样本，每个样本 64 个格点，沿最后一维首尾相接。每步保留原值的四分之三，另四分之一由左邻提供。系数 a 是实际传进来的 FP32 标量，可以求导。一次更新要读同一代的左右两项。边算边写回，第二个格点就可能读到第一格的新值。

![图 16-4　只看最左一格会漏看向右送出的量。先算出两步的值，再从最右侧开始追问损失由谁负责](figures/two.svg)

<details>
<summary>对照例题 · 跟随两个格点之间的份额</summary>

| 条件 | 结果与判断 |
|---|---|
| 向右给出百分比 25 | 两步后 \[2.25, 1.5, 0.25, 0\]，平方和 7.3750。 共享参数梯度 -14.000。 |
| 向右给出百分比 100 | 两步后 \[0, 0, 4, 0\]，平方和 16.0000。 共享参数梯度 64.000。 |

</details>

从 (4,0,0,0) 出发，第一步得到 (3,1,0,0)，第二步得到 (2.25,1.5,0.25,0)。末态平方和 7.375。现在用同一条规则倒推一次。末态第一、二格的损失导数分别为 4.5 和 3，前一代第一格给它们的份额是 0.75 和 0.25，所以该格收到 4.125。再从下一格收回的导数为 2.375。把第一步参数增大一点，最初的 4 就多送一点到第二格，损失的变化率是 4 × (2.375 − 4.125) = −7。第二步也用同一个参数，又贡献 −7。只对最后一步求导就会少一半。

```python
from reference import seed, evolve
x,a = seed()
r = evolve(x,a)
assert x.strides == (256,4) and a.shape == ()
assert r["history"].shape == (16,8,64)
assert abs(float(r["loss"])-82.000825) < 1e-5
assert abs(float(r["da"])+119.882862) < 1e-5
```

注意 NumPy 的步幅以字节计，换作 PyTorch 的元素就是 (64,1)。真实标本每行初值取连续编号模 17，减 8 再除以 8，编号跨行继续。正式执行 16 步。独立答案把每个格点分给自己和右邻，和框架从左邻取数的写法相互检查。还把 a 上下各扰动 2 的负 15 次方，中心差分得到约 −119.882863。框架计算必须保持 FP32，逐元素与双精度答案比较，绝对容差 0.000002，相对容差 0.00003。

<a id="s16-1-4"></a>

### 16.1.4　选一个收货人，才知道哪一份存储有用

![图 16-5　一次勾选一个出口。时间从左至右，末态和轨迹最后一帧可能数值相同，接口并未保证两者共用地址](figures/orders.svg)

推理请求只取末态，交出 2048 B。诊断请求还要交出第 1 至 16 步的轨迹，新增 32768 B，不含初始帧。训练请求交末态平方和、对初值的 512 个导数和对 a 的一个导数，训练内部如何保留旧值由实现选择。可见的输出小，完全可能需要大量临时空间。

到此可以装好第一只观察窗。要横着比较两列，先在纸上写明函数、轴、输入范围、精度、交付物、计时起止。然后竖着看一列。前端怎样描述工作，中间如何改写，运行时收到了什么，最后哪一个对象被真正读写？这种可以被下一个阶段接着处理的描述叫**中间表示**，常写成 IR。把一个意思宽泛的操作逐步改成后面能实施的操作，称为降低，常在源码中看到 lowering。接下来亲眼看同一列里的数目怎样增加、减少、又增加。

<a id="s16-2"></a>

## 16.2　去 Inductor 里找一条失踪的索引加

<a id="s16-2-1"></a>

### 16.2.1　沿着值找，还是沿着函数名找

假设收到一个缺陷单，要求检查 `index_add` 的低层实现。最自然的做法是在 lowering 文件里搜同名函数。这样查有一个前提，交给这一层的操作还叫同一个名字。先用 [程序](lab/program.py) 的 `direct` 做一次预测。它的图里应该有几次加法？

![图 16-6　三个输入各走一根线。中间交换了形参的排列，画线时把目的行号和消息表分别认清](figures/put.svg)

用 `torch.compile` 交给后端的 FX 图，只看见一次 `index_add`。这里 FX 记录张量、参数和对函数或方法的调用，暂时不用为行内的 37 个加法各设一个节点。继续往下看，Inductor 保存的第一份可读图已经变了。请在 [本轮记录](lab/README.md#data-inductor-json) 的 `cases.direct64` 下分别打开 `fx` 和 `programs`。

```python
from reference import load
r = load("work/first/inductor.json")["cases"]["direct64"]
assert "index_add" in r["fx"][0]["calls"][0]
p = r["programs"][0]
lines = [s for s in p["before"].splitlines() if "torch.ops." in s]
assert len(lines) == 1 and "index_put.default" in lines[0]
print(lines[0].strip())
```

读这行时拿笔圈住三个细节。装行号的参数现在放进了一个列表，因为通用写入可以同时指定多个轴。我们指定轴 0，只需列表中的第一项。末尾的真值表明要累加，只有这样两个 2 号目的地都能生效。接收写入的张量来自第一份参数，原张量的其他行依然有意义。

沿 [PyTorch 分解表中的入口与辅助函数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_decomp/decompositions.py#L2812-L2863) 查下去，维度先被规范化，随后检查索引长度和源轴长度。这里 `alpha` 为 1，跳过缩放。函数按是否原地来挑 `index_put` 的重载，指定累加。对当前例子，把它还原成小程序只需两行。

```python
from program import setup, direct, t
b,x,i = setup("direct64")[0]
y = t.ops.aten.index_put.default(b, [i], x, True)
assert t.equal(y, direct(b,x,i))
assert b.data_ptr() != y.data_ptr()
```

这只是对**通过入口检查**的那批输入成立的复原。通用高级索引允许的负编号等行为不能偷偷带回目的行号接口。想要给图编译器投稿时，说明改写的合法范围和写改写本身一样重要。

<a id="s16-2-2"></a>

### 16.2.2　同样的输出，第二个入口竟走另一条路

从 [图上逐节点处理的位置](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/graph.py#L1635-L1677) 跟到 [函数调用的分派](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/graph.py#L1259-L1312)，再翻到 [index_put 降低](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3903-L3913) 和 [实际写入的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3949-L4007)。观察记录中先后进了 `index_put`、`clone`、`index_put_impl_`。原程序只答应交付新表，这条实现选择先腾出目标再往上累加。此时还不知道一定会有一条独立运行的拷贝命令。

![图 16-7　故意换一种写法，迫使程序走进 scatter 的降低函数。标有问号的调用需要检查返回值](figures/detour.svg)

<details>
<summary>对照例题 · 在真实降低调用中找证据</summary>

| 条件 | 结果与判断 |
|---|---|
| 写法 index\_add | index\_put（3903） → clone（3148） → index\_put\_impl\_（3962）。 没有进入 scatter\_fallback。 |
| 写法 显式 scatter | scatter\_add（4195） → clone（3148） → scatter\_add\_（4200） → scatter\_reduce\_（4210） → scatter\_fallback（4144）。 退回判定返回 False。 |

</details>

蓝图中有一条重要的源码入口 [PT16，scatter_reduce_](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4195-L4242)。它看起来非常适合我们。可现在手里这份日志根本没进去。怎样验证探针没有漏报？造出一个保证每个元素都有目的行号的表达，让它真的去走那扇门。

```python
from program import setup, direct, t
b,x,i = setup("direct64")[0]
j = i[:,None].expand(-1,37)
assert j.shape == x.shape and j.stride() == (1,0)
assert j.untyped_storage().nbytes() == 1120
assert j.contiguous().untyped_storage().nbytes() == 41440
assert t.equal(b.scatter_add(0,j,x), direct(b,x,i))
```

`scatter_add` 从消息的每个位置读一个行号。[接口约束](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_add_.html) 让我们把索引也表达成两维。展开视图第 e 行第 j 列的偏移是 e × 1 + j × 0。最后一项永远为零，读第 36 列和读第 0 列去的是同一处。到这里并未发生 37 倍的索引分配。换成连续副本才会有 140 × 37 × 8 这么多字节。[expand 的步幅约定](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.expand.html) 还解释了为什么不该对这样的重叠视图做普通逐元素写。

现在看 [是否退回其他实现的判断](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L4144-L4194)。函数名中有 fallback，日志里也真的进去了。请再做一步。

```python
from reference import load
r = load("work/first/inductor.json")["cases"]
def calls(k,name):
    return [x for x in r[k]["paths"]
            if x[:2] == ["lowering.py",name]]
assert not calls("direct64","scatter_reduce_")
assert calls("broadcast64","scatter_reduce_")
assert calls("broadcast64","scatter_fallback")[-1][-1] is False
```

查了一遍能不能自己做，回答是可以继续。把这次询问判成已经回退，工程师接下来就会调查一条没有发生的外部调用。[采集脚本](lab/induct.py) 用 Python 的调用与返回事件截取所选函数，记录代码对象的首行。首行可能是装饰器，和函数定义差一行。编译过程中有模拟执行、分解和重访，进入辅助函数三次也不代表设备进行了三次更新。用它定位责任，再到下一层找成本。

<a id="s16-2-3"></a>

### 16.2.3　从输出地址回查四槽读取

再看 `slots64`。它先拼接零行，依次按槽中的消息号读取，再改成 [8,16,4,37]，先对四槽后对十六组求和。按 [index_select 的语义](https://docs.pytorch.org/docs/2.10/generated/torch.index_select.html)，独立执行这一步会产生新的结果。整段编译仍然会为这个 75776 B 的结果分配空间吗？

![图 16-8　左边按逻辑尺寸画，右边按包装函数中的分配画。长度的单位在偏移和分配之间会改变](figures/buffer.svg)

先找出读发生在哪里。保存的路径中有 [cat](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L1772-L1805)、[index 和间接取址](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L3830-L3893) 以及两次 [sum_](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/lowering.py#L6629-L6645)。接着找生成的包装函数。它负责检查参数，申请空间，安排生成函数或外部函数的调用，再返回引用。把里面的变量名抄在纸上，第一遍只圈新分配。

```python
from reference import load
z = load("work/first/inductor.json")["cases"]["slots64"]
p = z["programs"][0]
alloc = [s for n,s in p["lines"] if "empty_strided_cpu" in s]
assert len(alloc)==2 and "(141, 37)" in alloc[0]
assert "buf4 = buf3" in p["wrapper"]
assert "5180)" in p["wrapper"]
print(p["calls"])
```

第二遍画别名。`buf2` 的 141 行占 20868 B。`buf0` 从这里的第 0 个元素开始，覆盖前 140 行。`buf1` 从偏移 5180 开始，正好是第 141 行的起点。5180 是元素数，换成字节要乘四。`buf3` 另有 1184 B，`buf4` 沿用这一块。你在这里找不到单独安放全部槽值的那张表。

第三遍找谁能偷偷申请空间。包装函数列出的实际计算调用只有一个生成的 C++ 函数，没有外调一个独立的 `index_select`。再跟踪运行，新增量为 +20868、+1184、−20868 B。峰值 22052 B，返回时还剩 1184 B。两份证据相符，支持这次没有通过所观察的 CPU 张量分配器物化整张槽值表。它们没有测处理器寄存器、栈、缓存缺失或实际内存带宽。

![图 16-9　从零开始累加分配事件。把算术相同的两种实现放进同一个观察窗，找出何时两份存储同时存在](figures/live.svg)

<details>
<summary>对照例题 · 沿时间累加张量分配</summary>

| 条件 | 结果与判断 |
|---|---|
| 程序 slots64，取前几项 2 | 已读 2 / 3 项。存活量 0 → 20868 → 22052 B。 目前最高 22052 B，整窗最高 22052 B。 |
| 程序 direct64，取前几项 2 | 已读 1 / 1 项。存活量 0 → 1184 B。 目前最高 1184 B，整窗最高 1184 B。 |
| 程序 slots64，取前几项 12 | 已读 3 / 3 项。存活量 0 → 20868 → 22052 → 1184 B。 目前最高 22052 B，整窗最高 22052 B。 |

</details>

因此，对这条 CPU 路径提出“先消灭那 75776 B 的完整落地”，立项依据已经动摇。值得追的对象变成了那 141 行的拼接。还剩一个疑问，既然最后只有一个 C++ 函数，是不是所有工作都融合成同一趟循环了？

<a id="s16-3"></a>

## 16.3　拒绝融合后，为什么只进一次

<a id="s16-3-1"></a>

### 16.3.1　先在纸面上排错一次

把旧表拷到目标区，再让每条消息把自己的那一行加上去。两步都动同一块地址。熟悉偏置加激活融合的同学很容易提出，何必先完整走一遍表？在处理第 e 条消息时顺手拷第 e 行就好了。

先把八行缩回图 16-2 的四行。第 0 条消息写第 2 行，这时只拷了第 0 行。第 2 条消息又要写第 2 行，刚刚加上的数还可能被随后到来的初始化抹掉。若改成每条消息先复制目的行，就会在每次重复时重置累积值。即使为已碰到的行设个标记，第 1、3 行从没被触碰，仍然交不出去。

![图 16-10　把初始化夹在两次写入中间，读出第二次写以前目标上的值。另一条排法先让每个目标都取得初值](figures/precedence.svg)

问题在于**初始化按目标地址排队，贡献按消息编号排队**。相同形状、存在依赖、值得融合、可以共用一个逐元素循环，分别需要不同条件。若已经按目的行分组，可以换成每行先读一次旧值再做局部归约。它需要另一套遍历顺序，正是四槽实现尝试购买的东西。

从 [PT7，Scheduler 的构造](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L2757-L2790) 进去，先看 [依赖如何建立](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3051-L3105)。在 `programs[0].pre` 的实际记录中，`op0` 沿 296 个连续地址读旧值、写 `buf0`。`op1` 的写地址是 `c1 + 37*tmp0`，其中 `c1` 是列，`tmp0` 从数据里取出。编译时把 c0 看成某个消息编号，无法据此决定它要写哪一行。

```python
from reference import load
r = load("work/first/inductor.json")["cases"]["direct64"]
p = r["programs"][0]
assert "StarDep(name='buf0'" in p["pre"]
assert "buf1.mutations = ['buf0']" in p["pre"]
assert "37*tmp0" in p["pre"]
assert p["pre_groups"] == p["post_groups"] == ["op0","op1"]
```

这里的 `StarDep` 要求考虑整块缓冲区上的依赖。`buf1` 这个新名字记录更新过的版本，直连 `buf0` 的修改关系。若按名字收费，此刻就会多算一个结果表。`atomic_add` 则标记可冲突的累积写方式。要判断它在这台机器上怎样实现，还得看生成的程序。

<a id="s16-3-2"></a>

### 16.3.2　拒绝理由究竟说了多少

跟着 [多轮融合](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L3552-L3592) 进 [一轮处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L4085-L4121)，再到 [候选对的检查](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/scheduler.py#L4942-L5000)。有时对同一对多次尝试。先从日志里找出节点名，再读最后的理由。

```python
from reference import load
r = load("work/first/inductor.json")["cases"]["direct64"]
reasons = [s[6] for s in r["paths"] if s[:2] ==
           ["scheduler.py","__call__"] and s[4:6] == ["op0","op1"]]
assert "no shared data" in reasons
print(reasons)
```

“没有共享数据”令人困惑。两步明明共用一块输出。翻到 [决策代码的这一分支](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/choices.py#L519-L548)，可以看到它在判断能否认可一份共享带来的收益。**有先后要求**，并不自动给出**两个循环能对齐并复用的数据**。本次记录命中的是启发式拒绝，源码也把它与正确性条件分开。上一段的错误排法说明不能随便合并，不能倒过来断言编译器做了同一份反例推导。

![图 16-11　沿上排数调度单元，沿下排数外部入口。中间的框只负责把已有工作装进同一段生成代码](figures/group.svg)

继续看 CPU 后端 [接纳调度节点](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5281-L5314)、[生成一组代码并交给包装器](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5451-L5477) 和 [组内代码生成](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/codegen/cpp.py#L5495-L5538)。不同调度单元仍有机会一起输出为一个函数。这样可以少过一次调用边界，函数内部照样能把第一趟彻底走完，再做第二趟。

<a id="s16-3-3"></a>

### 16.3.3　顺着花括号和地址把函数拆开

在 `kernels[0]` 中找 `for(`。第一个从 0 走到 296，步长 8，刚好 37 组。第二个从 0 走到 140，步长 1。第三个缩进在第二个里，从 0 走到 37，步长 8。把最后一次起点写成 32，就明白为什么末段的加载和写回只取 5 个数。复制和累加仍然有两趟，源代码写了三个循环头。

```python
from reference import load
r = load("work/first/inductor.json")["cases"]["direct64"]
p = r["programs"][0]
assert p["loops"] == [3] and len(p["calls"]) == 1
assert "37L*" in p["kernels"][0] and "5L" in p["kernels"][0]
entered = [k for k,parent in r["executions"] if "cpp_fused_" in k]
assert len(entered)==1 and p["calls"][0][1] in entered[0]
```

这里看到的最后一段是读取目标、向量加、再写回的表达。记录用单线程跑 CPU。IR 的累积写标签不足以得出机器发了 5180 条硬件原子指令这样的结论。真要回答机器指令问题还要拿二进制、线程安排和相应硬件计数器。只为决定是否减少函数调用，当前证据已经够用。[Inductor 的 CPU 调试教程](https://docs.pytorch.org/tutorials/intermediate/inductor_debug_cpu.html) 也给出了从可读图到融合前后调度和输出代码的查阅方法。

![图 16-12　同一个入口数可以对应不同的循环、临时空间和反向开销。最右一列只数生成函数在测量窗中的进入事件](figures/ledger.svg)

<details>
<summary>对照例题 · 对齐同一份程序的四层记录</summary>

| 条件 | 结果与判断 |
|---|---|
| 前端入口 direct64 | FX 图 1 份，内部 1 项调用。 inference 顶层调度 2 → 2，循环头 3。 C++ 函数实入 1 次。 |
| 前端入口 slots64 | FX 图 1 份，内部 7 项调用。 inference 顶层调度 5 → 5，循环头 6。 C++ 函数实入 1 次。 |

</details>

<a id="s16-3-4"></a>

### 16.3.4　用第二份标本试一下这个解释

换成十六步递推。前端交来一张图，内部 64 次调用，分别来自每步的移位、减、乘和加。融合前后顶层调度单元从 11 减到 6。阅读嵌套的调度文本时，已在融合组下列出的子节点不能再和顶层相加。最后又只剩一个生成函数，里面 13 个循环头。开启轨迹输出，顶层变成 23 到 7，运行还是一次进入。

但是两次的存储寿命已经不同。末态版测得六笔 2048 B 的正增量在释放前相遇，峰值 12288 B。留下轨迹时测到 32768 B 和 2048 B，合计 34816 B。若以为只是给原先峰值外加一份轨迹，会预测 45056 B，多出 10240 B。查看包装函数，会发现现在能让中间结果直接占用交付轨迹中的位置。接口变动改变了原有存储安排。

训练要再翻一页。`objective` 只给 Dynamo 一张前端图，编译记录按顺序留下 forward 和 backward 两份程序。前者交出损失和两份原始输入，后者的顶层调度从 38 到 28，生成函数里有 48 个循环头。两份程序在一次前反向窗中各进入一次。第 7 章讨论过反向要从前向拿回什么，现在可以用它来问，少保存中间帧的代价，在哪一段计算里重新出现？

请把这里的区分带去下一站。一个调用里面能装多趟循环，一处循环体也能运行多次。后面会见到一个更隐蔽的情况，源程序连循环都没写，优化后的可执行表示却要走 140 轮。

<a id="s16-4"></a>

## 16.4　沿 JAX 和 XLA 拆开白板上的四项

<a id="s16-4-1"></a>

### 16.4.1　第一次把四份记录摊在一张桌上

如果把一个 JAX 函数交给你，你最先想看哪张图？取决于要追究的决定。主机在追踪时已经把循环写成十六段，就该先找产生那十六段的地方。追踪时完整保留下来的循环，也可能在后面的执行表示里改变。本节做一次逐站交接，读者用 [单设备原件](lab/README.md#data-j1-json) 和 [聚合原件](lab/README.md#data-jsparse-json) 就能跟完。

![图 16-13　沿着同一个输入分别抓取追踪、降低、编译和执行的产物。位置一换，适合追问的问题就变了](figures/stages.svg)

[JAX 的分阶段接口](https://docs.jax.dev/en/latest/aot.html) 能在执行前把几处表示取出来。先用 `make_jaxpr` 追踪给定规格下的函数。JAXPR 把“谁用哪些参数产生哪个值”写成一条条方程，方程右边可以再带一个子程序。所以顶层只有一条方程，有时也能概括全部时间步。

接着用 `jit` 的 `lower` 拿到降低结果。[StableHLO](https://openxla.org/stablehlo/spec) 用有明确定义的操作表达计算，适合核查轴、区域和操作的语义。本实验另取 `compiler_ir('hlo')`，留作可见的编译前 HLO 快照。调用 [compile](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/stages.py#L635-L669) 后，再向可执行对象读回优化后的 HLO 文本，检查融合、分片和循环去了哪里。它们都是观察口，既不覆盖所有内部中间步骤，也不是处理器指令反汇编。

```python
from reference import load
r = load("work/first/jsparse.json")["runs"]["direct32"]
assert r["ops"][-1] == "scatter-add"
assert "stablehlo.scatter" in r["stable"]
assert "scatter(" in r["before"]
assert "while(" in r["after"]
print(r["trace"]["count"])
```

最后一站要让已经编好的对象真的执行。我们给 CPU 后端开启 XProf 的操作标记，预跑完成后在具名范围里再调一次，等结果全部就绪才关窗。[采集程序](lab/xla.py) 留出带 `hlo_op` 属性的完整事件，去掉配对的 `end: ` 标记，另记外层的执行入口。若换一份构建，根本没有这些标记，就要报告观测缺失。不能填零。

<a id="s16-4-2"></a>

### 16.4.2　一个只叫 call 的事件

在 JAX 里，`base.at[idx].add(x)` 把消息送到相应行。对重复编号，[接口](https://docs.jax.dev/en/latest/_autosummary/jax.Array.at.html) 要保留各次更新。我们的原始索引碰巧有序，但程序也要支持下一次乱序，不能把“已排序”或“没有冲突”当作承诺交给编译器。检查 [索引更新的实现](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/ops/scatter.py#L45-L138) 和保存的 `stable`，可以找到索引准备、更新轴以及处理冲突时使用的相加区域。

为什么 int32 版本的顶层方程在 scatter 前还有比较、加法和选择？这个通用索引入口能处理负数，记录中留着对负编号加上轴长的准备。我们自己查过范围，编译器未必知道。为防 int64 这个对照悄悄变成 int32，稀疏试验单独起进程打开 JAX 的 64 位支持，再核实设备数组和可见 IR 中各参数的类型。消息和旧表始终为 FP32。int64 版本入口的后续索引准备里确实出现了转换。

![图 16-14　四个名字里两个都叫 copy。读完形状再给它们标字节，最后沿 call 的目标进入循环](figures/four.svg)

<details>
<summary>对照例题 · 展开同一个观察窗口</summary>

| 条件 | 结果与判断 |
|---|---|
| 稀疏程序 direct32 | 具名事件 add\_select\_fusion，call，copy.8，copy.9。 优化后含 1 处 while，临时空间报告 864 B。 |
| 稀疏程序 direct64 | 具名事件 call，copy.8，copy.9，select\_convert\_fusion。 优化后含 1 处 while，临时空间报告 864 B。 |

</details>

现在读 int32 的四项。`add_select_fusion` 处理索引，`copy.8` 复制 [8,37] 的 FP32 数据，`copy.9` 复制一个 int32 标量，最后一个就叫 `call`。若按名字认定两个拷贝一样重，已经把相差 296 倍的逻辑尺寸抹平了。若把最后一项当成一次普通加法，漏掉的更大。

```python
from reference import load
r = load("work/first/jsparse.json")["runs"]["direct32"]
assert sum(r["trace"]["count"].values()) == 4
assert "to_apply=%while_computation" in r["after"]
assert '"known_trip_count":{"n":"140"}' in r["while_post"][0]
assert "dynamic-update-slice(" in r["after"]
```

沿 `to_apply` 找到被调的计算，循环状态包含计数器、输出表、目的行号和重解释过形状的消息。已知轮数 140，正好可以逐条取出目的行、更新一行，再带着新表继续。静态表示说明它用什么方式表达这些更新。这里的事件粒度只暴露了调用边界，没有给我们 140 个可以逐条计时的窗口。

同一份标本的四槽写法在这层只出现三个具名事件。查编译对象的临时空间报告，却从 864 B 变成了 75776 B。这个数和槽值表恰好一样大，已经足以提示要查缓冲区分配。只凭相等还不能确定整块分给了哪个值。若接下来要动 XLA 的内存安排，就去关联 buffer assignment 里的分配、偏移和使用时间，别把上一节 Inductor 的实测当成这一列的答案。

<a id="s16-4-3"></a>

### 16.4.3　换成源码里真的有循环的程序

看 [scan 的约定](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)。一次迭代收进旧状态和这一拍的输入，交回新状态和一个可以收集的值。此例没有随步变化的外部输入，`xs=None`，长度明确指定为 16。若只要末态，第二个返回值写 `None`。这里的新旧状态都必须保持 [8,64] 和 FP32。若把逐步变长的历史拼进状态，就破坏了这个约束。

```python
from reference import load
s = load("work/first/j1.json")["runs"]
a,b,c = [s["batch_"+k] for k in ("unroll","scan","four")]
assert [len(x["ops"]) for x in (a,b,c)] == [64,1,1]
assert [x["stable"].count("stablehlo.while") for x in (a,b,c)] == [0,1,1]
assert [x["memory"]["temp"] for x in (a,b,c)] == [30720,2116,8260]
```

![图 16-15　沿横向看静态保存几份步体，向下看外圈要走几轮。三种做法的有效更新次数都是十六](figures/scan.svg)

Python 固定循环在追踪时写出十六段。普通 scan 只保留一份体，外圈十六轮。`unroll=4` 也只有一条顶层 scan，外圈里连做四步，再回到判断处，总共四轮。看 [注册到降低流程的位置](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L1294-L1299)，顺到 [拆分轮数与体内展开](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L440-L505)。若长度换成 18，先做四个完整组还剩两步，代码还得处理余数。选择可整除的 16 是为了一开始就能看清两层循环的责任。

为什么需要折中？展开让编译器同时看到更多相邻计算，也扩大了要处理的程序。收进循环允许重复使用同一段表示，同时保留循环边界。实际单设备三个版本在同样的事件筛选规则下分别有 16、51、27 个具名操作事件，外层执行入口都是 1 次。只根据程序文本紧凑与否猜时间，两头都有猜错的机会。

<a id="s16-4-4"></a>

### 16.4.4　循环携带量比用户签名多了什么

普通 scan 的 StableHLO 循环头写着三项。用户认为状态只有一张场，另两项是标量 a 和循环计数器。a 每轮原样交下去，不能因它出现在循环头就断言每轮都从主机重传。在轨迹版里多出形状 [16,8,64] 的第四项。现在每轮除了更新当前场，还要把这一帧写入指定位置。

![图 16-16　逐一对齐循环头与最终输出。轨迹、当前状态、参数和计数器的去留各有原因](figures/carried.svg)

<details>
<summary>对照例题 · 切换单设备交付条件</summary>

| 条件 | 结果与判断 |
|---|---|
| 步体 普通 scan | 顶层方程 1，StableHLO 中 while 1 处。 输出 2048 B，临时 2116 B。 |
| 步体 完全展开 | 顶层方程 64，StableHLO 中 while 0 处。 输出 2048 B，临时 30720 B。 |

</details>

实测单设备 `memory_analysis` 的输出从 2048 B 变成 34832 B，增加 32784 B。额外轨迹数据只有 32768 B，多出的 16 B 与两个地址大小的元组描述开销相容。没有分配明细就先把它记录为报告与数值负载之差。另一个字段 temp 从 2116 到 2180 B，变化不大。若只看 temp，会漏记交付物本身变大这件事。

[可执行对象给出的内存分析](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/stages.py#L451-L479) 用于解释这份编译计划。[JAX 的内存说明](https://docs.jax.dev/en/latest/201/memory-spaces.html) 给出参数、输出、临时空间与别名的常用合计法。它和上一节在运行窗中逐次累加张量分配的口径不同。对整个作业的常驻值、其他请求、进程峰值仍要另外测量。

还剩一道与分布式直接相关的问题。假如把 2048 B 平均分给四个执行者，每人只负责 512 B。能否让每人各自在一个这样的循环里独立跑完？先在图上给第 0 个格点找一次左邻，再翻页。

<a id="s16-5"></a>

## 16.5　让四个执行者指出自己的左邻

<a id="s16-5-1"></a>

### 16.5.1　两种都很均匀的切法

把一张 8 × 64 的场画在纸上，准备沿某个轴等分成四份。按批切，0 号持有第 0、1 行的全部 64 列。按空间切，0 号持有所有 8 行的前 16 列。每份都是 128 个 FP32。若只拿一个按容量均衡的分配器，两种方案都能得满分。

![图 16-17　给每块涂上负责人的颜色。先在两张图上各找第 0 行第 0 列，再往左跨一格](figures/seams.svg)

<details>
<summary>对照例题 · 沿格点追查跨片读取</summary>

| 条件 | 结果与判断 |
|---|---|
| 列号 0，改为按批切 关 | 第 0 行第 0 列读第 63 列。分片 0 从分片 3 取数，跨片读取。 |
| 列号 63，改为按批切 关 | 第 0 行第 63 列读第 62 列。分片 3 从分片 3 取数，本地具备。 |
| 列号 0，改为按批切 开 | 第 0 行第 0 列读第 63 列。分片 0 从分片 0 取数，本地具备。 |

</details>

周期边界把第 0 列的左邻接回第 63 列。第一张图里它仍归 0 号。第二张图里它归 3 号。现在沿第二张图再走一圈，切口还在 15 到 16、31 到 32、47 到 48。每道切口每步有八个数必须从一侧送到另一侧，除非接收者用别的办法事先拿到它们或自己算出来。

JAX 用 [NamedSharding](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/named_sharding.py#L77-L138) 把命名设备网格与 [PartitionSpec](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/partition_spec.py#L46-L77) 结合。这里网格只有一条名为 d 的轴。`P('d',None)` 把数据第 0 维分给它，末维保留。`P(None,'d')` 恰好相反。标量 a 没有对应的数据轴，用 `P()` 复制。若还交付轨迹，最左端多了时间维，要把原来的切法向右移一位。写错之后程序可能在输出前多做一次重排。

先拿 [四设备记录](lab/README.md#data-j4-json) 检查实际收到的切片。我们在 JAX 启动前用 XLA 配置把同一主机暴露成四个逻辑 CPU 设备。它允许观察分区变换及其执行，并未给这台机器装上四块相互独立的加速卡。

```python
from reference import load
s = load("work/first/j4.json")["runs"]
for name,shape in [("batch_scan",[2,64]),("space_scan",[8,16])]:
    r = s[name]
    assert [v["shape"] for v in r["inputs"][0]["shards"]] == [shape]*4
    assert r["memory"]["argument"] == 512 + 4
    assert r["memory"]["output"] == 512
```

参数栏是每个分片 512 B 加标量 4 B。把 516 乘四得到 2064 B，比单份全局逻辑输入的 2052 B 多 12 B。多的是三份 a。若整个程序只复制标量，影响很小。把同一个判断搬到静态网格、谱权重或模型参数上，复制策略就可能决定能否放下。

<a id="s16-5-2"></a>

### 16.5.2　通信在哪一步进入了程序

![图 16-18　沿一根通道读出交接方向、每人给出的形状和传递轮数。不要为了画成双向，把返回方向也收费](figures/permute.svg)

两个 scan 在编译前可见的 HLO 中都找不到集合通信。以全局场为单位看，移位可以写成切片和拼接。交给分片执行后，按批那份仍找不到集合操作。按空间那份在循环体中出现了 `collective-permute`。沿目标编号读它的源目标对，0 给 1，1 给 2，2 给 3，3 给 0。输入是 `f32[8,1]`，恰好是每份的最右一列。

按 [XLA 的操作语义](https://openxla.org/xla/operation_semantics) 解释这条指令时，需要知道谁发给谁。这里每个执行者贡献 8 × 4 = 32 B，四人一轮合计 128 B。十六轮共有 2048 B 的逻辑发送负载。也可以从接收端数得同一份数据。把两边相加再说传了 4096 B，已经换成了端点读写量的口径。协议头、物理跳数、同机共享方式一项也还不知道。

```python
from reference import load
r = load("work/first/j4.json")["runs"]["space_scan"]
assert not r["pre_comm"] and len(r["post_comm"]) == 1
op = r["post_comm"][0]
assert "f32[8,1]" in op and "{3,0}" in op
assert len(r["trace"]["comm"]) == 64
assert r["trace"]["rendezvous"] == 16
```

最后两行来自实际执行窗。观察到 64 个局部置换事件，以及 16 次名为 `ExecuteRendezvousCallback` 的会合回调。按四人每轮各参与一次来推，两个数吻合。回调是这份 CPU 运行时里的旁证。它不保证每种模型的每种通信都能靠同一个回调计数。

<a id="s16-5-3"></a>

### 16.5.3　把循环体抄十六份能省多少次见面

![图 16-19　分别数静态出现、四人局部事件和会合回调。先遮住最后两列，按每步数据来源预测一次](figures/meet.svg)

<details>
<summary>对照例题 · 静态位置与实际参与次数</summary>

| 条件 | 结果与判断 |
|---|---|
| 展开 scan，按批 关 | 编译前 0 处，优化后 1 处。 局部通信 64 项，回调 16 次。 |
| 展开 four，按批 关 | 编译前 0 处，优化后 4 处。 局部通信 64 项，回调 16 次。 |
| 展开 scan，按批 开 | 编译前 0 处，优化后 0 处。 局部通信 0 项，回调 0 次。 |

</details>

这一次只改步体展开度。按空间分的程序，普通 scan 的优化后文本有一处置换，四步展开有四处，完全展开有十六处。局部事件分别是多少？

```python
from reference import load
z = load("work/first/j4.json")["runs"]
def count(axis,form):
    r = z[axis+"_"+form]
    return len(r["post_comm"]),len(r["trace"]["comm"]),r["trace"]["rendezvous"]
forms = ["scan","four","unroll"]
assert [count("space",k) for k in forms] == [(1,64,16),(4,64,16),(16,64,16)]
assert all(count("batch",k) == (0,0,0) for k in forms)
```

上一拍的右边界更新过，下一拍的左邻才能拿到这一版。只把循环展开，边界没有变宽，也没有让某人多算邻居的格子。要减少会合，就得改变这项依赖的满足方式。例如提前给每段多带左侧四列，第一步连同相邻的三个格点一起算，第二步多算两个，第三步多算一个，到第四步仍能给出本段完整结果。

这份新方案每组四步每行多算 3 + 2 + 1 = 6 个点。本段原有 16 × 4 = 64 次点更新，多约 9.4%。按四次一列和一次四列计算，理想发送的数目相同，可能节约的是三次启动与等待。若单步还要做全局归一，或者边界强迫项逐步由外部提供，四列可能根本不足以让四步独立完成。这是新的候选设计，随书实验只执行了改变展开度的对照。

<a id="s16-5-4"></a>

### 16.5.4　为什么按批切到了训练也会通信

![图 16-20　按批可消去相邻格点的跨片读取。把所有批的损失与系数梯度合成标量，又把四个人联系起来](figures/adjoint.svg)

<details>
<summary>对照例题 · 换成训练会多出哪一类通信</summary>

| 条件 | 结果与判断 |
|---|---|
| 切分 按批，求两份导数 关 | 局部置换 0，局部归约 0，共 0 项。 实际回调 0 次。 |
| 切分 按空间，求两份导数 关 | 局部置换 64，局部归约 0，共 64 项。 实际回调 16 次。 |
| 切分 按批，求两份导数 开 | 局部置换 0，局部归约 68，共 68 项。 实际回调 17 次。 |

</details>

请把验收单从末态改到损失、初值导数和共享系数导数。局部样本可以独立跑完，但每个执行者只知道一部分平方和。各人也只知道本地那部分样本对共享 a 的影响。全局标量需要合并。一次大家都交出局部值、再各自拿到归约结果的操作称为 all-reduce。

看 `batch_gradient`。优化后两处 all-reduce，采到一次四人参与和十六次四人参与，合计 4 + 64 = 68 个局部事件。前向合并一次，另一处留在反向循环里。梯度在数学上能汇成一个数，不保证当前程序在循环退出后才合并。若 a 改成每行独立参数，这个合并条件便会改变。

`space_gradient` 更能检验读图能力。五处静态通信里，两处置换各出现 64 个局部事件，两处循环中的归约各 64 个，循环外还剩 4 个，合计 260。反向的一处置换只列了三对反向邻居，另见一项 [8,1] 的归约。不能把前向四对简单翻转后乘二。先读 [scan 转置实现](https://github.com/jax-ml/jax/blob/c8032a9904eeb2410995425f817929f507fe22d5/jax/_src/lax/control_flow/loops.py#L753-L813) 搞清哪些量要逆序传递，再去看分区完成后的实际目标对。

现在可以答复第二位同事了。如果批量足够，算单个样本的末态，先试按批分任务。若一份样本本身已超出一张卡，就把空间切口、每轮等待及可接受的冗余计算带去做真机试验。若要训练，再单独检查反向的标量合并能否晚一些做。四个逻辑设备证明了当前编译在什么地方插入操作，跨卡是否由启动时间主导仍需真实链路的时间线。

<a id="s16-6"></a>

## 16.6　回到昇腾，找出是谁写下了十五项

<a id="s16-6-1"></a>

### 16.6.1　先给断点选对文件

手上是一段能以 PyTorch eager 执行的代码。切到 `torch.compile` 并选用 TorchAir 后端以后，开始出现 GE 的图。TorchAir 在这里承担把框架中的程序转换并接入昇腾编译执行流程的工作。GE 是图引擎，接到的图还要经历构建与执行。若要改一个算子进图的方式，先确认正在运行哪个 Python 文件。

![图 16-21　源码有两个入口，只有经过本机内容核对的一支能直接拿来解释本次调用。拿文件内容核实断点](figures/revision.svg)

蓝图留了独立仓库的两枚路标，[TA2 后端入口](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/npu_fx_compiler.py#L896-L908) 和 [TA1 索引加转换](https://github.com/Ascend/torchair/blob/e1118e8b0fc1b95190ab53b732c0872989550e20/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L31-L61)。本轮工作环境用 PyTorch 2.10.0+cpu 配合 torch_npu 2.10.0.post7。后缀描述基础包的构建，不妨碍另装扩展注册设备。本次实际执行的卡报告为 Ascend950DT_9582。

[接入程序](lab/ge.py) 先加载 torch_npu，再从该包的 dynamo 目录加载配套 TorchAir。抓取实际导入模块的 `__file__`，逐文件算 SHA-256。五个关键文件可与 GitCode 上提交 `05552ce1` 中的同名文件逐字节对应。这个检查只覆盖记录下来的文件。安装包自己的扩展提交号是 `3363ea59`，不能把它填到另一个仓库的地址栏。

打开匹配的 [get_npu_backend](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1039-L1058) 和 [编译图入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L667-L728)。分别在收到 Dynamo 图、收到交给转换的图和首次进入图编译时保存一份记录。使用 `fullgraph=True` 限制 Dynamo 在这次捕获中间断开，`dynamic=False` 做固定形状试验。它没有要求 GE 把整个图变成一次设备任务。

```python
from reference import load
z = load("work/first/ge.json")
r = z["cases"]["direct64"]
assert z["files"]["torchair.npu_fx_compiler"].startswith("017d8a4a")
assert r["order"] == ["dynamo","convert","compile","returned","returned"]
print(r["dynamo"]["calls"], r["stages"][0]["entry"]["calls"])
```

两次返回是有意安排的。第二次只更换目的行的顺序，输入形状仍旧相同，消息值按原位置提供，因而改变了消息和目的地的配对。重新算参考答案，再检查结果。这里观察到一次提交可以处理两次不同的值。若把这两次当作两份新图，就会误诊编译缓存。

<a id="s16-6-2"></a>

### 16.6.2　解释一张图，为什么要同时维护两套值

先在 [FX Interpreter.run_node](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/interpreter.py#L277-L306) 停一下。每次处理一个节点，就从已有的环境中 [取回它引用的参数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/fx/interpreter.py#L469-L494)，再按节点种类转给相应处理方法。普通解释执行拿到具体张量就能算出下一个具体张量。眼下要建图，不能要求每到一个节点都先把全部数据算一遍。

![图 16-22　沿两行各走一遍。上面回答结果应当长什么样，下面回答谁的第几个输出会喂给下一项](figures/pack.svg)

看 [TorchAir 对解释器的扩展](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L139-L178) 与 [参数解包、模拟和重新配对](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L180-L269)。占位输入建立 `ValuePack`。其中一侧保存元信息，可以借助 FakeTensor 在不执行真实数据计算的情况下推断形状、类型等。另一侧保存建图时的值，可以表示某个 GE 节点的某个输出。后续节点从同一份参数里分别取出两侧。

现在给索引加配置断点。输入的第一个值指向 `arg0_1:0`，接着是轴 0，然后是 `arg1_1:0` 和 `arg2_1:0`。冒号后的 0 指生产节点的第一个输出。此处的 `arg1_1` 是索引，`arg2_1` 才是消息。模拟的输出是 [8,37]、FP32、步幅 (37,1)。用这个输出规格，你能推断更新结果需要几行，却推断不出哪些行有冲突。

```python
from reference import load
r = load("work/first/ge.json")["cases"]["direct64"]
v, = r["stages"][0]["visits"]
assert v["target"] == "aten.index_add.default"
assert v["inputs"] == ["arg0_1:0","0","arg1_1:0","arg2_1:0"]
assert v["meta"]["shape"] == [8,37]
assert v["meta"]["stride"] == [37,1]
```

顺着 [parse_node 和内部转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1697-L1771) 看，目标是精确的 ATen 重载。找出这个重载绑定的 converter，依据它是否需要输出元数据来调用，再把 GE 输出与模拟输出交还解释器。沿 [注册包装器](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L478-L549) 可以回到具体的转换函数。这条索引加到这里仍叫 `aten.index_add.default`。现在若照搬 Inductor 里 `index_put` 的断点，会等不到它。

<a id="s16-6-3"></a>

### 16.6.3　自己搭一次 BroadcastTo 的第二个参数

![图 16-23　把 140 和 37 分别从两个来源拉到 Pack。Cast 只动其中一条数据边，另一条边上的 Shape 仍可读原索引](figures/shape.svg)

打开匹配文件中的 [index_add.default 转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L13-L62)。暂时遮住末尾三行。问题是怎样从底表 [8,37]、索引 [140] 和更新轴 0 得到消息应该具有的尺寸。

先读索引和旧表的 Shape。通过 Gather 从索引形状取第 0 个值，得到 140。更新轴以外沿用底表尺寸，再从旧表形状取第 1 个值，得到 37。用 Pack 合成 [140,37]。这一路的 Gather 读的是形状向量，和四槽版本取大批消息的 GatherV2 要分开。然后让消息按目标形状 BroadcastTo。

消息本来就是 [140,37]。为什么还在？转换器表达了一般情况下需要满足的形状关系。它生成一个能覆盖这次输入的图，后面有没有根据已知尺寸删掉多余动作，要继续查。索引是 int64 时，另一路请求转为 int32 再进入更新。这里的窄化来自当前转换实现，不宜当作全平台所有索引算子的规则。

最后三行揭晓的是存储问题。转换先让 `TensorMove` 读旧表，再把新值当成 `InplaceIndexAdd` 的可写底表。内部的更新操作允许改自己的目标，外面依然能拿到没有被改过的输入。若擅自把这一根线接回原表，图 16-2 中那条旁路就会读到被改写的数据。

<a id="s16-6-4"></a>

### 16.6.4　把十五项逐个认领

![图 16-24　按用途把提交图分组，框内小数是 GE 节点个数。把索引宽度切换一次，检查哪一组发生变化](figures/fifteen.svg)

<details>
<summary>对照例题 · 把提交和构建接起来</summary>

| 条件 | 结果与判断 |
|---|---|
| 程序 direct32 | 提交 15 → Build 9 → 设备任务 3。 BroadcastTo，TensorMove，InplaceIndexAdd |
| 程序 direct64 | 提交 16 → Build 10 → 设备任务 4。 BroadcastTo，TensorMove，Cast，InplaceIndexAdd |

</details>

现在重建 int32 那张图。三份 Data，三个 Const，两个 Shape，两个 Gather，一个 Pack，一个 BroadcastTo，一个 TensorMove，一个 InplaceIndexAdd 和一个 NetOutput。合计 15。换成 int64，在行号通路上多出一个 Cast，合计 16。这里只算向 `GeConcreteGraph.compile` 交接时看到的节点。用 [无运行时优化入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1227-L1266) 前后两份快照，可以把早期改写与接下来 GE 构建中的改变分开。

```python
from reference import load
z = load("work/first/ge.json")["cases"]
for key,n in (("direct32",15),("direct64",16)):
    s, = z[key]["stages"]
    assert [len(s[k]) for k in ("before","after","submitted")] == [n]*3
    assert len(s["visits"][0]["new"]) == n-4
    assert s["submitted"][-1][1] == "NetOutput"
```

至此白板上的两个数字都有了出处。15 包括用来交接外部参数和输出的条目，4 包括藏着循环的具名事件。把它们相减得不到可删的工作。那同一条昇腾路径上的 16 变 15，总能告诉我们一点有用的事吧？答案取决于那一项在后面还活多久。

<a id="s16-7"></a>

## 16.7　哪些节点走到了设备

<a id="s16-7-1"></a>

### 16.7.1　把转换图、构建图和任务分三次取

到 `compile` 入口就停止跟踪，手里只有提交单。[图对象执行入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1140-L1196) 与 [编译入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1304-L1355) 之后还有 GE 的工作。本次用 [DUMP_GE_GRAPH](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0011.html) 选取文本格式，用 [DUMP_GRAPH_LEVEL](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0012.html) 选择包含 PreRunBegin 与 Build 的阶段。文档是 8.5.0 的变量参考，本机工具包为 9.2.1。实际收到哪些阶段按本机产生的文件核对。

![图 16-25　三次测量各自从相同工作出发。上下两排用名称、边和形状连接，横向的阶段才来自同一次构建](figures/build.svg)

[构建采集程序](lab/build.py) 在一次新的进程中同时保存 Python 提交清单、GE 的 GraphPreRunBegin、PreRunAfterOptimizeGraphBeforeBuild、Build 和 PreRunAfterBuild。第一道核验比较提交清单与最早快照里有序的节点名及类型。第二道核验是同一任务在几个阶段的图名一致。遇到优化生成的常量名，不靠进程号猜它的含义，顺着下游消费者的输入去认。

另一进程专收设备事件。每个用例预跑，确认数值，另开活动记录。在 `ch16/用例名` 的范围内调用一次并同步。按设备任务起止时刻落入的唯一窗口关联，再用任务名和起始时刻查时间线中的类型、模型号等。图构建、带分析的调用、最后不带分析的计时分开做，避免把导出文本的时间算作归约速度。跨进程只能按标本、图结构和形状交叉核对，不能声称拿到了同一条指令的全程时间戳。

```python
from reference import load
b = load("work/first/build.json")
e = load("work/first/events.json")
def chain(k):
    r = b[k]
    return (len(r["GraphPreRunBegin"]["ops"]), len(r["Build"]["ops"]),
            sum(x["case"] == k for x in e["tasks"]))
assert chain("direct32") == (15,9,3)
assert chain("direct64") == (16,10,4)
assert chain("slots64") == (19,13,5)
```

从 [Build 的边表](lab/README.md#data-build-json) 还可以继续数。int32 直接路线那九项中，三项 Data、两项 Const、一项输出，剩下三项计算。两次 Shape、两次 Gather 和 Pack 的链已经不在，广播的目标从常量取得。[实际设备明细](lab/README.md#data-events-json) 能找到 BroadcastTo、TensorMove、InplaceIndexAdd。现在才有把握说，本次形状计算没有作为五项独立设备任务留下来。

<a id="s16-7-2"></a>

### 16.7.2　不要删错那个 Cast

给出一个现场常见的建议，所有 int64 索引都提早转成 int32，可以保证每个图少一项 Cast。请在看答案前，把这个猜想用在直接、零底和四槽三种程序上。

![图 16-26　沿 Cast 输入向上找，直到找到外部 Data 或内部 Const。再往下找谁使用了转换结果](figures/cast.svg)

<details>
<summary>对照例题 · 查出每次转换读谁</summary>

| 条件 | 结果与判断 |
|---|---|
| 程序 zero64 | 提交时 Cast 读 Const:0，Cast\_1 读 arg1\_1:0。 构建后 Cast\_1 读 arg1\_1:0。 |
| 程序 direct32 | 提交时 无。 构建后 无。 |

</details>

直接版只有一个 Cast。Build 中它读 `arg1_1`，设备明细说输入是 [140] 的 INT64，后续 InplaceIndexAdd 的第二个输入是 INT32。对照本来就给 int32 的版本，三个其他任务仍在，转换消失。猜想在这里成立。

零底 int64 版提交时有两个。一个把常量交给 Fill，另一个叫 `Cast_1`，读行号。构建后零表来自常量，留下的是 `Cast_1`。int32 版提交时依然看到一个 Cast，进入明细时已经没有。若只在提交图里搜字符串，可能会把正常的常量处理报给索引组。

四槽 int64 版提交时也有一个 Cast。它读的是补出的全零行所需的常量。[这里的 index_select 转换](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_select.py#L4-L15) 把轴参数准备好后，将索引直接交给 GatherV2。实测 GatherV2 收到的第二项仍是 INT64。换成 int32，四槽两条路的设备明细都为五项。

```python
from reference import load
z = load("work/first/ge.json")["cases"]
def sources(k):
    ops = z[k]["stages"][0]["submitted"]
    return [xs[0] for name,kind,xs in ops if kind == "Cast"]
assert sources("direct64") == ["arg1_1:0"]
assert sources("zero64") == ["Const:0","arg1_1:0"]
assert sources("slots64") == sources("slots32") == ["Const:0"]
```

这也是为何判断支持情况要看精确的操作、输入角色和版本。对一个转换器中某条边做的修补，无权改动使用同一张表的所有读者。

<a id="s16-7-3"></a>

### 16.7.3　同样一个广播，搬的会是什么

![图 16-27　先看左边的类型和形状再看右边的名字。直接路径中广播的对象与显式 scatter 中的索引不是一件东西](figures/bcasts.svg)

<details>
<summary>对照例题 · 跟一项广播到任务行</summary>

| 条件 | 结果与判断 |
|---|---|
| 显式 scatter 关 | 类型 FLOAT;INT32，输入 "140,37;2"，输出 "140,37"。 逻辑输出 20720 B。 |
| 显式 scatter 开 | 类型 INT64;INT64，输入 "140,1;2"，输出 "140,37"。 逻辑输出 41440 B。 |

</details>

直接版进 BroadcastTo 的是 [140,37] 的浮点消息，出来也是 [140,37]。逻辑输出 20720 B。改成第 16.2 节的 `scatter_add`，明细变成 BroadcastTo 和 ScatterElements 两项。看似少了一半，先数一遍第一项的输入。现在进来的是 [140,1] 的 INT64，出去是 [140,37]。按类型算，逻辑输出 41440 B。

在 PyTorch eager 的 CPU 视图里我们已经证明列步幅可以为零。GE 构建和设备上又确实看见了一项广播。若要回答实际往外存写了多少，需要看输出地址、分配或内存流量计数。仅凭语义上的输出大小就向内存系统索取 41440 B 的带宽账单，证据仍然不够。

四槽版也提供了很好的对照。ConcatV2 交出 [141,37]，GatherV2 交出 [512,37]，下一项 ReduceSum 收到 [8,16,4,37]。两次归约后再加底表。中间这次变形没有单列一项设备任务，但两个名字指向同样多的数，不保证它们来自同一个地址。若要立项融合读取与归约，这正是要补齐的一段寿命。

<a id="s16-7-4"></a>

### 16.7.4　为什么分配器只多出 1536 B

![图 16-28　固定起点为调用前仍活跃的分配，终点为同步完成且返回值仍在。把图内可复用空间与调用后增量分在两行](figures/peak.svg)

在 [设备采集程序](lab/tasks.py) 里找到重置峰值的地方。前两次已运行，输入也在设备上。记开始时活跃字节为 A，把最大活跃字节减 A，再看结果尚未释放时比 A 多多少。直接、四槽、显式 scatter 三者的这两栏竟全是 1536 B。

先对照函数出口。至少要交一份 1184 B 的数值结果。分配器可以按粒度管理空间，已有图执行环境也可能拥有可反复使用的空间。测量只覆盖 `torch.npu` 分配统计中此窗口新增的活跃量，无法逐块解释差额，更不能据此推断 GE 内部只需 1536 B。下一轮若要调查内存，应从图加载前开始记录，连同运行时持有的空间、分配地址和跨次复用一起检查。

再检查训练。直接 int64 版前向四项，整次测得九项。此次把 `index_add` 放在编译函数中，乘权重、汇总损失和触发反向在外面。明细中间能见到乘、归约、生成上游梯度等动作，最后还有 GatherV2。到 `ge.json` 查 `direct64-train`，两个阶段分别提交了 16、5 个节点。若把九项全归到第一张图，就会要求索引加去优化一个根本没进这张图的乘法。

至此，可以向同事交付一项确切的变化，给直接路线准备合法的窄索引，当前设备记录会少一项转换。可以承诺调用更快了吗？下一节专门用同一个入口来验收。

<a id="s16-8"></a>

## 16.8　少一项任务，为何没省时间

<a id="s16-8-1"></a>

### 16.8.1　先给“提前”二字定价

如果你负责框架，可能见过这样一份大模型优化报告。主机频繁调度小工作，让设备等不到下一批命令。把更多工作放进编译程序，缩短提交间隙，就有机会改善响应时间。[PyTorch 在生成推理上的案例](https://pytorch.org/blog/accelerating-generative-ai-2/) 提供了这种从时间线判断瓶颈的方法。用它来检查本章的程序，首先得问，少掉的是一次主机提交，还是已经在一次图执行里面的设备工作？

![图 16-29　分别把秒表放在三个入口。上两条以已备妥的常驻输入开始，第三条必须替调用方把这次转换也做完](figures/clocks.svg)

设计三种交付。wide 从设备常驻 int64 开始，直接交给编译程序。early 假定数据生产者已经能给出合法的 int32。late 的生产者仍然给 int64，每次在调用编译程序之前临时做 `i.int()`。三者都要等到设备完成。若部署端上一层每步才产生新的行号，拿 early 的时间替 late 签字，省掉的恰好是改接口最需要解释的一段。

[第一组计时程序](lab/measure.py) 每种工作先各记一次首次调用。它们在同一进程按随机顺序到来，可能享受前面已经付过的初始化，不用于比较独立冷启动。另暖六轮，每一轮把所有候选打乱，各跑一次，记录 61 轮。读钟从调用前到主机返回，再到等待完成。结果检查在停表后，每次都做。单独进程复做一遍，随机种子从 161 换到 162。

第一轮进程中，直接 int64、预备 int32、临时 int32 的同步完成中位数为 196.53、225.71、267.80 μs。第二轮为 201.05、221.01、261.21 μs。两次都出现了少一项任务却没有省时间的现象。

<a id="s16-8-2"></a>

### 16.8.2　专门给反对意见一次机会

有人指出这三项可能各拿了一份不同的包装程序，还可能受首次编译顺序影响。我们缩小试验，结果不再依赖大集合中的其他候选。[第二组程序](lab/width.py) 只创建一个 `torch.compile(direct,...)`，用同一份底表和消息，分别让两种索引首次到达，记录后端收到的 dtype。每个进程有两份特化。late 和 early 都使用窄索引的特化。第二个进程调换首次到达的顺序。

![图 16-30　同一编译入口，两种特化，三条调用路线。观察差异最早在哪次读钟时出现](figures/width.svg)

<details>
<summary>对照例题 · 比较计时边界</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 先宽，输入 wide | 到返回 150.71 μs，到完成 184.19 μs。 设备明细 BroadcastTo，TensorMove，Cast，InplaceIndexAdd |
| 进程 先窄，输入 wide | 到返回 151.89 μs，到完成 185.49 μs。 设备明细 BroadcastTo，TensorMove，Cast，InplaceIndexAdd |
| 进程 先宽，输入 early | 到返回 175.52 μs，到完成 209.03 μs。 设备明细 BroadcastTo，TensorMove，InplaceIndexAdd |

</details>

八轮准备后再打乱 81 轮。这次把第一轮进程中的三个中位数拆开看。

|交给系统的工作|到调用返回，μs|到同步完成，μs|逐次求剩余等待再取中位，μs|
|---|---:|---:|---:|
|wide|150.71|184.19|33.44|
|early|175.52|209.03|33.67|
|late|210.54|244.70|33.77|

在等候最后一次同步**以前**，差距已经出现。主机返回一栏包含框架工作和其中可能发生的等待。它不是一份主机纯计算时间。把这条证据交给框架组，很适合要求下一步检查入参封装、特化选择、执行提交和隐式等待。它没有告诉我们究竟哪个函数要负责这二十余微秒。

```python
from reference import load
from statistics import median
for d in ["first","second"]:
    z = load("lab/"+d+"/width.json")
    assert len(z["graphs"]) == 2
    a,b = [z["series"][k] for k in ("early","wide")]
    delta = [x[1]-y[1] for x,y in zip(a,b)]
    print(round(median(delta),2), sum(v<0 for v in delta))
```

这段程序让同一轮的两次完成时间先相减，再取中位数。第一轮进程 early 比 wide 多 20.08 μs，81 对里有 18 对是 early 用时更短。反转首次顺序后多 21.03 μs，有 10 对更短。“每项各取中位再相减”回答另一道题，不能拿来复核这两个差值。也不要把 81 对视作来自 81 台独立机器。

<a id="s16-8-3"></a>

### 16.8.3　一条没被采到的任务能否推翻临时转型

[第一份窄化记录](lab/README.md#data-width-json) 中 late 的设备明细里只见到和 early 相同的三项。是不是临时转型已经自动融合？先查主机窗口，`aten::_to_copy` 与 `aclnnInplaceCopy` 都在进入图执行之前出现。再打开 [第二份](lab/README.md#data-width-json)，这次还真的在设备窗口里采到 `aclnnInplaceCopy_CastAiCore_Cast`。

```python
from reference import load
for d in ("first","second"):
    r = load("lab/"+d+"/width.json")
    names = [s[0] for s in r["host"]["late"]]
    assert names.index("aten::_to_copy") < names.index("ExecuteGraph")
    print([x["name"] for x in r["tasks"] if x["case"] == "late"])
```

我们能确认两次都走了主机转换路径，第二次另有一项设备证据。第一次为何缺项，现有采集不能定论。同步完成差值却无需猜测，late 相对 wide 的配对中位增量分别为 52.58 和 56.08 μs。假如把图内 Cast 的消失当作端到端优化，这两次都会做错选择。

![图 16-31　用每轮的差值保留胜负方向。横线是零，点落在哪一侧表示同一轮谁花的时间更多](figures/pairs.svg)

<details>
<summary>对照例题 · 用全部原始配对，交换进程首次顺序</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 先宽，临时转型 关 | early 减 wide 的配对中位数 20.08 μs。 更快 18 / 81 轮。 |
| 进程 先窄，临时转型 关 | early 减 wide 的配对中位数 21.03 μs。 更快 10 / 81 轮。 |
| 进程 先宽，临时转型 开 | late 减 wide 的配对中位数 52.58 μs。 更快 5 / 81 轮。 |

</details>

<a id="s16-8-4"></a>

### 16.8.4　写给立项评审的三个决定

**保留当前生产者，停止按次换型。** 对这个尺寸和同步交付方式，已有证据足够。若拓扑长期驻留，真正的机会可能在容量。每份少 560 B，前提是原副本能放下。若有很多网格，或索引成为其他阶段的带宽瓶颈，再连同全套消费者重开评估。对于设备连续提交多步才同步的服务，必须把秒表也改成整段计时。

**先做最便宜的改写对照。** 显式 scatter 设备只有两项，两个进程中相对直接 int64 的配对中位数分别为 −2.12、−7.16 μs。第一份 61 对只有 33 对更快。四槽预排在第一份里相对直接 int32 只快 0.80 μs，第二份反而慢 5.12 μs。若每次还得在主机重排并交给设备，分别再增加 127.12 和 121.01 μs 的配对中位成本。现阶段不足以把通用聚合统一改写成四槽。

**先找出编译服务了多大的工作。** [CPU 第一份计时](lab/README.md#data-cpu-json) 中，单个直接 int64 操作 eager 用 24.51 μs，编译后 48.71 μs。把十六步切片更新一起交付，eager 用 266.96 μs，编译后 92.42 μs。[单逻辑 CPU 上的 JAX 计时](lab/README.md#data-jax-json) 中，普通 scan 与四步展开分别 46.57 和 46.45 μs，第二份顺序反过来。要判断框架层的投入，先把生产中会共同提交的连续工作取全，再看固定成本能否摊开。这里没有把任意两台处理器上的数相除。

还有一项更急的开发工作。前面昇腾上的周期更新一直用切片来测。为什么不用最初那行 `roll`？请回到已记录的失败现场。

<a id="s16-9"></a>

## 16.9　把一个真正缺失的转换接上去

<a id="s16-9-1"></a>

### 16.9.1　哪一层不能做移位

现在交给你的是第 16.1 节的原始更新。命令行最外层报错 `BackendCompilerFailed`。同事听完准备向 CANN 算子团队申请开发 Roll。先做两次查找。

```python
from reference import load
g = load("work/first/ge.json")["cases"]
for k in ("ring","history","objective"):
    r = g[k]
    assert r["order"] == ["dynamo","convert"]
    v = r["stages"][0]["visits"][-1]
    assert v["target"] == "aten.roll.default"
    assert v["error"]["kind"] == "NotImplementedError"
    assert "submitted" not in r["stages"][0]
```

第一处查调用。末态、轨迹、训练三条路都进了转换流程，在同一个重载处停下。没有提交 GE 图，不能归到 GE 构建失败。第二处查同一台设备的另一条路。eager 的十六步真的能给出正确末态，明细里还能读到 Roll。设备已经能走通一种移位实现。

![图 16-32　把三个结果放在执行顺序中。中间的断点足以说明为何外层报错，还不足以否定下游原语](figures/stopped.svg)

在安装版本对应的 [aten.roll.default](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/roll.py#L4-L12) 中，确有注册装饰器，函数体一进来就抛异常。另一个文件已经提供 [生成 GE Roll 节点的接口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py#L52444-L52476)。现在有三个分开的事实，eager 可以执行，这个 converter 拒绝处理，底下可以描述一个 Roll。要证明接上以后 GE 也能构建并在设备执行，还差一次实际干预。

<a id="s16-9-2"></a>

### 16.9.2　给新代码配两位竞争者

先救业务。第一种方法拿出最后一列，接在前 63 列之前。第二种把列号 [63,0,1,…,62] 常驻设备，按这一列号表读。两者沿用已有转换器。一个靠规则切片，一个引入固定的读取顺序。后者用 int64 还要额外持有 512 B 编号，只有行宽和移位都稳定才容易复用。

```python
from program import t, setup, ring, by_slices
from rotate import gather
x,a = setup("ring")[0]
left = (t.arange(64)-1) % 64
assert left.tolist() == [63]+list(range(63))
assert t.equal(gather(x,a,left),by_slices(x,a))
assert t.equal(gather(x,a,left),ring(x,a))
```

如果业务已经能走这两条路，开发新转换至少要赢过其中适合部署的那一条。究竟算赢在哪里？对框架维护者，能让现有模型原样通过有独立价值。对运行时，减少任务和实际缩短工作时间都需要另测。对训练，前向正确只是前半张验收单。

![图 16-33　先按箭头找左邻。反向把该列收到的导数送回原位置，方向随之改变](figures/reverse.svg)

假设移位后的第 0 格由第 63 格产生。第 0 格收到的上游导数应该回到第 63 格。正向向右滚动一格，反向便向左滚动一格。一个只会识别 `shifts=[1]` 的实现，很可能交得出末态，却在第一次训练中失败。读者可以给第 0 格一份唯一非零的上游梯度，排除常数场掩盖方向错误的情况。

```python
import torch
x = torch.arange(64,dtype=torch.float32,requires_grad=True)
v = x.roll(1,0)
g, = torch.autograd.grad(v[0],x)
assert g.nonzero().flatten().tolist() == [63]
assert g.sum().item() == 1
```

<a id="s16-9-3"></a>

### 16.9.3　只在隔离进程里替换这一个重载

打开 [完整原型](lab/rotate.py)，先看 `restricted`，再看包围注册动作的 `try` 与 `finally`。原型只放行 FP32、固定 [8,64]、单轴 1 或 −1、静态单个偏移量 1、−1 或 63。把负轴规范成 1，把偏移按 64 取模。−1 就会变成向右 63 格。约束检查通过之后，核心只需向现成接口传一句 `ops.Roll(self, shifts=[shifts[0] % 64], dims=[1])`。

为什么不把这句话直接塞进通用注册文件？还有省略轴时的展平、多轴组合、动态偏移、空轴和不同类型等情况。当前的设备试验没有给这些输入做保证。实验通过私有注册入口在一个独立进程里暂时绑定新函数，退出时恢复旧引用，进程随即退出。既没有改写安装包，也不能把这种进程内替换当作并发服务的发布方案。

记录里，两个前向各请求 16 次正向变换，其中一个是训练的前向。训练反向另请求 16 次负向变换。看见这些转换次数以后，再查提交、真实任务、结果和两组导数。这四步少一步，都有可能把“代码被调用了”当成“功能可用”。

![图 16-34　分别读只交末态与完成求导的两列。最右列的训练任务包括前向和反向，不能再加一次左列](figures/rotation.svg)

<details>
<summary>对照例题 · 看同一次轮转的三个选择</summary>

| 条件 | 结果与判断 |
|---|---|
| 实现 切片，完成训练 关，第二进程 关 | 各阶段提交 259，设备任务 96。 同步中位 208.54 μs。 |
| 实现 列号，完成训练 关，第二进程 关 | 各阶段提交 100，设备任务 64。 同步中位 205.20 μs。 |
| 实现 切片，完成训练 开，第二进程 关 | 各阶段提交 264 ＋ 699，设备任务 294。 同步中位 672.92 μs。 |
| 实现 切片，完成训练 关，第二进程 开 | 各阶段提交 259，设备任务 96。 同步中位 206.95 μs。 |
| 实现 切片，完成训练 开，第二进程 开 | 各阶段提交 264 ＋ 699，设备任务 294。 同步中位 647.50 μs。 |

</details>

三种程序都达到前述精度要求。切片版每步先做两个切片再拼接，随后减、乘、加，十六步见 96 项任务。固定列号和原型版各见 64 项。原型版每步是 Roll、Sub、Mul、Add。训练时切片、列号、原型依次是 294、231、198 项。前向同为 64 的两项，反向已经分出差别。列号表达传给后面的系统的是通用选择，不能假定所有编号都恰好构成置换。

<a id="s16-9-4"></a>

### 16.9.4　有了有效改动，是否值得维护

[轮转计时](lab/README.md#data-rotation-json) 用同一进程的六项候选交错执行，另暖五轮，实计 41 轮。训练含末态平方和及两项输入梯度，测到同步完成。不同于前面的独立计时，本组在同一进程结束分析后再暖机。比较限于同轮同类出口。

|完成的工作|切片，μs|固定列号，μs|转换原型，μs|
|---|---:|---:|---:|
|末态，第一份|208.54|205.20|202.53|
|末态，第二份|206.95|191.59|202.06|
|训练，第一份|672.92|653.38|642.37|
|训练，第二份|647.50|630.96|607.65|

原型相对切片，训练配对差的中位数为 −36.04 和 −40.11 μs，两份分别有 39 和 41 对更快。单看末态，[第二份](lab/README.md#data-rotation-json) 的固定列号更快。相对切片，训练任务从 294 降到 198，减少约三分之一，整体时间的变化远小于这个比例。图内任务之间仍有依赖，图外也要执行框架逻辑。谁占了多少，不能只凭这组总时间归因。

**我的评审意见是给转换器补覆盖立项，先不立新设备核。** 先限定模型实际需要的范围，补拒绝与回退测试，补跨布局、跨轴和求导用例，再按目标版本的正式注册方式集成。若上线只需固定形状的末态服务，可先用已有列号方案。若更新包已经支持这个重载，就撤回替换，直接与上游比。若生产轨迹里移位不在关键路径，保留接入价值，撤回性能承诺。

<a id="s16-9-5"></a>

### 16.9.5　给三个团队一张能查回原件的表

![图 16-35　将同一个对象沿一行追到底。留白的位置告诉下一位工程师要向哪一层申请记录](figures/atlas.svg)

随书 [逐项索引](lab/README.md#data-atlas-json) 中每个观察位置都指向文件和字段，或直接说明缺少什么。先从稀疏 int32 的三行开始，再读末态与训练。第一列是从哪种表达开始，最后一列要写清谁报告了字节。

|路线|追到的转换与执行表示|实际被观察者|内存问题仍缺什么|
|---|---|---|---|
|PyTorch → Inductor CPU|FX、分解、降低、调度、生成循环|包装调用和 C++ 入口|设备缓存流量与进程全部峰值|
|JAX → XLA CPU|JAXPR、StableHLO、前后 HLO|可执行入口和局部具名事件|运行时分配实峰及物理链路|
|PyTorch → TorchAir → GE|重载、输入边、提交图，稀疏例另取 Build|主机图返回、同步窗内设备任务|完整 GE 内存寿命与实测访存|
|原生移位的编译失败|止于 converter|没有本次提交和执行|不可借用 eager 的测量填空|

若下一站是 NVIDIA GPU，可以按 [XLA 在 GPU 上的表示与执行说明](https://openxla.org/xla/gpu_architecture) 追到布局、融合、库调用，再按 [从 HLO 到执行动作](https://openxla.org/xla/hlo_to_thunks) 核对命令。部署在 CUDA 上时还要对齐实际流、库内调用、内核及等待。社区对 [scan 与 Python 循环的讨论](https://github.com/jax-ml/jax/discussions/15222) 和 [循环发射成本的追问](https://github.com/jax-ml/jax/discussions/22611) 提醒我们要把编译开销与逐步执行分开。此章没有 CUDA 实测。若有人据此把上一页的 64 个 CPU 局部事件写成 GPU 发射次数，表上应该退回这一格。

表的用途是决定下一次该动哪里。第一条路线中完整槽值的独立张量分配并未出现。第二条路线中若只想减少通信，就先改切口。第三条路线有一个实际挡住完成功能的转换入口。**同一份科学程序在不同系统中，最值得改动的那一行代码可以完全不同。**

<a id="s16-10"></a>

## 16.10　实验课　独立审一份优化申请

<a id="s16-10-1"></a>

### 16.10.1　先让一段从未调过的频域代码给出错答

换到 FNO 一类在频域修改特征的层。最后一维为实数，做实到复变换后保留单边频谱。编译缓存里有人只存下频谱的尺寸，准备由这个尺寸恢复原长。给他两份行数相同、长度分别为 36 和 37 的信号。每一份都只做往返，先不动任何频率。

```python
import torch
for n in [36,37]:
    x = torch.arange(8*n,dtype=torch.float32).reshape(8,n)
    u = torch.fft.rfft(x)
    assert u.shape == (8,19)
    assert torch.fft.irfft(u).shape == (8,36)
    y = torch.fft.irfft(u,n=n)
    torch.testing.assert_close(y,x,atol=8e-5,rtol=1e-5)
```

![图 16-36　两个实信号都留下十九个频点。追到反变换的长度入口，再决定什么信息必须跨越缓存边界](figures/length.svg)

<details>
<summary>对照例题 · 只给频点数能否还原原长</summary>

| 条件 | 结果与判断 |
|---|---|
| 实信号长度 37，保留原长 关 | 频点 19 个，反变换交出 36 列。长度错误。 |
| 实信号长度 45，保留原长 关 | 频点 23 个，反变换交出 44 列。长度错误。 |
| 实信号长度 37，保留原长 开 | 频点 19 个，反变换交出 37 列。尺寸正确，还要核对数值。 |

</details>

对 36 和 37，向下取整的半长加一都等于 19。默认把 19 还原成 2 × (19 − 1) = 36，只有其中一次符合原输入。[irfft 的说明](https://docs.pytorch.org/docs/2.10/generated/torch.fft.irfft.html) 还提醒，偶数长度末端那个频点与奇数长度下的末端受不同约束。输出补一列零不能把已经按另一种长度解释的谱还原。

从索引加一路学来的方法仍然有用。这次追的是一个整数。先在原程序找谁知道 37，再到图里查是否保留下来，最后看反变换的参数，别等输出错才靠张量尺寸反猜。程序是否需要单独特化，取决于后端能否接收这个长度参数。**语义上要保存的信息和缓存中要存多少份程序，仍是两个决定。**

下面任选稀疏或循环的一条路线。使用 [实验手册](lab/README.md) 中与本机匹配的入口。没有加速器可以用离线原件和 CPU 程序完成。读者环境在本章目录执行以下命令，原始记录不会被新试验覆盖。

```bash

python lab/run.py trial --lower --timing
```

第一份提交物是一行答案。写明输出、必须保留的旧值以及一个能让错误优化暴露的输入。第二份是一张由同一对象连接起来的图。请至少给出一条从源码位置经过变换直至执行记录的链，每一箭头写一个能核对的名字或数。第三份是评审意见。选择一个足以和提案竞争的已有实现，把成本移出测量窗再移回一次。交上两份结论变化的理由。若机器不支持其中一步，直接标记断点和缺失证据。

<a id="s16-10-2"></a>

### 16.10.2　练习

**1　写死一个行号。** 图 16-2 的实现误把每行最后一条消息写到旧值之上，丢掉此前的消息。另一个错误实现从零开始正确求和。分别选择哪一行可以检出它们？写出该行的错误值。

**2　四槽缩编。** 把最大容量改成每行 12 组，每组仍有四槽，八行合计容量显然够用。解释这次改动能否通过。若另外给超出部分留一条散写路径，有多少条必须改道？其中哪一步会重新引入顺序依赖？

**3　多出两张表。** 一位同事把 `buf0`、`buf1`、`buf2`、`buf3`、`buf4` 的逻辑大小全部相加，认为这就是四槽峰值。列出多算的部分及字节数。假设能把第 141 行的零改成读取时判断，这是否直接证明优化成立？

**4　两个拒绝。** 甲看到 `scatter_fallback` 就报告退回了外部实现。乙看到调度器拒绝融合就报告有两个函数调用。各找出一项足以反驳他们的记录，再给一项独立旁证。

**5　替四项中的复制定价。** 在 XLA 的直接 int32 标本里，两项 copy 的逻辑结果共多少字节？能否用这个数直接估计整条路径的内存总流量？解释最容易漏掉的那一项。

**6　换一个出口。** 按空间分为四份，起始时每人一份 512 B 的状态。若再交十六步轨迹，每人新增多少数值数据？为什么不能把 `memory_analysis` 的全部输出都报为轨迹开销？

**7　跨四步。** 把四步展开改成四步一交换，分片仍然各长 16。推算每人十六步的发送量和额外点更新。若运行时必须在每一步根据全域最大值来调整 a，原设计能否照用？

**8　同名转换。** 零底版提交的两项 Cast，假定将索引换成 int32，又让零底从主机作为普通输入传入。现在你预计图里还有哪一项？说明这个预测需要哪三个核对，才能转成正式结论。

**9　删除广播，新增拷贝。** 优化器报告消掉了一次广播，却引入一份完整底表副本。若原来广播只是一张零步幅视图，应该先看哪一段存储寿命？若旧表还有并行读者，能直接把副本改成原地更新吗？

**10　第一次缺了一项。** 怎样借两份宽度试验反驳“临时 int32 会免费融合”？给出一条你不能由现有记录断言的解释，再提出一个能继续鉴别的试验。

**11　只看前向会漏掉的输入。** 有人为 Roll 写了只接受 `shifts=[1]` 的转换。给出一个最小反向测试。若把固定列号的第 0 个位置也填成 0，使第 0 列被选择两次，反向还可以用逆置换吗？

**12　把问题移到频域服务。** 一组请求长为 36，另一组为 37。两者的谱都进入一个已有编译缓存。给出一个能共享程序和一个需要分开的条件，设计一次能检出错误复用的往返试验。

<a id="s16-10-3"></a>

### 16.10.3　解答与复查

**1**　第 2 行应为 (7,4)。只拿最后一条加旧值，得到 (5,3)，差的正是第一条 (2,1)。若实现连旧值也覆盖掉则得到 (5,−2)。查从零起算，取没有一条消息的第 1 行足够，错误结果 (0,0)，正确结果 (7,1)。仅用最忙一行检查，诊断会混入累加冲突。

**2**　第一行需要 64 个位置，只有 48 个，必须拒绝、分段或让 16 条改道。其他行都放得下。若规则结果先写回，改道的贡献要在该结果建立后再加上去。两个执行者并发写同一行时，还要避免覆盖和丢失更新。把两个结果分开存再相加是另一种花空间的办法。

**3**　`buf0` 与 `buf1` 共覆盖 `buf2` 的 20868 B。`buf4` 沿用 `buf3` 的 1184 B，再多算一次。总计重复 22052 B。改为判断可减少拼接，也可能多出边界选择、分支或重复读。先看新生成体是否消灭该分配，再比数值与实际时间，尤其要试接近全满的组。

**4**　甲需要看判断的返回值 False，并核对包装函数实际指向生成函数。乙需要看包装函数只有一个计算调用，并核对实测窗口里只有一个对应的 C++ 入口。还可以把三个循环头指给乙看，说明两趟工作各自保留下来。

**5**　底表输出 1184 B，计数标量 4 B，共 1188 B。这只给出了两个结果的逻辑容量，没计读、缓存与复用。`call` 里仍有 140 轮间接更新。把它也当作某个固定大小的拷贝，会漏掉反复访问相同目的行的行为。

**6**　每人新增 16 × 512 = 8192 B。末态还要 512 B，数值共 8704 B，报告 8720 B，留下 16 B 的差额。报告还区分临时与输出。即便事后查明了额外 16 B 的来源，也不能把末态算到新增轨迹上。

**7**　每人每组发送 8 × 4 × 4 = 128 B，四组共 512 B。每行每组额外更新 6 点，每人 8 行、4 组，共多 192 个点。每一步若都要等全域最大值，提前到手的四列并不提供其他分片的最大值。即使相邻交换减少，仍要安排另一种全局等待。

**8**　按直接 int32 的结果预期，两项都可消失。检查传入参数是否真为 int32，检查填充常量是否真的改成外部底表，再核对提交边、Build 与任务三者是否相符。还有一处接口差别，外部零表若可求导便有自己的梯度，须确认业务是否允许引入这份依赖。

**9**　先画旧表最后一次读取、副本首次写入、输出交接和最后一次使用。原来视图没有单独占满一张表，省掉它未必抵得上一份 1184 B 副本。只要旁路仍能观察旧值，直接原地写就可能改错结果。即使最后一次读已经提交，在另一条流上也要确认完成次序。

**10**　两份主机记录都见到复制路径，第二份另有独立设备转换，配对时间两次均有明显增量。无法确定第一份缺项来自具体的采样损失、实现选择还是窗口关联。可把转型单独放进有名窗口，多次交替采集并核对原始时间线和关联号。新增的同步会改变性能，另取无探针记录评估时间。

**11**　只对移位后第 0 列施加单位上游梯度，应在原第 63 列得到 1。查看反向转换实参中的 −1。若列号的开头变成 [0,0]，两处导数都得加到第 0 列，第 63 列收不到，已经不存在逆置换。

**12**　若调用把原长作为独立参数传下去，守卫、库计划和输出分配均支持两种值，可以共用上层程序。若反变换已把 36 固化进调用，就得分开或重新编译。让 36、37、36 依次到来，用最后一列非零且各列不同的输入，逐次核对长度和全部元素，另看实际传给反变换的参数。这样能区分只在首次生成正确与切换之后仍正确。

<a id="s16-11"></a>

## 16.11　本章总括　擦掉数字，还剩什么

第一次进评审室，白板上有 15 和 4。现在可以把它们擦掉了。试着只留下三样东西，一条目的行号，一张别人还要读的底表，一列刚刚更新的边界值。

![图 16-37　从一个值出发，画出它由谁产生、谁还在等它和最后一位读者。把计时边界绕在真正交付的工作外面](figures/close.svg)

这条行号沿着一根线进入索引加。转成 int32，图中少一项，设备上也少一项。可生产者仍然每次交 int64，转换便从图里搬到了调用方。即使生产者预先备好，实测也没有赢回响应时间。**图外仍有人付的账，不能凭图内的删除注销。**

这张底表被要求保留昨天的值，又要交出今天的答案。Inductor 在一个函数里先拷再加，GE 给原地更新找来一张可以动笔的新表。两条路径都请你先指出旧表最后一位读者。找到他，才能讨论哪一次存储可以安全地省掉。

这列边界每一步都有新值。把十六步收成一个循环，下一步还是要等隔壁刚算完的那一列。把完整样本交给同一个执行者，末态计算里的这笔等待才消失。若验收改成全局损失和共享参数梯度，又会有人等着汇总。

**记住一个动作，沿着一个值往下追，直到最后一个等它的人。** 从它必须保持的含义出发，查实现在哪儿换了做法，找出谁真的执行了它，最后把表停在收货人手里。遇到另一个系统，重新走这一小段路。这样你能告诉同事，为何一个没有写完的转换值得先补，另一个已经少发任务的优化却应暂缓。

下一章把对象放大。聚合之前有一张 921.6 MB 的拼接表。如果最后一位读者只关心几段输入分别贡献了多少，能否让他从一开始就不要求这张表完整地出现？

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch15/README.md) · [下一章](../ch17/README.md)
