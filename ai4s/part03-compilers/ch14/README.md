# 第 14 章　AOTAutograd 与前后向联合优化

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch13/README.md) · [下一章](../ch15/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [14.1 先给反向准备一个独立的答案](#s14-1)
- [14.2 从一份 Python 返回值，找回三种交付](#s14-2)
- [14.3 旁听一次真实的最小割](#s14-3)
- [14.4 保留同一个分区器，为什么异常却消失了](#s14-4)
- [14.5 省下一张表，能省下峰值吗](#s14-5)
- [14.6 数值一模一样，为什么还得再算一遍](#s14-6)
- [14.7 两份反向编译回调都没来，钩子却生效了](#s14-7)
- [14.8 走进昇腾训练后端，把缺口缩到一个重载](#s14-8)
- [14.9 转换规则已经跑通，什么条件下值得交付](#s14-9)
- [14.10 实验课　写一份可以被推翻的分区建议](#s14-10)
- [14.11 本章总括　画一条线，沿着两边读](#s14-11)

</details>

网格模型接入训练框架的最后一天，前向验收通过了。同一批数据，立即执行的损失是 45，昇腾图模式也是 45。第一次请求梯度，图模式停在生成重复编号的操作上。另一台机器的同事发来一张更奇怪的图。明明写在 `backward` 里的那行代码，怎么跑到前向去了？

你拿到两份改动建议。一个要给 TorchAir 补转换，另一个要求编译器把这行计算固定在反向。还有一份程序正常跑完了。损失仍是 45，末条消息的梯度却从 $(4,12)$ 变成了 $(0,0)$。

**你愿意先合入哪一项改动？如果连前向和反向用的是不是同一张网格都没查清，任何一项改动都可能让故障更难发现。**

本章要查明一次训练在前后向之间交了什么。我们会拦下真正用于分区的图，手算一笔能改变分区的代价，接着在 CPU 和昇腾上核实改写后的行为。到最后，你还要决定一条已经在真机上跑通的转换规则，值不值得长期维护。

<a id="s14-1"></a>

## 14.1　先给反向准备一个独立的答案

![图 14-1　从相同的前向读数出发。请为这三份报告各选一个最早能区分原因的观测位置](figures/ticket.svg)

<a id="s14-1-1"></a>

### 14.1.1　同一张网格，为什么留了两份整数

在常见的稠密层中，反向需要一个矩阵的转置。即使转置视图没保存，从原矩阵和明确的轴顺序也能重新得到它。在[网格消息传递](https://arxiv.org/abs/2010.03409)里，反向有时要回答另一个看似同样容易的问题。节点收到了许多条消息，现在已知每个节点应得到的梯度，怎样按**当初发送的顺序**给每条消息送回一份？

接上第 13 章的输入。节点 0 到 3 各有两个状态分量。三条消息按目的行排好，值分别为 $(2,-1)$、$(3,4)$、$(-1,2)$。前向按编号 `i=[0,2,2]` 把它们加到四行零表里。另一处程序沿行处理，存着起点表 $[0,1,1,3,3]$。相邻起点相减，得到各行的消息条数 `n=[1,0,2,0]`。

为什么有两份？若下一层沿边发消息，一条边只查一个编号就知道发给谁。若要逐行做分段计算，一张短的区间表会更便利。两种表示在不同阶段都有使用者时，运行时可能同时持有它们。这里故意把两份表示交到一个小型训练程序中。我们想检验“既然反向也能从段长还原编号，那就只为它保存较短的那份表”这个提议。真实产品若从未持有两份，读者首先应该问为什么要增加第二份。

![图 14-2　上排按消息读目的行，下排把行号按段长重复。两条线在位置 2 都得给出编号 2](figures/tables.svg)

这个变换有个容易忘掉的前提。若原始编号是 $[2,0,2]$，各行条数仍为 $[1,0,2,0]$。从条数恢复只能得到排好序的 $[0,2,2]$。要把梯度送回原位置，还需要排列的逆映射。忘掉排序这件事，保存得再精确也恢复不了原来的含义。

<a id="s14-1-2"></a>

### 14.1.2　把最容易漏验的第三行先算出来

前向输出记作 $Y$。我们给它接一个简单的训练目标，把所有元素的平方加起来。这个选择有两个好处。每个节点收到的上游梯度可以不同，读错行更容易暴露。损失又只有一个数，符合许多上层训练循环的实际接口。

|节点|收到的消息编号|归约结果 $Y$|对损失的贡献|损失对该行的梯度|
|---|---|---|---|---|
|0|0|$(2,-1)$|5|$(4,-2)$|
|1|无|$(0,0)$|0|$(0,0)$|
|2|1 和 2|$(2,6)$|40|$(4,12)$|
|3|无|$(0,0)$|0|$(0,0)$|

总和是 45。第 2 条消息的第二个分量为 2。把它增加 $h$，节点 2 的第二个分量从 6 变成 $6+h$，损失多出 $12h+h^2$。所以这个位置要返回 12。第 1 条消息的第二个分量虽然是 4，也应返回 12。两条消息都以系数 1 参加了同一个和。现在沿着 `i` 读表，就能写出完整梯度 $[(4,-2),(4,12),(4,12)]$。

![图 14-3　沿第三条消息改变一个分量。反向在节点 2 读两次同一行，第三行的 12 可以独立核对](figures/reverse.svg)

有了这张表，可以把框架实现和参照分开。[输入程序](lab/subject.py)中的 `reference` 按消息逐项循环，保留四行再读回，根本不看段长的内容。再用原生 `index_add` 让 PyTorch 求一次梯度。两份答案对上，才开始替换内层实现。正文各段 Python 示例均可单独运行，模块来自随书 `lab`，运行目录见实验课。

```python
from subject import fixture, reference, direct, check
x,i,n = fixture("tail")
check(x,i,n,4)
want = reference(x,i,n)
x.requires_grad_()
loss = direct(x,i,n)
loss.backward()
assert loss.item() == want["loss"] == 45
assert x.grad.tolist() == want["dx"]
print(x.grad[-1].tolist())
```

这里的 `direct` 只从 `n` 的形状得到行数。目的编号仍是求和的唯一依据，反向也有机会直接使用它。稍后我们要把另一条路线和这份容易被忽略的强参照放在一起测。

<a id="s14-1-3"></a>

### 14.1.3　一个专门用来审查保存选择的实现

现在处理双表提议。下面把求和封装成一个自定义求导函数。传给 `ctx` 的 `e` 是消息条数。反向拿到四行梯度 `dy` 时，`torch.repeat_interleave` 的单张量重载把每一个**位置编号**重复指定次数。随后的 `index_select` 负责按这些位置去读上游权重。

```python
import torch
from subject import fixture
class Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,i,n):
        ctx.save_for_backward(n)
        ctx.e = x.size(0)
        return x.new_zeros((n.size(0),x.size(1))).index_add(0,i,x)
    @staticmethod
    def backward(ctx,dy):
        n, = ctx.saved_tensors
        idx = torch.repeat_interleave(n,output_size=ctx.e)
        return dy.index_select(0,idx), None, None

x,i,n = fixture("tail")
assert torch.repeat_interleave(n,output_size=3).tolist() == [0,2,2]
Rows.apply(x.requires_grad_(),i,n).square().sum().backward()
assert x.grad[-1].tolist() == [4.,12.]
```

`output_size=3` 给出了这次展开后应有的长度。[接口文档](https://docs.pytorch.org/docs/2.10/generated/torch.repeat_interleave.html)说明了在结果长度已知时提供这项信息的意义。它不携带各个位置属于谁的证明。实现中末尾两个 `None` 分别对应两份不需要梯度的整数输入。这段手写规则刻意把前向的 `i` 换成反向的 `n`，普通 `index_add` 的自动求导从未要求用户提供第二份描述。

还有一条现成的对手。用 [segment_reduce](https://docs.pytorch.org/docs/2.10/generated/torch.segment_reduce.html) 的长度入口，直接让有序消息按长度求和。这样前向也以 `n` 为准。在合法输入上三者都应相等。出了问题以后，**要先问哪份数据决定了实际执行的前向，再问梯度是否属于那一次前向。** 不能拿两种含义不同的错误输入去替一项优化背书。

<a id="s14-1-4"></a>

### 14.1.4　设计两份不能互相替代的坏样本

让目的编号和消息内容保持原样。第一份 `short` 把段长改成 $[1,0,1,0]$。前向仍只查 `i`，能得到 45。反向要展开三项，实际计数之和只有二。本次 CPU 的[原生实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/Repeat.cpp#L18-L34)在填入展开结果前比较输出大小与最后一个前缀和。立即执行报 `allocated size does not match required size`。

第二份 `wrong` 改成 $[1,0,1,1]$。这次三项正好填满，展开得到 $[0,2,3]$。反向把最后一条梯度错读成节点 3 的零向量。两份输入用于受控的 CPU 故障定位，故意绕过正常入口。下面只从[原始记录](lab/README.md#data-split-json)读取结果，在目标设备上始终先验证输入。

```python
import json
from pathlib import Path
raw = json.loads(Path("work/first/split.json").read_text())
for r in raw["dual"]["eager"]["attempts"]:
    print(r["key"],r.get("loss"),r["stage"],r.get("dx"))
```

再看列表里的最后一个正例 `last`。段长和 `wrong` 完全相同，但第 2 条消息真的改送节点 3，目的表也变成 $[0,2,3]$。现在损失为 $5+25+5=35$，最后梯度为 $(-2,4)$。一份单独合法的段长，可以和另一张网格搭配出一份错误请求。

![图 14-4　只换长度、只验长度、同时换版。把右边最后一行梯度和左边实际投递的目的行接起来](figures/cases.svg)

<details>
<summary>对照例题 · 从最后一份梯度反查投递顺序</summary>

| 条件 | 结果与判断 |
|---|---|
| 输入 tail | 前向损失 45。按实际投递，最后一条应得 \[4, 12\]。 实际得到 \[4, 12\]，吻合。 |
| 输入 short | 前向损失 45。按实际投递，最后一条应得 \[4, 12\]。 实际在反向报错，allocated size does not match required size |

</details>

[枚举程序](lab/decompose.py)把 3 条消息分给 4 个节点，枚举所有非负、总数为 3 的段长，共 20 种。保持 `i` 为原样，双表程序拿到 20 个相同的损失，19 组梯度不对。[入口对象](lab/version.py)先检查两张表的类型、维数和外部状态表给出的行数，在持有的副本上验证非负、总数，以及展开编号与 `i` 逐项相等。还要让消息顺序和这两份副本共用一份版本承诺。若根本不需要有序布局，一张编号表就能省掉这项一致性责任。

我们已经可以处理第三份报告中的一种可能原因，两个编译需求暂且搁下。现在保留三份消息和平方损失，先不碰任何设备算子。把手伸到前向与反向之间，看看框架最终保存的真是我们在 `save_for_backward` 里写的那份表吗？

<a id="s14-2"></a>

## 14.2　从一份 Python 返回值，找回三种交付

<a id="s14-2-1"></a>

### 14.2.1　先数三个不同的时刻

回忆第 7 章的训练。立即执行时，算出某个张量，就可以为以后记录相应的反向关系。等到有人提出求导请求，执行引擎沿依赖去找它需要的部分。现在希望编译器在真实请求梯度之前就有机会安排两边的工作。例如，把本来会短暂存在的一个结果多留一会儿，能否免掉之后的一段计算？光看前向的消费者清单，根本找不到为此省钱的理由。

[AOTAutograd 的设计讨论](https://dev-discuss.pytorch.org/t/torchdynamo-update-6-training-support-with-aotautograd/570)给出一种办法。先在追踪环境里借助已有的自动微分机制，把所需的反向计算也表达成图，再把两边一起交给分区函数。AOT 是 ahead of time 的缩写。这里有三种“早晚”，请先在原件上亲手标一次。

```python
import json
from pathlib import Path
d = json.loads(Path("work/first/split.json").read_text())["dual"]["cut"]
for r in d["attempts"][:2]:
    print(r["key"],d["steps"][r["begin"]:r["end"]])
```

第一轮 `tail` 的前五项是进入前向、Dynamo 交图、调用分区器、编译前向、执行前向。等前向返回，训练循环进入 `backward`，这时才出现编译反向、执行反向。这里我们给两侧提供的是计数编译器，它记录收到的图并返回可调用函数，没有生成本地机器码。

![图 14-5　在同一条时间轴上标出分区、两次编译回调和两次调用。反向已经有图时，反向编译器可能还没收到它](figures/chronology.svg)

<details>
<summary>对照例题 · 把短表放在第二次调用</summary>

| 条件 | 结果与判断 |
|---|---|
| 分区 普通，切到短表 关 | enter forward → dynamo → partition → compile fw → run fw → end forward → enter backward → compile bw → run bw → end backward · 损失 45，前后向均完成。 |
| 分区 普通，切到短表 开 | enter forward → run fw → end forward → enter backward → run bw → error · 停止在反向。 |

</details>

于是能回答第一组容易混淆的问题。反向图何时第一次出现？分区器把联合图拆成两份时，已经能保存它。反向后端何时收到那份图？本次在第一次真正请求反向时。反向何时使用本次训练的上游梯度？等返回函数真的运行。换版本、设置或更换运行时反向捕获方式，后两项都可能改变。定位“第一次反向慢”时，若没有把编译回调和执行计时拆开，就很难分清这笔成本能否摊销。

<a id="s14-2-2"></a>

### 14.2.2　从 Dynamo 的外层图走进联合图

[观测程序](lab/split.py)分别在 Dynamo 后端、分区函数和两侧编译器接收图的地方保存 `GraphModule` 的可读程序、节点实参和使用者。先找出记录里的层次。

```python
import json
from pathlib import Path
g = json.loads(Path("work/first/split.json").read_text())["dual"]["cut"]["graphs"]
print(list(g["children"]))
print(g["children"]["bwd_body_0"]["code"])
for stage in ("joint","split_fw","split_bw"):
    print(stage,g[stage]["ops"])
```

`dynamo` 的外层有一个 `autograd_function_apply`，两个实参分别指向 `fwd_body_0` 与 `bwd_body_0`。进入后者，就能看见 `repeat_interleave` 和 `index_select`。因此“Dynamo 没看见自定义反向”这个解释在本例里站不住。子图还能保留 Python 写下的两侧边界。我们要找的是接下来谁拥有改变它的权利。

跟到 [Dynamo 的 AOT 后端包装](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/backends/common.py#L109-L134)，它会把图和示例输入送到 `aot_module_simplified`。再找 [aot_dispatch_autograd_graph](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture.py#L363-L412)。有三处实参与我们手头的样本能直接对上。

- `flat_args` 对应前向需要的输入。在 `dual` 这条路径上是消息、编号、长度。
- `fw_metadata.traced_tangents` 描述追踪反向需要传入的上游量。对这里的标量损失，先给反向留一个标量的位置。
- `create_joint` 组织联合调用。下钻到[生成反向关系的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L384-L416)，能看到 `torch.autograd.grad` 如何带着筛选过的输入与上游量进入计算。再查[追踪图的入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture.py#L75-L103)，这次跟踪的是算子级工作。

![图 14-6　从外层两个函数体到同一份联合程序。沿长度表这一条边找，谁第一次把它和平方损失的反向放在一起](figures/joint.svg)

把真正送到分区器的 `joint.code` 删去释放局部引用的语句，先在纸上恢复下面的依赖。括号里的 $g$ 是未来有人交来的那一个标量。

```text
x, i  → 开四行零表 → index_add → Y → 平方 → 总和 L
                                  ↓
g     → 扩到四行两列 ──────────→ 乘以 2Y → dY
n     → 按条数展开 → idx ─────────────────→ 读 dY 的行 → dx
```

原件里 `pow_1` 和 `pow_2` 分别带指数 2 和 1。后者来自平方的求导规则，此时仍以计算节点的形式出现。上游标量 $g$ 也还在。如果把前向的一次 `sum` 当成“反向一定用 1”，就不能解释换个外部权重时为何依然正确。

```python
from subject import fixture, dual
import torch
x,i,n = fixture()
y = dual(x.requires_grad_(),i,n)
dx, = torch.autograd.grad(y,x,torch.tensor(-.5))
assert dx.tolist() == [[-2.,1.],[-2.,-6.],[-2.,-6.]]
```

观察 `idx` 的所有祖先。它只需 `n` 和消息数，都在前向可得。对比 `dx`，必须等到知道 $g$。前者原来写在反向，但没有在数值上等待未来的请求。**可移动的理由在输入依赖里，是否值得移动则要到下一节才知道。**

<a id="s14-2-3"></a>

### 14.2.3　为什么分区器还要问前向有几个输出

我们知道 `dual` 只有一个 Python 返回值。打开 [AOT 调用分区函数的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_compile.py#L1584-L1616)，却发现 `num_fwd_outputs` 的计算还包含需要恢复的输入修改、中间基底、随机状态和效应标记等项。工程师在读这段代码时最值得做的一件事，是自己制造一项可以从图外观察到的修改。

[两个对照](lab/subject.py)都以 `direct` 为基础。`inplace` 在函数内部先造零表，再调用 `y.index_add_`。函数返回后调用者没有单独持有这份零表。`report` 新增调用者传入的缓冲区 `out`，要求在训练程序返回时把当步四行结果写进去。它的 Python 返回值依然只有一个损失。试着预测下面的两个读数。

```python
from subject import fixture, report
import torch
x,i,n = fixture()
out = torch.full((4,2),99.)
fn = torch.compile(report, backend="aot_eager", fullgraph=True, dynamic=False)
loss = fn(x.requires_grad_(),i,n,out)
assert loss.item() == 45 and out.tolist() == [[2.,-1.],[0.,0.],[2.,6.],[0.,0.]]
loss.backward()
assert x.grad[-1].tolist() == [4.,12.]
```

原始 Dynamo 图里 `inplace` 的 `index_add_` 经过函数化处理，在本次联合图变成了返回新值的 `aten.index_add.default`。这样做便于把“更新前”和“更新后”作为两条不同的依赖交给后续优化。[输入变更的包装](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L104-L143)与[联合函数化](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/graph_capture_wrappers.py#L758-L792)还要维持外部可见的语义。

看 `report` 的 `cut` 试验。分区后的前向里能找到 `clone` 和函数式 `copy`，返回顺序为 `(copy, sum_1, primals_2, index_add)`。传给分区器的前向输出数从一变成二。第一个位置要交给包装层，用于履行对调用者的写入承诺，第二个才是损失。查[运行时的回写路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L412-L443)与原件里的 `after_copy`，原来全是 99 的表确实改变了。

![图 14-7　第一种修改只影响局部表，第二种在 Python 返回后仍能观察。分区器需要替后者留出一个出口](figures/effects.svg)

如果有人从最末一行开始，把所有“用户没要”的返回值都删掉，反向可能丢掉材料，甚至用户自己会继续读到一张旧的报告表。优化外部写入前，至少确认哪一个返回槽位负责它，哪个包装在什么时候兑现。

<a id="s14-2-4"></a>

### 14.2.4　同一块存储可以领两份差事

再来一次。`simple` 让用户同时拿到损失和四行汇聚值。仍用双表实现。展开[实际交接](lab/README.md#data-split-json)的第一次执行。每份原始请求开始时，按输入顺序给存储编号，再给本次仍在使用的新存储接着编号。日志只抄元数据，不额外持有张量。

|返回位置|`simple` 返回名|本次存储编号|要向谁交付|
|---|---|---|---|
|0|`sum_1`|3|训练循环|
|1|`index_add`|4|还要读节点值的用户|
|2|`index_add`|4|平方损失的反向|
|3|`repeat_interleave`|5|回读梯度的反向|

第 1 与第 2 个位置指向同一份 $4\times2$ 的 FP32 表。两个位置合计写着 64 字节的逻辑内容，实际共享 32 字节存储。去掉一个消费者，只有另一个也不再需要它，或者可以另找来源，存储寿命才有机会缩短。这个区别还会反过来影响你是否值得重算。

![图 14-8　按返回槽位数一遍，再按存储数一遍。用手遮去反向的那条边，用户仍在读哪一块](figures/alias.svg)

<details>
<summary>对照例题 · 按槽位与按存储分别求和</summary>

| 条件 | 结果与判断 |
|---|---|
| 前向 同时交出节点表 | 返回存储编号 \[3, 4, 4, 5\]。 4 个位置，合计 92 B。去重后 3 块，合计 60 B。此处含用户输出。 |
| 前向 写外部缓冲 | 返回存储编号 \[4, 5, 1, 6\]。 4 个位置，合计 92 B。去重后 4 块，合计 92 B。此处含用户输出。 |

</details>

`split.py` 用 `_cdata` 区分这里同时存活的底层存储，只适合这个版本的局部诊断。它不能跨请求标识身份，也不能用来推测设备物理地址。存储视图还可能只引用一小段内容，却让一整块更大的基底继续存活。第 7 章用保存钩子查过这类现象。现在多了一种查法，在两个编译好的函数之间，拿输出元组的每个位置去对反向参数表。

最后回到最初那条 `dual`。框架若按普通分区交出 `(L,n,Y)`，反向再拿长度生成编号。若改成 `(L,Y,idx)`，反向只要按编号读行。前面已经证明这两个接口在正确输入上都讲得通。下一步暂时把求和、平方、错误检查都固定，只让一个选择变化。**哪一份整数值得越过前后向的分界？**

<a id="s14-3"></a>

## 14.3　旁听一次真实的最小割

<a id="s14-3-1"></a>

### 14.3.1　先把两个方案的存储账分开

请在桌上摆三张纸。第一张写 `x`，第二张写 `i`，第三张写 `n`。假定数据入口还持有这三张纸，直到训练步结束。编译器现在说要为反向保留 `n`。你是否必须另抄一份？只要内容不变，交出一个引用就够了。

[普通分区器](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1013-L1044)尝试保留接近原程序前后向的划分。在主例第一次执行中，`n` 的存储编号为 2，前向第二个返回对象的编号也是 2。换成[最小割分区器](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2930-L2956)，返回改成 `Y` 和已经展开的 `idx`。把损失这个公共输出先拿开，按返回给反向的量逐项计算。

|选择|越过分界的有效内容|合计|扣去原有输入后，新留下的存储|
|---|---|---|---|
|普通分区|段长 $4\times8$ 字节，汇聚表 $4\times2\times4$ 字节|64 B|32 B|
|最小割|汇聚表 32 字节，展开编号 $3\times8$ 字节|56 B|56 B|

![图 14-9　上半图数交付内容，下半图数原有输入之外新持有的区域。哪种方案更小会随口径改变](figures/account.svg)

少传了 8 字节的逻辑内容，却多留了一块 24 字节的存储。这个看似矛盾的读数，来自原有输入的寿命。若调用方在前向后立刻释放 `n`，原方案继续持有的 32 字节就不能再从成本中轻易扣掉。若 `n` 本身来自更大的视图，还要查那份基底。反过来，若长期缓存的拓扑对象里已经有合法的 `i`，直接借用它，同样能让反向只读三个编号。

此外，有人说提前算出 `idx` 免掉了一次重复计算。请在两份图里各数一遍 `repeat_interleave`。普通分区在前向零次、反向一次，最小割在前向一次、反向零次。两者合计都只有一次。若这一步随后取消了反向，提前算出的那一份甚至没有消费者。先把**计算移到哪儿**与**整次请求做了几遍**分开。

<a id="s14-3-2"></a>

### 14.3.2　用一条路说明何为割

下面这幅图值得自己画。最左放一个源点，代表前向必须能取得的东西，最右放一个汇点，代表反向要完成的事。它们是分区器构造的辅助顶点。把每个可能留给反向的值拆成一个入口和一个出口，中间用一条可以付费切开的边连接。沿原始数据依赖，把生产者的出口接到消费者的入口。

从 `n` 到 `idx` 再到读行，这条路可以在两处交接。若在 `n` 处切，反向收到段长，自己展开。若在 `idx` 处切，前向要负责展开并留下结果。原始依赖线禁止随便切，否则可能把使用者放在反向，既没有为它保存输入，也没有安排重新生成。在辅助图里，禁切用无穷大的容量表示。

![图 14-10　依次划掉两条标价边中的一条。无限容量的边只给出不能违反的依赖，不代表实际传输无限字节](figures/network.svg)

这就是本章需要的最小割。将顶点分成两侧，源点留在左边，汇点留在右边。把**从左侧通到右侧**的边的容量相加，寻找总价最低的一种分法。方向不能省略。在这张辅助图上，源点到汇点的每条路径都得有地方付费。除开整数路径，还有从 `Y` 到平方导数、再到 `dY` 的路径。只为整数付钱，仍然没交代梯度的数值从哪里来。

去读 [solve_min_cut 的建边逻辑](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1972-L2024)。必须在反向一侧的节点与汇点相连，原始输入等受约束的节点接到源点。普通候选按 `节点名_in → 节点名_out` 记录容量，随后到使用者的边赋无穷大。若计算必须留到反向、涉及随机性或不能随意重放，还要看当次的约束。这个模型把允许的选择范围先固定下来。

[真正求解与还原节点的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2146-L2171)调用 NetworkX 的 `minimum_cut`，然后沿分界取出节点名，按原图顺序整理要保存的集合。[分区后续](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L3001-L3042)再从联合表示提取两个可执行的程序。现在有了插探针的位置。抓住求解前的边和求解后的两侧集合，就能检验最后的返回元组究竟为何长成这个样子。

<a id="s14-3-3"></a>

### 14.3.3　取出一张真正进入求解器的网络

[记录器](lab/split.py)只在一次分区的作用域内包装 `minimum_cut`。先调用真实求解，再复制边的起点、终点和容量，保存源侧成员。图原样返回给调用者。试着不读记录里的 `selected`，自己从属于哪一侧来恢复它。

```python
import json
from pathlib import Path
d = json.loads(Path("work/first/split.json").read_text())
net = d["dual"]["cut"]["networks"][0]
left = set(net["source_side"])
paid = [(a,b,c) for a,b,c in net["edges"] if a in left and b not in left]
print(paid)
assert all(c != "inf" for a,b,c in paid)
assert sum(c for a,b,c in paid) == net["value"] == 61
```

读到两条跨边。`index_add_in → index_add_out` 是 35，`repeat_interleave_in → repeat_interleave_out` 是 26。把全图中与这两条路无关的部分略去，就得到图 14-10 的两条路径。还有一条备选 `primals_3_in → primals_3_out`，价格也是 35。沿联合图的占位符回查，`primals_3` 对应 `n`。

这些数和上一页的 32 与 24 有一点差距。去看[节点估价函数](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L1906-L1940)。先按大小估计，再考虑距离反向的远近，结果取整。对估计可以免于物化的值，保存可能额外引入一次写回和一次读取，这个版本在对应路径上还会加倍。输入、视图、符号和静态寿命参数有单独条件。对这三个具体候选，记录里的价格可以用以下两步重现。

```python
for size in (32,24,40):
    print(size,int(size*1.1))
```

得到 35、26、44。此处使用的是距离因子的最低档，不能给其他所有节点都乘一次 1.1。只看辅助图中 `pow_1` 的大数就能发现不同。更重要的是，35 的单位是本次选择中的代价权重。它没有测过一次显存事务，也没有包含 Ascend 上某一重载能否转换的信息。

![图 14-11　保留汇聚值的 35 是两条方案都要支付的部分。整数路径选 26 加到 61，选 35 加到 70](figures/capacity.svg)

<a id="s14-3-4"></a>

### 14.3.4　强制它走另一条路，检查为什么会变

只看到选中 26 还不够。也许保存段长在这套约束下压根不可行。我们可以在一份网络副本上把目标边的入口钉在源侧、出口钉在汇侧。方法是从源点向入口加一条无穷容量的边，再从出口向汇点加一条。任何有限割都只好把这条候选边放在分界上。其余节点仍由求解器自由选择。这给出的是**强制采用该候选时的最低总价**。

[对照程序](lab/cost.py)保存了 31 组试验。要避免根据某次输入值判断，程序用统一的生成方式分配消息，不要求每一行的活跃分布与 `tail` 相同。下面只取四个节点、宽度二、64 位整数的前几份。

```python
import json
from pathlib import Path
from cost import force
runs = json.loads(Path("work/first/cost.json").read_text())
for r in runs[:4]:
    net = r["networks"][0]
    a = force(net,"primals_3")
    b = force(net,"repeat_interleave")
    print(r["e"],a["forced_total"],b["forced_total"],r["location"])
```

|消息数 $E$|强制存段长|强制存展开编号|本次实际展开位置|
|---|---|---|---|
|2|70|52|前向|
|3|70|61|前向|
|4|70|70|前向|
|5|70|79|反向|

四条消息两种选择同价。可以解释为什么选前向**也是**最低价，不能要求另一个求解实现一定打破平局选同一边。第五条把展开结果撑到 40 字节，整数部分权重 44，超过了段长的 35。观察到的切换由完整的辅助网络支持。它仍然只解释这一个版本和这组依赖。

![图 14-12　两条总价曲线相交。沿横轴从 3 走到 5，再回到 3，给段长添一位反向读者](figures/cross.svg)

<details>
<summary>对照例题 · 强制切开另一条边</summary>

| 条件 | 结果与判断 |
|---|---|
| 消息数 3，段长另有反向读者 关 | 强制存段长 70，强制存编号 61。 实际在前向展开。新增存储 56 B，逻辑保存 56 B。 |
| 消息数 2，段长另有反向读者 关 | 强制存段长 70，强制存编号 52。 实际在前向展开。新增存储 48 B，逻辑保存 48 B。 |
| 消息数 3，段长另有反向读者 开 | 强制存段长 70，强制存编号 96。 实际在反向展开。新增存储 32 B，逻辑保存 64 B。 |

</details>

添一位读者的试验更有辨识力。增加一个长度为四的可训练向量 $w$，初值全零，在原损失上加 $\sum_r n_r w_r$。损失值没动，消息梯度没动，对 $w$ 的梯度却恰好需要每个原段长。此时让 $E=3$，再去求同样两次强制割。

普通候选保留 `n`，两位使用者共享它，总价仍为 70。强制提前展开，原段长也不能丢，最低价成了 $35+35+26=96$。最小割把展开退回反向。看[这组原件](lab/README.md#data-cost-json)的 `bonus` 和 `dw`，可以逐行验证新增读者确实接到了长度。没有任何尺寸变大，只增加了一项求导需求，刚才关于“三条消息提前算更好”的结论就得撤回。

<a id="s14-3-5"></a>

### 14.3.5　预算调到零，还会有东西留下来吗

[激活预算的处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/partitioners.py#L2468-L2506)给了一个极端控制。当前内部配置里预算为 1 时，可以取运行代价导向的切割。为 0 时，这条逻辑直接返回输入集合。本试验里后者没有调用网络求解器。保存清单是 `x,i,n`。它们分别为 24、24、32 字节，合计 80 字节，比前面的两份清单还长。可是没有一份是新增的中间存储。反向连四行汇聚都得重新计算。

这才是一个真正的重算例子。你可以在前向和反向里各找到一次产生汇聚值的工作。至于用户实际会看到多少额外计算，还取决于融合、分配、读写和原本就要保留的输入。预算数值也不是某张卡允许使用的 HBM 百分比。[开发者对最小割的原始讨论](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467)特别值得读的部分，正是把融合后可能节约的读写放进选择里。

现在请把已下的结论限定清楚。我们解释了对**这份未分解的联合程序**，为什么会在前向多出一条重复索引。换成常用的 Inductor，交给求解器的究竟还是不是这张图？带着那个会报错的短表再走一次，答案会比只看正常请求更清楚。

<a id="s14-4"></a>

## 14.4　保留同一个分区器，为什么异常却消失了

<a id="s14-4-1"></a>

### 14.4.1　一个可以推翻原解释的现象

回到 `short`。实际消息有三条，段长为 $[1,0,1,0]$。上一节预测，既然重复编号被移到前向，长度错误也应该在前向发生。请打开[完整的 CPU 后端记录](lab/README.md#data-lower-json)，看 `dual3` 最后一次调用。返回的损失为 45，第三行梯度为 $(0,0)$。前向和反向都没有向调用者报告长度错误。

|实现|发送这份错误输入后|第三行消息梯度|
|---|---|---|
|立即执行，原生按值展开|请求反向时异常|未交付|
|普通分区，执行原始算子图|请求反向时异常|未交付|
|最小割分区，执行原始算子图|请求前向时异常|未交付|
|完整 CPU Inductor|两段都返回|$(0,0)$，与原编号不符|

一名工程师提出，是不是最小割漏掉了检查？另一名工程师认为，程序在编译之前就用一串更简单的操作实现了重复索引，那串操作不再要求原来的前提成立。两种解释都需要额外试验。只比较表格的最后两行，发生变化的因素太多。

![图 14-13　将改写操作和选择切口作为两个独立开关。四格共用同一份输入和同一个执行回调](figures/factor.svg)

<details>
<summary>对照例题 · 只改分区器或分解规则</summary>

**最小割 关，启用单项分解 关**

反向发生异常。 前向运算 aten.new\_zeros.default → aten.index\_add.default → aten.pow.Tensor\_Scalar → aten.sum.default

**最小割 开，启用单项分解 关**

前向发生异常。 前向运算 aten.new\_zeros.default → aten.index\_add.default → aten.pow.Tensor\_Scalar → aten.sum.default → aten.repeat\_interleave.Tensor

**最小割 关，启用单项分解 开**

最后梯度 \[0, 0\]，错误未被拒绝。 前向运算 aten.new\_zeros.default → aten.index\_add.default → aten.pow.Tensor\_Scalar → aten.sum.default

**最小割 开，启用单项分解 开**

最后梯度 \[0, 0\]，错误未被拒绝。 前向运算 aten.new\_zeros.default → aten.index\_add.default → aten.pow.Tensor\_Scalar → aten.sum.default → aten.cumsum.default → aten.arange.default → aten.searchsorted.Tensor → aten.clamp.default

</details>

这里先划一条边界。按值重复的真实计数之和应当与给定长度相等。我们故意交入不满足前提的参数，研究它会暴露在哪里。这种探测可以发现程序依赖了一条脆弱的错误路径。它没有证明合法输入上的梯度实现有错，也没有赋予错误输入一种可供应用使用的结果。

<a id="s14-4-2"></a>

### 14.4.2　把一个原语拆成四个可验算的动作

[Inductor 的编译入口说明](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2626-L2643)把训练路径中的工作拆开。先看[选择分解表的地方](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2658-L2668)，再看[联合图处理和分区](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/compile_fx.py#L2173-L2204)。分解把一种操作改写成几个更基础的操作。只要选择集合发生变化，后来交给分区器的候选也会变。

定位到 [repeat_interleave_Tensor](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_inductor/decomposition.py#L1194-L1214)。这条规则先查编译期调优配置、`output_size` 是否为已给出的具体整数、设备和输入类型等条件。接着做前缀和、构造连续位置、右侧查找和上界限幅。为什么这能展开编号？拿一条合法输入走一遍。

```python
import torch
def expand(n,e):
    end = n.cumsum(0)
    pos = torch.arange(e)
    raw = torch.searchsorted(end,pos,right=True)
    return end.tolist(),raw.tolist(),raw.clamp(max=len(n)-1).tolist()
for v in ([1,0,2,0],[1,0,1,1],[1,0,1,0]):
    print(v,expand(torch.tensor(v),3))
```

累加段长得到各行的**右端点**，不包含本行的最后边界。对于位置 $e$，从左向右找第一个严格大于 $e$ 的端点，端点的编号就是行号。为什么用严格大于？设位置为 1，前两个端点都等于 1，第一行区间已经结束，中间的空行也不能接收它。要越过两项相等的端点，才到第三个端点 3。读出的是行号 2。

|段长|右端点|查询 0、1、2 得到|限幅后|
|---|---|---|---|
|$[1,0,2,0]$|$[1,1,3,3]$|$[0,2,2]$|$[0,2,2]$|
|$[1,0,1,1]$|$[1,1,2,3]$|$[0,2,3]$|$[0,2,3]$|
|$[1,0,1,0]$|$[1,1,2,2]$|$[0,2,4]$|$[0,2,3]$|

![图 14-14　对位置 2 找严格更大的右端点。短表里四个端点都不够大，查到的插入位置落在表尾之外](figures/upper.svg)

<details>
<summary>对照例题 · 沿右端点查一项</summary>

| 条件 | 结果与判断 |
|---|---|
| 段长 short，消息位置 2 | 在 \[1, 1, 2, 2\] 中找第一项大于 2 的位置。 插入位置 4，限幅后 3。原来的计数没有覆盖这个位置。 |
| 段长 tail，消息位置 2 | 在 \[1, 1, 3, 3\] 中找第一项大于 2 的位置。 插入位置 2，限幅后 2。仍需核对消息归属。 |
| 段长 short，消息位置 0 | 在 \[1, 1, 2, 2\] 中找第一项大于 0 的位置。 插入位置 0，限幅后 0。仍需核对消息归属。 |

</details>

第三行没有任何一个端点大于 2。查找给出插入位置 4，限幅使它变成 3。第二行原本就算出了 3。两份完全不同的问题，最后都让反向去读节点 3。那里是零，于是得到同一个错误答案。第 13 章强调过，地址安全和准许提交是两件事。这次限幅是底层实现的一部分，调用者更不能指望它替自己发现坏数据。

<a id="s14-4-3"></a>

### 14.4.3　每次只拨一个开关

为避免把本地代码生成也引进来，我们仍让两侧编译器返回原样执行图的函数。分别选择普通分区和最小割。在每一个选择下，给 AOT 后端传空分解表，或只传上面那一条规则。查看[干预程序](lab/decompose.py)及[原件](lab/README.md#data-decompose-json)。

```python
import json
from pathlib import Path
table = json.loads(Path("work/first/decompose.json").read_text())["intervention"]
for policy in ("default","cut"):
    for enabled in (False,True):
        z = table[f"{policy}3-{enabled}"]
        r = z["attempts"][-1]
        print(policy,enabled,r["stage"],r.get("dx"))
        print(z["graphs"]["fw"]["ops"])
```

不开分解，两格分别在反向、前向停止。打开分解，两格都返回同一个错误梯度。看 `default3-True`，四个动作都在反向。再看 `cut3-True`，四个动作都到了前向。连 C++ 代码都还没生成，就能复现原来的差异。对于这份请求，**保留原语时，分区能改变错误出现的时刻。换掉原语实现时，连这项错误是否可见都会变。**

这种控制变量的办法可以带回团队。把后端报告缩到一项操作，仍保留上游实参、前提和第一个能检查结果的使用者。若只要切换一个重载的分解就能改变结果，分解维护者现在有了足够小的复查入口。接入方则可以立即修复自己依赖未验证长度的问题，两项工作没有依赖关系。

<a id="s14-4-4"></a>

### 14.4.4　为什么在反向又见到一次原语的名字

下钻[生成代码采集器](lab/lower.py)。对合法 `tail` 先预热，再另跑一次。标出进入每侧的外部调用和包装返回值。这里的三条和五条消息分别编译，不能把两张图的缓冲编号连起来。

|信号|三条消息|五条消息|
|---|---|---|
|前向执行前缀和|有|有|
|前向执行位置查找|有|无|
|前向交给反向的整数结果|三项查找结果|四个右端点|
|反向执行位置查找|无|有|
|反向读梯度行|有|有|

三条的前向先调用 `aten.cumsum.default`。随后一段生成代码造出三个连续位置，再调 `aten.searchsorted.Tensor`，返回的查找表通过 `buf7` 交出去。后面的求和与损失另有一次生成调用。在[事件记录](lab/README.md#data-lower-json)里，可以分别找到这四次进入。反向的生成函数名又带上 `repeat_interleave`。到函数体里看，读取编号后仍有一次和 3 取较小值的动作，后面才是合法地址检查与读行。**操作名可以留在两边，而查找只发生了一次。**

![图 14-15　沿生成程序里的整数缓冲读。三条时交过去的是查找结果，五条时交过去的是端点表](figures/lowering.svg)

为什么 `cut3-True` 的图里连限幅都在前向，独立编译的包装却把它放到反向读取附近？两者的观测点和完整优化过程不同。前一个试验只开启了一项分解。后一个还要做联合图和代码生成期间的优化。可以从包装和计算体确认实际位置，也可以用单项试验证明分解足以改变错误表现。若想点名哪一道后续优化把限幅移动了，还得让连续各轮的图都留下来。这里不靠一次前后截图给某个优化过程定责。

五条时，前向包装直接交出四个右端点。后半段现在要造位置、查找、限幅、读行。[五条消息的干预记录](lab/README.md#data-decompose-json)也能看到最小割在前向留下 `cumsum`，把 `searchsorted` 放到反向。一个原语内部出现了新的分界，这个候选在未分解的图里根本不存在。

![图 14-16　依次查进入分区器的图、分区结果、生成包装和执行事件。给每一项证据标出它还回答不了的问题](figures/ladder.svg)

可以向维护者写出第一份处置意见了。保留正确输入、主动拒收短表和错表、以逐消息梯度审计所有路径。暂缓把重复编号一律钉在反向的请求。它既不能阻止错误归属，也不能保证某项底层检查永远存在。下一步，如果真正的目的在于节约内存，请把注意力移到比三项编号大得多的一张边特征表上。

<a id="s14-5"></a>

## 14.5　省下一张表，能省下峰值吗

<a id="s14-5-1"></a>

### 14.5.1　把一项真实的训练选择缩到一张边表

在 NVIDIA PhysicsNeMo 的 MeshGraphNet 处理器里，[配置分段的实现](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L417-L439)用处理层数和指定段数生成起止位置。[执行时](https://github.com/NVIDIA/physicsnemo/blob/152ce8b5c6eda3c66f9a682811c5527c54e6ad78/physicsnemo/models/meshgraphnet/meshgraphnet.py#L503-L517)沿这些段传递边和节点特征，并通过选定的检查点函数调用段内计算。模型作者知道哪一段能再次调用，也知道一张图可能容不下所有层在前向留下的内容。编译器则能深入到每个段内，重新选择哪些中间值值得跨时间保留。两层都在管内存，看到的可选项不同。

本节固定 512 个节点、8192 条消息，每个节点收到 16 条。每条消息只有一个标量输入，每个输出通道有一个参数，宽度为 32。在边上生成非线性特征，再沿用前面的按行求和与平方损失。训练步要交出损失、全部边输入的梯度和全部通道参数的梯度。没有把参数更新、读盘或生成拓扑混入这项工作。

```python
from budget import inputs, gate
from subject import direct
import torch
x,w,i,n = inputs()
h = gate(x,w)
loss = direct(h,i,n)
dx,dw = torch.autograd.grad(loss,(x,w))
print(h.shape,h.numel()*h.element_size(),dx.shape,dw.shape)
```

[特征函数](lab/budget.py)先求 `q = sin(x*w)`，再求 `tanh(q+.25*q.square())`。一列 $x$ 和一行 $w$ 经广播得到的每一张边表，都有 $8192\times32$ 个 FP32 元素，恰好 1 MiB。汇聚后的节点表只要 $512\times32\times4=65536$ 字节，即 64 KiB。**两份小输入能生成一整张大表，反向再利用它的机会和重新得到它的成本，都集中在这里。**

![图 14-17　把每条边的一列扩成 32 列，再收回 512 行。哪一条线适合成为一段可重新执行的边界](figures/gate.svg)

<a id="s14-5-2"></a>

### 14.5.2　把模型和编译器的选择分开试

先读下表。每个名字最终调用的还是同一个非线性函数和同一项汇聚。`full` 的含义是把整个函数交给编译，是否保存所有中间值由编译器决定。

|名字|把哪一段交给谁|希望从对照中查明什么|
|---|---|---|
|`eager`|全程按普通自动微分执行|按默认规则留下了哪些表|
|`checkpoint`|只对边特征函数用非重入检查点|重跑边函数能释放多少内部量|
|`small`|边函数仍立即执行，只编译汇聚和损失|缩小区域能否保住吞吐|
|`full`|整个前向交给 CPU Inductor，采用这次的默认预算|分区和融合一起能走多远|
|`low`|相同运算与后端，将内部激活预算设为 0|只留输入有什么额外代价|

[PyTorch 检查点文档](https://docs.pytorch.org/docs/2.10/checkpoint.html)中的非重入模式能在反向需要相应张量时重新执行一段前向，并可在所需值已得到时提前停止。这里显式传 `use_reentrant=False`。它能影响段内为反向保存的量，但 `gate` 返回的边表已经交给下一段。若下一段要为自己的反向留住它，仅在 `gate` 内部设检查点能不能删掉这个引用？

沿着 [JAX 的重算教程](https://docs.jax.dev/en/latest/gradient-checkpointing.html)也能练习同一判断。先列出为求导留下的剩余量，再问对哪一个函数施加 `checkpoint` 会改变这份清单。若一份值在所选函数外又被需要，移动函数边界和更换保留策略是两种不同的试验。这里不把另一套系统的结果移作本机测量。

<a id="s14-5-3"></a>

### 14.5.3　先数记录，再数存储，最后数同时活着的量

我们做了三次分开的观察。第一遍沿用第 7 章的 `saved_tensors_hooks`，登记每一次保存的大小、底层存储和读取序号。日志只保存描述，不让日志多持有一份张量。第二遍撤掉保存钩子，用 CPU 分配事件恢复从进入前向开始的增量。第三遍撤掉两者，再计时。在[两轮记录](lab/README.md#data-budget-json)里可以分别找到 `saved`、`profile` 和 `us`。

先按保存位置求和，再按同一次执行的存储编号去重，并减去调用前已经持有的输入。取第一进程的读数，单位都是字节。后两列是从同一基准出发的分阶段增量峰值。

|策略|逻辑保存量|其中新增且去重的存储|前向增量峰值|反向增量峰值|
|---|---|---|---|---|
|`eager`|4,358,272|3,211,264|4,194,316|7,340,040|
|`checkpoint`|1,212,544|1,114,112|3,150,796|7,345,096|
|`small`|3,309,696|3,211,264|4,194,316|7,340,040|
|`full`|163,968|65,536|65,540|1,147,016|
|`low`|98,432|0|65,540|1,147,016|

来看第一行的差额。保存记录中形状为 $[8192,32]$ 的条目有四个，存储编号分别为 4、5、6、6。最后那一块被两个保存位置共同引用。新增存储是三张边表和一张节点表，即 $3\times1048576+65536=3211264$。改为 `small` 后，重复的引用少了一份，存储仍是那四块。**只看逻辑保存量，会误以为已经释放了一整张边表。**

![图 14-18　底层存储编号相同的两笔记录合并画。再从图中拿去调用前已经存在的输入](figures/held.svg)

<details>
<summary>对照例题 · 辨别哪一份保存真的占用新空间</summary>

| 条件 | 结果与判断 |
|---|---|
| 策略 eager | 保存时的存储编号 \[1, 0, 4, 5, 6, 2, 6, 7\]。 有效内容 4,358,272 B。扣去重复与已有输入，新增 3,211,264 B。 |
| 策略 checkpoint | 保存时的存储编号 \[4, 0, 1, 2, 5, 6\]。 有效内容 1,212,544 B。扣去重复与已有输入，新增 1,114,112 B。 |

</details>

`checkpoint` 还剩一张边表，正好是上一小节提出的外部使用者问题。重新执行会在反向再次用到空间。检查点把前向压力降下来了，整步最高的那一刻却没有随之降低。如果你面临的是反向时的内存不足，只读第一阶段的报表可能会提出错误的修复。

<a id="s14-5-4"></a>

### 14.5.4　沿一次分配的出生和释放手算峰值

用最小的两张记录复核最后两行。`profile.delta` 中的正数表示这次分配，负数表示释放。调用前已经存在的模型输入和运行环境算作共同基线。走过前向和反向的交界时，**不要把当前总量清零**。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/budget.json").read_text())["records"]
for k in ("full","low"):
    live = 0
    for phase in ("forward","backward"):
        high = live
        for tag,change in z[k]["profile"]["delta"]:
            if tag == phase:
                live += change
                high = max(high,live)
        print(k,phase,high,live)
    assert live == 32900
```

`full` 结束前向时持有 65,540 字节。节点表占 65,536，损失占 4。反向出现另一个 4 字节标量、一份 1,048,576 字节的边缓冲，以及 32,768 和 128 字节两份梯度。它们同时存在的时刻合计

$$
65\,540+4+1\,048\,576+32\,768+128=1\,147\,016.
$$

`low` 在前向结束前已经释放节点表，只留下 4 字节。到反向，除了另一份标量，又申请了 65,536 字节。后面三个分配的大小完全一样，峰值也就一样。反向末尾还活着的 $4+32768+128=32900$ 字节，恰好对应要交给调用者的三份结果。

![图 14-19　按原始事件顺序累加，两条折线在交接处相距 64 KiB，反向最高处重合。横向间隔不表示经过时间](figures/peak.svg)

<details>
<summary>对照例题 · 沿分配与释放事件移动</summary>

| 条件 | 结果与判断 |
|---|---|
| 策略 full，经过的事件数 3 | 已过 3 / 9 项。反向增减 4 B。 当前 65,544 B，最高 65,544 B。 |
| 策略 low，经过的事件数 3 | 已过 3 / 11 项。前向增减 -65,536 B。 当前 4 B，最高 65,540 B。 |
| 策略 full，经过的事件数 11 | 已过 9 / 9 项。反向增减 -4 B。 当前 32,900 B，最高 1,147,016 B。 |

</details>

[独立的生成程序记录](lab/README.md#data-remat-json)还给出一层证据。`full` 的反向调用已有三角函数和非线性求导工作，`low` 的反向多出开零表和按编号累加的工作。进入包装函数可找出那份新增的 $[512,32]$ 分配，再进入生成体确认归约。两条路径各自的反向只有一次主要生成调用，这一差异仍完全可能发生。

这些峰值是本机构建中 CPU 分配器报告的张量内存事件增量。它们不能覆盖所有进程内存、库内部临时区、设备保留池和编译期间的内存。也不能仅凭一条等高的曲线断言低预算没有价值。若在前向结束和反向开始之间，另有几批请求在同时等待，那段时间少保留的 64 KiB 就会反复出现。现在的实验只允许同时有一份这样的请求。

<a id="s14-5-5"></a>

### 14.5.5　把五条路径放回同一次训练请求

计时固定一个 aarch64 CPU 核和单线程，使用相同输入、输出和参数。五轮预热后取 41 轮，每轮随机排列各策略。构造函数、诊断钩子和答案比较都在计时外，前向和求两份梯度在计时内。每次都和同一立即执行参照逐元素比，使用相对容差 $3\times10^{-5}$ 与绝对容差 0.003。首轮完整编译的损失绝对差约 0.00342，通道参数梯度最大绝对差约 0.01117。命中的是逐元素的绝对加相对容差，不能宣称结果完全相同。训练任务若对误差更敏感，要带着自己的质量门槛重跑。

|每步微秒中位数|[进程一](lab/README.md#data-budget-json)|[进程二](lab/README.md#data-budget-json)|
|---|---|---|
|`eager`|3641.10|3544.99|
|`checkpoint`|5334.38|5178.65|
|`small`|3319.54|3236.51|
|`full`|6188.14|6123.18|
|`low`|7494.27|7491.72|

先在每轮拿 `low` 减 `full`，差值中位数为 1349.00、1354.13 微秒。多算一遍归约，前后向交接处少了存储，单步峰值却没有下降。若预算能容纳立即执行的峰值，`small` 值得优先比较。若限定本试验口径的峰值在 2 MiB 以下，只剩两种完整编译方案，在它们中优先选 `full`。这两次选择使用的是同一张表，只改了任务必须满足的约束。

![图 14-20　同时读峰值与整步时间。用一条 2 MiB 预算线划去不可选方案，再在剩余方案内比较](figures/frontier.svg)

第一次进入要另算。[计时脚本](lab/budget.py)还给每种方案单起进程，用独立 Inductor 缓存目录，把构造、首次前向、首次反向和 Dynamo 的编译指标分列。`full` 第一进程构造约 282 毫秒，首次前向 5.239 秒，首次反向 0.774 秒。对应的两份编译时长记录约为 5.231 和 0.765 秒，包含在调用墙钟窗口中，不能再加上去。另一进程首次前后向约 5.106 和 0.796 秒。进程启动和导入早于计时，系统文件缓存未清空。

把这份评审带到更大的任务时，至少要保留当次预算下的最强对照。[激活重算方法概览](https://pytorch.org/blog/activation-checkpointing-techniques/)中还有只对选定操作保留结果的思路。如果实测大部分代价集中在某一不可便宜重建的操作上，可以让它留在分界处，只重算附近的逐点操作。若新增检查和读写已经超过节约的成本，就不应仅因保存清单变短而接受改动。

<a id="s14-5-6"></a>

### 14.5.6　还有一种代价，在内存图里完全看不到

让消息经过一段非重入检查点，前向仍按 `tail` 的 $[0,2,2]$ 投递。反向尚未开始，求解器已发布下一版合法网格 `last` 的 $[0,2,3]$。检查点内部若每次都去取“当前版”，会发生什么？

```python
from version import run
for mode in ("plain","latest","snapshot","guarded"):
    r = run(mode)
    print(mode,r["watch"],r.get("dx",r.get("error")))
```

查[重放代码](lab/version.py)。两版都是长度 3 的整数表，消息值没有变。`latest` 的访问记录却是两行不同的编号。损失仍为 45，第三条消息梯度再次成了零。`snapshot` 把旧版绑定到这一步的重放范围，读到两次 $[0,2,2]$，正确返回 $(4,12)$。`guarded` 核对令牌，在第二次读取前拒绝了过期请求。

![图 14-21　两张各自合法的网格叠在同一训练步上。追到首次分叉的读取，看看能不能在那以前绑定一份快照](figures/stale.svg)

<details>
<summary>对照例题 · 允许发布下一版后，重放怎么办</summary>

| 条件 | 结果与判断 |
|---|---|
| 读取方式 随时取最新 | \[0, 2, 2\] → \[0, 2, 3\]。损失 45。 最后一条梯度 \[0, 0\]。 |
| 读取方式 固定快照 | \[0, 2, 2\] → \[0, 2, 2\]。损失 45。 最后一条梯度 \[4, 12\]。 |

</details>

为什么检查点没报告第二张表变了？[当前默认元数据提取器](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L1063-L1076)关心的是形状、类型和设备。[接口对重放的提醒](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/utils/checkpoint.py#L349-L379)也要求两次实际调用的行为保持一致。另取一份同形张量，既不需要修改旧对象，也就不能指望旧对象的原位版本计数替你发现。生产系统可按版本持有只读邻居表，等最后一位前向、反向和重算使用者完成后再回收。若输入所有者无法作出这项承诺，先取消这段重放。

现在我们有了两道顺序不能颠倒的检查。先问**能否重新得到同一份量**，再问**能否用更低的代价得到它**。下一节把第一问再收紧一步。即使重新得到的数值逐位相同，训练还可能要求它带着原来的求导关系。

<a id="s14-6"></a>

## 14.6　数值一模一样，为什么还得再算一遍

<a id="s14-6-1"></a>

### 14.6.1　同一份力有两种交付标准

看两个真实接口。[MACE 的求力函数](https://github.com/ACEsuit/mace/blob/dfa569adf258c3adb5ca766e3167be3c3c447c39/mace/modules/utils.py#L33-L49)从能量对位置求导，是否为这次求导保留可继续求导的图，要看是否处于训练中。[NequIP 的力与应力输出](https://github.com/mir-group/nequip/blob/627ea6cea84836117e20f15731ac841e176667c0/nequip/nn/grad_output.py#L214-L225)在另一套模型中也把这个选择和训练状态联系起来。

若求解器只拿力去推进，交付目标可以是力的数值。若用户用力的预测误差更新模型，框架还得回答一个后续问题。**刚才算出来的力，会怎样随参数改变？** 这项请求先对位置求导，随后沿同一条依赖对参数求导。第 7 章的自动微分引擎负责执行这些请求。现在要决定的是，在哪个位置把工作交给 AOT，才不会把后续依赖切掉。

用 [MACE](https://arxiv.org/abs/2206.07697) 和 [NequIP](https://arxiv.org/abs/2101.03164) 的接口来确定试题需要哪些导数就够了。为判断软件路径，取一个可以独立核算的能量函数，用两个坐标代替长向量，用两个参数代替整个网络。它没有模拟材料的实际势能，也不能用来估计完整模型的硬件利用率。

![图 14-22　同一份力交给两位读者。遮住参数到力的回路，哪一位仍能完成工作](figures/force.svg)

<a id="s14-6-2"></a>

### 14.6.2　把两次求导的验收分开

取两个位置 $z=(-1,2)$，参数 $p=(a,b)=(0.5,2)$。能量是两项 $az^3+bz^2$ 相加，力是关于位置的负导数。训练目标为每个力分量与指定目标之差的平方之和，再乘一半。下面只算出能区分软件实现的读数。

|坐标|力 $-3az^2-2bz$|目标力|残差|力对 $a,b$ 的两项响应|
|---|---|---|---|---|
|$-1$|2.5|1|1.5|$(-3,2)$|
|2|−14|−1|−13|$(-12,-4)$|

能量 13.5。直接从能量向参数求导得到 $(7,5)$，分别是位置的三次方和与平方和。用力训练就变成另一份答案。损失 $0.5(1.5^2+13^2)=85.625$。把表中两行响应分别乘上残差后相加，得到

$$
1.5(-3,2)-13(-12,-4)=(151.5,55).
$$

若维护者只向你展示了能量、力和 $(7,5)$，他还没有测到最后这一行。现在造一个难以靠肉眼发现的错误。

```python
from higher import Hidden, Restored, sample, fit
import torch
for layer in (Hidden,Restored):
    z,p = sample()
    energy = layer.apply(z,p)
    dz,dp = torch.autograd.grad(energy,(z,p),create_graph=True)
    loss = fit(-dz)
    train, = torch.autograd.grad(loss,p)
    print(layer.__name__,energy.item(),(-dz).tolist(),dp.tolist(),
          loss.item(),train.tolist())
```

[Hidden 的前向](lab/higher.py)预先计算 `m=3*p[0]*z**2`，同时保存原始位置、参数和这份中间结果。手写反向用 `m+2*p[1]*z` 给出能量的位置导数。`Restored` 保存两份输入，到反向才重新算 `3*p[0]*z**2`。两种实现打印的前四项完全相同。最后一项却分别为 $[0,55]$ 和 $[151.5,55]$。

<a id="s14-6-3"></a>

### 14.6.3　为什么错误刚好落在第一个参数上

[自定义求导的保存说明](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/function.py#L40-L66)和[双重反向教程](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)提醒我们注意一种特殊的中间量。这里的 `m` 在自定义 `forward` 内部生成，既非原始输入，也没有作为可微输出返回。保存动作能留下数值。它没有给外部引擎一条从这个内部乘积回到 $a$ 的可追踪计算链。

反向启用 `create_graph=True` 后，新的乘法 `2*p[1]*z` 被记录，所以对第二个参数的响应还在。第一项 `m` 作为已经算好的数加入，第一次求力时值完全对，再问它对参数有什么响应，沿这条记录找不到 $a$。两个参数又打包在同一个张量里，另一项仍然连通，返回一份带零的梯度并不需要抛错。

![图 14-23　把数值线和求导关系分开画。两条实现都能读到同样的 m，只有重建那一条还沿乘法返回参数 a](figures/hidden.svg)

<details>
<summary>对照例题 · 查一次数值检查会漏掉什么</summary>

| 条件 | 结果与判断 |
|---|---|
| 用原始参数重建中间值 关 | 力 \[2.5, -14\]，损失 85.625，参数梯度 \[0, 55\]。 一阶检查通过，二阶检查失败。 |
| 用原始参数重建中间值 开 | 力 \[2.5, -14\]，损失 85.625，参数梯度 \[151.5, 55\]。 一阶检查通过，二阶检查通过。 |

</details>

`Restored` 在被记录的反向中用原输入恢复表达式，因此重新获得这项依赖。[检查原件](lab/README.md#data-higher-json)中，两者用双精度做 `gradcheck` 都通过，`gradgradcheck` 只有后者通过。[二阶数值检查](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.gradcheck.gradgradcheck.html)用于检验所给梯度函数的导数。它和上面的具体任务互补。手算能指出哪条训练路径有问题，数值检查能避免某个选定残差正巧为零。

可以把一个可靠的二阶规则单独实现，也可以在合适的接口中把中间量作为额外可微输出并处理它的上游梯度。若产品确实只承诺一次求导，应让不支持的请求清晰失败。最危险的接口是它能返回一个形状正确的二阶结果，却没人查过其中每个方向。

<a id="s14-6-4"></a>

### 14.6.4　在程序的哪一边求导，改变了编译器要做的工作

先放下手写求导，改回完全由张量原语构成的能量函数。下面左边把编译边界画在能量周围，右边把它画在包含求力关系的损失周围。数学任务相同。

```python
from higher import sample, energy, fit, compiled_force
import torch
z,p = sample()
f = -torch.autograd.grad(energy(z,p),z,create_graph=True)[0]
first, = torch.autograd.grad(fit(f),p)
z,p = sample()
loss = torch.compile(compiled_force,backend="aot_eager",
                     fullgraph=True,dynamic=False)(z,p)
second, = torch.autograd.grad(loss,p)
assert first.tolist() == second.tolist() == [151.5,55.]
```

这段程序用立即执行给左边作参照。要把左边的能量也编译，不能只修改一行再默认所有导数都得到了支持。打开[完整实验](lab/higher.py)的 `challenge`。它在进入模型、取力、形成损失、向参数求导这几个时刻分别记录进度。用默认分区加记录编译器的 AOT 路径，和真正的 CPU Inductor，分别核对。

|处理方式|后端第一次看到的东西|本次 CPU Inductor 结果|
|---|---|---|
|`ordinary` 直接训练能量|能量函数|成功，$(7,5)$，只作普通反向参照|
|`inside` 把 `autograd.grad` 写在整图里|没有收到图|前端停在模型内部|
|`outer` 只编译能量，外面请求两层导数|能量图|力可用，参数训练时失败|
|`allow_break` 允许在取力处切开|三处前端交图|参数训练时仍失败|
|`transformed` 先用 `torch.func.grad` 表达力|含求力和损失的图|成功，$(151.5,55)$|
|`explicit` 用独立的力表达式|力与损失|成功，$(151.5,55)$|
|`small` 在立即执行中保留求力关系，只编译损失|只收到损失|成功，$(151.5,55)$|

[2.10 的前端规则](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/trace_rules.py#L230-L241)把 `torch.autograd.grad` 列入跳过的函数。这能解释 `inside` 在整图中连后端回调都没进入。它不能解释 `outer`，因为用户在前向返回后才调用取力。这里应去读 [AOT 运行时包装中的二次反向处理](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L2339-L2364)。本次 Inductor 报出的 `does not currently support double backward` 能在相应的 `backward` 定义中定位。

还要尊重一份相反的证据。在 `outer` 的记录编译器试验里，同一训练阶段报告的是待求导张量似乎未被使用。只有 Dynamo 加原图执行的试验则能完成。不能因为两个错误都出现在第二次求导，就声称它们来自同一条异常语句。[社区里的同类报告](https://github.com/pytorch/pytorch/issues/183603)有助于选择排查变量，当前结论仍以这组固定路径为限。

![图 14-24　第一道停止线在模型追踪时，第二道在用户沿已编译反向继续求导时。把求力表达移入待追踪的损失函数，再画一次边界](figures/nesting.svg)

<details>
<summary>对照例题 · 同一请求走到哪一步</summary>

| 条件 | 结果与判断 |
|---|---|
| 求导位置 inside，执行器 Inductor | Dynamo 交图 0 次。model。 Unsupported，Attempted to call function marked as skipped |
| 求导位置 outer，执行器 Inductor | Dynamo 交图 1 次。model → force → loss → train。 RuntimeError，torch.compile with aot\_autograd does not currently support double backward |
| 求导位置 inside，执行器 立即执行 | Dynamo 交图 0 次。model → train → done。 参数梯度 \[151.5, 55\]。 |

</details>

[torch.func.grad](https://docs.pytorch.org/docs/2.10/generated/torch.func.grad.html)把求某个输入导数这项要求表达成一个新的函数。看[变换的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_functorch/eager_transforms.py#L1355-L1418)及 `transformed` 的联合图记录，求力的算子已经属于要继续求导的程序。我们让 AOT 为这一整段损失组织反向。相比之下，`outer` 先得到一个已划定求导边界的能量函数，再从外部要求它提供额外一层导数。二者的区别在何时把完整需求告诉系统。

<a id="s14-6-5"></a>

### 14.6.5　换成一个真要二阶空间导数的请求

把目标换回[物理约束训练](https://arxiv.org/abs/1711.10561)。沿用第 13 章练习 11 的两个活跃点 $-1,2$，函数 $u(z)=az^3+bz$，残差 $u''+u$。在位置轴上取两次导数，再对两个点的残差平方均值求参数梯度。这个例子需要两个不同层次的“再来一次”，很适合检查团队所说的“支持高阶”到底覆盖了什么。

```python
from higher import sample,residual,oracle
import torch
z,p = sample()
value = residual(z,p)
dp, = torch.autograd.grad(value,p)
ref = oracle(z.tolist(),p.tolist(),"residual")
assert value.item() == ref["loss"] == 113.125
assert dp.tolist() == ref["gradient"] == [318.5,33.5]
```

两个残差为 $-5.5,14$，对参数的系数是 $(-7,-1)$ 和 $(20,2)$。有了这四个系数，最后的两项可以独立算出。立即执行、只看捕获、记录 AOT 和 CPU Inductor 都完成了这条采用嵌套函数变换的程序。这与 `outer` 的失败可以同时成立。请求发生在不同的编译边界，软件承担的工作不同。

![图 14-25　上排在位置轴上求两次导数，下排从标量损失向参数返回。数清楚进 AOT 以前已经表达了哪一段](figures/resid.svg)

在[单卡复查](lab/science_device.py)中，保留显式力、函数变换、只编译损失和逐点残差四条合法路线。都先跑昇腾立即执行，再交给安装版 TorchAir。前后向完成后同步并读回，分别与手算对照。[第一进程](lab/README.md#data-science-json)与[第二进程](lab/README.md#data-science-json)都得到前三项 $(151.5,55)$ 和最后一项 $(318.5,33.5)$。从 `conversions` 可复查四个试题的两个转换入口。只编译损失时，求力仍在图外，不能把成功归功于后端已经接住全部链路。

到这一层，可以给训练框架提一条具体要求。把用户需要的位置导数、参数导数以及它们的次序放进接入用例。只交能量、力和一份一阶梯度会漏掉最危险的错误。对已具备合适函数变换的程序，优先验证整段目标。对不支持变换的第三方库，先保留可求导的原始路径，缩小要编译的区域。再看一个尚未放进图里的参与者。训练框架注册的梯度钩子，最后由谁执行？

<a id="s14-7"></a>

## 14.7　两份反向编译回调都没来，钩子却生效了

<a id="s14-7-1"></a>

### 14.7.1　向同一条消息收两种答案

现在换成框架团队接手这个程序。上游小组只交付一个汇聚模块，训练组另写平方损失。两个团队各自调用 `torch.compile`，框架还要在叶子消息张量上注册一个梯度钩子。为便于判断钩子究竟执行了几次，让它把收到的梯度乘以一半。

先回答一个问题。若你停在第一次前向结束，看到了两份联合图，是否能从任一份的反向公式里找到那次乘以一半的操作？[Tensor.register_hook](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.register_hook.html)允许钩子返回替代梯度。它对这一叶子的影响可以发生在区域之外。我们先在立即执行下确认最终判据。

```python
from subject import fixture
from hooks import gather, loss, scale
x,i,n = fixture()
x.requires_grad_()
h = x.register_hook(scale)
loss(gather(x,i,n)).backward()
assert x.grad[-1].tolist() == [2.,6.]
h.remove()
x.grad = None
loss(gather(x,i,n)).backward()
assert x.grad[-1].tolist() == [4.,12.]
```

两次损失都是 45。未执行钩子，第三行应是 $(4,12)$。执行一次得到 $(2,6)$，误执行两次就变成 $(1,3)$。换成 `last`，还要检查第三行带符号的 $(-1,2)$。每轮使用新的叶子或先清掉 `.grad`，否则跨轮累加会混进判据。

![图 14-26　汇聚与损失分别交图。沿梯度从右往左走，越过汇聚的反向以后，离最终写入还有一个钩子](figures/hook.svg)

<a id="s14-7-2"></a>

### 14.7.2　先用没有运行时捕获的路径作参照

打开[八种组合的实验](lab/hooks.py)。三个开关依次为是否用 AOT 编译两个区域、是否捕获运行时反向、是否装上钩子。为了看清楚每次接单，实验在两种编译器处都返回执行原图的函数。先读编号 `101`，中间一位为零。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/hooks.json").read_text())
for k in ("101","111"):
    print(k,z[k]["runs"][0],z[k]["order"])
```

第一次运行，`gather` 的前向先来，`loss` 的前向后到。进入 `backward`，顺序倒过来。先读到并运行 `loss` 的反向，再读到并运行 `gather` 的反向。第二次输入只需调用已有函数。这些记录足以回答两个局部编译器做了什么。

现在检查 `region.gather.bw` 和 `region.loss.bw`。它们分别承担编号读取和平方求导，找不到负责叶子钩子的 `call_hook`，最后 `.grad` 仍然被减半了。框架接着需要一份能记录运行时引擎遍历的证据。只看单个区域的导数公式，这一步就会被遗漏。

<a id="s14-7-3"></a>

### 14.7.3　让引擎的遍历也交出一份图

[Compiled Autograd](https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html)把观察位置移到实际调用反向的引擎。随书程序使用本版[内部上下文入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L1470-L1506)安装一个专用计数回调，包住前向和反向。固定它的动态选项为假，并在更换对照时重置状态。这个接口用来做实验。接入正式产品时，应重新核对目标版本公开的配置和捕获限制。

改看 `111`。两个区域仍然分别交出自己的联合图和前向，第一次调用 `backward` 后，日志中多了一次 `received runtime backward`，随后是 `ran runtime backward`。第二个输入又运行一次。两个区域原来那两次单独的 `read bw` 都消失了。

![图 14-27　一边是两次局部反向接单，另一边是一次运行时接单。两条路径都要让同一个叶子拿到正确的值](figures/engine.svg)

<details>
<summary>对照例题 · 让两段计算经过梯度钩子</summary>

| 条件 | 结果与判断 |
|---|---|
| 捕获运行时反向 关，将梯度减半 关 | 局部反向编译器接单 2 次，运行时接单 0 次。 第一份输入最后梯度 \[4, 12\]。 |
| 捕获运行时反向 开，将梯度减半 关 | 局部反向编译器接单 0 次，运行时接单 1 次。 第一份输入最后梯度 \[4, 12\]。 |
| 捕获运行时反向 关，将梯度减半 开 | 局部反向编译器接单 2 次，运行时接单 0 次。 第一份输入最后梯度 \[2, 6\]。 |
| 捕获运行时反向 开，将梯度减半 开 | 局部反向编译器接单 0 次，运行时接单 1 次。 第一份输入最后梯度 \[2, 6\]。 |

</details>

为什么不用再分别等原来的回调？查 [proxy_call_aot_backward](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L443-L469)。已经有 AOT 反向模块时，这个版本把准备参数的工作、既有反向图和收尾工作分开处理，其中已有反向的主体可以被放进新的捕获范围。于是原本两段的关系从运行时边界上变得可见。跟到[捕获结束后的交付](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L1128-L1149)，新的编译器收到图，包装函数在实际执行时还会传入钩子等运行时参数。

用[原件](lab/README.md#data-hooks-json)在新图里找四个有辨识力的动作。与其对所有节点的总数作比较，不如恢复最后一次写入的输入从哪里来。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/hooks.json").read_text())["111"]
g, = z["back"]
for node in g["nodes"]:
    if any(s in node["target"] for s in
           ("prologue","index_select","call_hook","call_accumulate_grad")):
        print(node["name"],node["inputs"])
assert z["order"].count("ran runtime backward") == 2
```

这份图里，两处 `call_aot_bwd_prologue` 分别把已存值与上游量交给反向主体。第一次之后是平方损失的导数，第二次之后可以找到 `aten.index_select.default`。再往下，[叶子张量的预钩子路径](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/_dynamo/compiled_autograd.py#L829-L842)发出 `call_hook`，它的结果成为 `call_accumulate_grad` 的实参。最后程序返回一个空列表。真正需要检查的张量已经通过写入叶子的方式交付。这和 14.2 中那张外部报告表是相同的读图问题。

![图 14-28　给最终写入的实参找生产者。关掉钩子应少一项变换，关掉区域编译则会换一套节点名](figures/writer.svg)

再关掉第一位开关，读 `011`。两段前向都在立即执行中完成，运行时仍能捕获反向，图里出现 `SumBackward0`、`PowBackward0` 和 `IndexAddBackward0` 等节点。它同样能到达后面的钩子和累加。**在运行时得到一张反向图，不能反推之前一定有一张横跨整个训练程序的 AOT 联合图。**

<a id="s14-7-4"></a>

### 14.7.4　扩大捕获范围以前，先指出会省掉哪次等待

若一次训练跨过许多小区域，每个区域各自返回之后都要回到引擎执行一小段工作，这类运行时捕获值得测。先带上真实钩子的顺序、条件启用和不同输入，数清重用次数、额外交图次数与叶子写入，再交给真正的后端。若钩子需要发起通信或修改状态，不能只用乘以一半的纯函数替它验收。这次计数回调没有尝试融合这些动作，也没有测出吞吐收益。

还有一个重要的停止条件。若问题在某个算子的转换器尚未实现，即使外层现在能一次看到两段反向，那个算子仍需有人执行。把第一个无法交付的重载和输入写清，通常比再扩大一次捕获范围更有用。带上本节的观察方法，我们去看开头那台已经算出损失 45 的昇腾机器。

<a id="s14-8"></a>

## 14.8　走进昇腾训练后端，把缺口缩到一个重载

<a id="s14-8-1"></a>

### 14.8.1　先确认昇腾用的是哪一把剪刀

接到开头的故障单，很容易拿刚画完的最小割去解释为什么反向失败。先问一个更便宜的问题。当前后端选择了哪个分区函数？

本节的[后端探针](lab/air14.py)使用 PyTorch 2.10.0、torch_npu 2.10.0.post7 及其随附的 TorchAir，在一张返回名为 `Ascend950DT_9582` 的设备上运行。运行环境的 CANN 工具包路径指向 9.2.1。使用 `get_npu_backend`、`fullgraph=True`、`dynamic=False`，配置中读到 `max-autotune`，检查 `debug.run_eagerly` 关闭。只使用经过主机校验的输入，每段末尾同步，回读结果再与独立答案核对。本章所有带非法长度的底层故障探测均留在 CPU。

沿[后端入口](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L989-L1037)找到非缓存编译调用，再看[常规训练路径的参数](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L1143-L1157)。这里会安装反向编译器，并通过 [`_get_partition_fn`](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L817-L831)选择分区函数。本次返回的是 `default_partition`。源码里另一条实验性选项会先做联合图处理，再调用普通分区函数。其他后端、配置及另外的联合编译入口需要分别查证。

![图 14-29　从同一份模型向两侧跟踪，先写下各自实际采用的分解和分区，再找哪一段收到重复索引](figures/backend.svg)

这就解释了一个表面矛盾。在上一节的 CPU 最小割试验中，三条消息的编号有机会提前产生。眼前的 TorchAir 路径交给前向的是 `(sum_1, primals_3, index_add)`，整数项仍是原来的四项段长。第一次向参数请求梯度，反向转换器才会处理按段长重复编号的动作。无需先推测两种硬件的访存速度。

<a id="s14-8-2"></a>

### 14.8.2　直接编号的路径里，三份返回值怎样变成两条输出边

先拿已有的强方案校准探针。`direct` 本来就有合法目的编号，前向按它写，反向按它读。探针在实际编译入口保存 Dynamo 图，围绕本次使用的普通分区函数记录联合图和分区结果，在[转换前后](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/npu_fx_compiler.py#L768-L793)记录操作，又在首次编译实图前抄下当时的 GE 图。观测对象不同，要用同一份数据依赖把记录串起来。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/air.json").read_text())["direct"]
print(z["partition"],z["forward"]["code"].strip().splitlines()[-1])
for stage in z["stages"]:
    print([a["shape"] for a in stage["inputs"]])
    print([node[2] for node in stage["submitted"] if node[1]=="NetOutput"])
```

读到前向 AOT 返回 `(sum_1, primals_2, index_add)`，分别是损失、输入编号和汇聚值。GE 的 `NetOutput` 却只接了 `ReduceSum:0` 与 `InplaceIndexAdd:0`。两条边怎么喂给三个反向输入？先不要补一张复制表。上游标量是调用者以后交来的。剩下的整数编号在第一次进入前向时，本来就在手上。

对照[输出解析](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1584-L1626)，当返回值和输入有别名关系时，可以把对应位置登记成 `ViewOfInput`，另行整理真正要进入 GE 输出的项目。到[运行时组装返回值](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L1214-L1225)，用实参恢复这些项，再按映射插入设备计算得到的量。

![图 14-30　三个 FX 返回槽位中，只有 0 和 2 各取一条设备输出。槽位 1 从原输入恢复，反向另接一个上游标量](figures/view.svg)

这项解释可以在实机直接推翻或确认。[独立试验](lab/seed.py)围绕一次真实图调用记录结果类型和输入共享情况，不改返回对象。[原件](lab/README.md#data-seed-json)的 `calls[0].roles` 为 `Tensor、ViewOfInput、Tensor`，映射为 $0\to0,\ 2\to1$，`shares_i` 只有中间一项为真。继续看反向转换入口，收到的是 $[3]$、$[4,2]$ 和标量。由此才可以把“省去输出边”和“编号仍然跨过了前后向”写在同一份报告上。

<a id="s14-8-3"></a>

### 14.8.3　改一项数据来源，反向停在哪里

把普通写法换成双表的 `dual`。同一台机器，同一批输入。前向转换入口增加一张 $[4]$ 段长表。`stages[0].before` 有 25 项，`after` 有 24 项。最终计算输出依然是两条边。训练循环读回 45。直到进入反向，转换器实际见到 $[4]$、$[4,2]$ 和标量，才与刚才那份三项编号形成决定性的区别。

|提交的程序|真实运行到哪里|第一处需要排查的动作|
|---|---|---|
|`direct` 普通归约|前后向均通过，下一份 `last` 也通过|以此校准后端与数值|
|`inplace` 内部原位更新|两份输入均通过|看函数化后的接口|
|`dual` 从长度恢复|首个前向返回 45，反向转换失败|`aten.repeat_interleave.Tensor`|
|`segmented` 原生按段长求和|第一次前向转换失败|`aten.segment_reduce.default`|

去[反向逐项记录](lab/README.md#data-air-json)的 `dual.stages[1].translations`。前四项是广播、幂和两次乘法。第五项报 `NotImplementedError`。沿[固定版本的转换登记](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/repeat_interleave.py#L4-L22)查，`Tensor` 这个重载接收重复次数和可选输出大小，函数体明确抛错。隔壁的 `self_Tensor` 还接收被重复的数据。提需求时丢掉重载后缀，就可能给完全不同的接口设计测试。

![图 14-31　两条失败路径各画到实际停止处。原生分段还没交付前向，双表已经读回损失](figures/stops.svg)

<details>
<summary>对照例题 · 找到最后一次成功交付</summary>

| 条件 | 结果与判断 |
|---|---|
| 昇腾路径 直接编号 | 设备 Ascend950DT\_9582。前向读回 45。 最后一条梯度 \[4, 12\]。 |
| 昇腾路径 按长度重建 | 设备 Ascend950DT\_9582。前向读回 45。 转换停在 aten.repeat\_interleave.Tensor。 |

</details>

只看这里，仍然无法回答设备有没有能力执行类似计算。去查[同机立即执行时间线](lab/README.md#data-tasks-json)的 `dual`，反向里确实出现了名字带 `Cumsum`、`Range`、`RepeatInterleave` 的任务，之后再接读取梯度行的 `GatherV2`。这能驳回“硬件上完全没有重复的实现”这样的泛化。下一步的工程问题缩小到，能否把手上的重载正确表达成这套图接口所能接受的程序。

<a id="s14-8-4"></a>

### 14.8.4　用一个受限原型试一条转换

翻到安装版配套的 [GE 原始操作构造函数](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/auto_generated_ge_raw_ops.py#L80103-L80140)。现成的 `RepeatInterleave` 接受一份实际的数据 `x`、一份重复次数 `repeats` 和轴。我们的重载只传重复次数，希望返回每个原位置的编号。缺哪份输入？

给四行节点放上标签 $[0,1,2,3]$。要求标签 0 重复一次、1 重复零次、2 重复两次、3 重复零次。在第 0 维执行带数据的重复，恰好得到 $[0,2,2]$。你可以先在 CPU 验证这个等价关系。

```python
import torch
from subject import fixture, check
for key in ("tail","last"):
    x,i,n = fixture(key)
    check(x,i,n,4)
    labels = torch.arange(len(n),dtype=n.dtype)
    recovered = torch.repeat_interleave(labels,n,dim=0,output_size=len(i))
    assert recovered.equal(i)
```

[转换原型](lab/extension.py)只对已验证的应用入口启用。提前取得静态节点数和消息数，再核对 `output_size` 是同一个具体整数、`repeats` 是一维的 int64 张量且长度一致。测试器主动把范围限制在 1 至 4096 个节点、1 至 65536 条消息，便于用一份小常量标签检验接口。下面两行是它的核心构造，`ge` 指当前 TorchAir 的 GE 操作库。

```text
labels = ge.Const(list(range(nodes)), dtype=ge.DataType.DT_INT64)
return ge.RepeatInterleave(labels, repeats, axis=0)
```

这里最应注意的是消失的 `output_size`。GE 这份调用没有收到那个实参。因此必须能在前面证明每次实际段长的总数正确，编号和顺序也与它一致。[输入检查](lab/subject.py)对准备送入设备的数据逐份完成这件事。只在转换时看一次形状，无法防止下一份同形输入交来不一致的整数。

还有一项工程限制。[当前注册机制](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/fx2ge_converter.py#L479-L506)可把转换器附着到进程里的操作对象上。实验在独立、单任务进程完成，保存原规则，在 `finally` 中恢复。它没有修改安装文件。把这种作用域内的试验搬进多租户服务，其他线程仍可能看到临时规则。若要交付产品，必须有明确的分派边界、支持范围、异常和回退策略，或者在应用中显式提供独立操作。

![图 14-32　缺少被重复的数据时，用原行号构造标签。画出没有传进 GE 的输出长度，注明由谁保证它正确](figures/repair.svg)

看[补转换后的原件](lab/README.md#data-fixed-json)。第五个转换位置新增 `Const` 和 `RepeatInterleave`，随后 `index_select` 接入 `GatherV2`。第一份输入损失 45，最后一行梯度 $(4,12)$。保持形状改用 `last`，损失 35，最后梯度 $(-2,4)$。第二次记录里没有再出现分区与图编译回调。标签可以是按行数确定的常量，重复次数仍随输入变化。

<a id="s14-8-5"></a>

### 14.8.5　走到设备以后，还剩哪些工作

现在撤掉编译探针，另起进程预热，分别给前向、反向加主机范围，在范围结束前同步。[采集器](lab/trace14.py)记录 CPU 和 NPU 活动，[对齐程序](lab/extract.py)用任务名与十进制微秒时间戳匹配 `kernel_details.csv` 和 `trace_view.json`，再检查每项都落在对应范围内。时间线用于查做过什么，另外的稳态计时不带采集器。

|一份 `tail` 请求|前向任务记录|反向范围内任务记录|合计|
|---|---|---|---|
|立即执行，直接编号|4|5|9|
|立即执行，按段长重建|4|8|12|
|图模式，直接编号|6|6|12|
|图模式，补转换后重建|6|7|13|

第 13 章留下一个具体问号。转换图里的 `TensorMove` 会不会在最终执行前被去掉？这次[按编号累加的规则](https://gitcode.com/Ascend/torchair/blob/05552ce174ddf3888135885d8f95474eda349308/python/torchair/_ge_concrete_graph/ge_converter/aten/index_add.py#L27-L62)对编号有转型处理，按尺寸广播源表，再让 `InplaceIndexAdd` 使用 `TensorMove` 的结果。两轮直接编号图模式的设备清单里都能找到 `TensorMove`，输入输出形状都是 $[4,2]$，后面还看得到 `Cast_1` 和 `InplaceIndexAdd`。在当前实图里，它确实走到了设备。能否省掉仍取决于旧值是否还有观察者、是否有可写的独占缓冲和整步收益。小表有效载荷 32 字节，不能据此报告实际总线流量只有 32 字节。

再查一份容易漏记的工作。图模式直接编号的前向模型含六项设备任务，反向模型标识下是五项，为什么表中合计十二？还有一次填充落在反向的主机范围里，和两份模型的标识都不同。查[标量初始梯度的构造](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/autograd/__init__.py#L207-L233)。不给实标量显式梯度时，这条路径会创建同形的 1。

```python
import json
from pathlib import Path
z = json.loads(Path("work/first/seed.json").read_text())
for mode in ("implicit","explicit"):
    r = z[mode]
    print(mode,len(r["kernels"]),r["dx"][-1])
    print([v["name"] for v in r["kernels"] if "Fill" in v["name"]])
```

[第二次独立对照](lab/README.md#data-seed-json)仍然如此。把标量 1 提前准备好，使用同一已编译程序，调用 `loss.backward(seed)`，任务从 12 变成 11，恰好少了那次 `Fill`，梯度不变。把准备工作挪到采集范围外，不能独自证明整个应用会加速。它能回答一个更基础的问题，哪一次设备动作由框架调用者发起。

![图 14-33　按模型标识读两段设备任务，再按主机范围找中间一项。显式提供上游梯度后，只有这项消失](figures/seed.svg)

<details>
<summary>对照例题 · 改变标量梯度的来源</summary>

**显式传入已有的 1 关**

12 项，最后梯度 \[4, 12\]。 TensorMove → BroadcastTo → Cast\_1 → InplaceIndexAdd → Pow → ReduceSum → aclnnInplaceFillScalar\_FillAiCore\_Fill → Pow → Mul → BroadcastTo → Mul\_1 → GatherV2

**显式传入已有的 1 开**

11 项，最后梯度 \[4, 12\]。 TensorMove → BroadcastTo → Cast\_1 → InplaceIndexAdd → Pow → ReduceSum → Pow → Mul → BroadcastTo → Mul\_1 → GatherV2

</details>

现在图模式能跑通了。团队有理由把这条规则当作一项可行的兼容性候选。可行性验收还差最后一个对手。原始输入里的编号本来就能用，何必生成第二次？

<a id="s14-9"></a>

## 14.9　转换规则已经跑通，什么条件下值得交付

<a id="s14-9-1"></a>

### 14.9.1　给修复方案找一个不用修就能做同一件事的对手

一个重载原来编不过，现在可以编过了。若以“修复前无法运行”为性能基线，任何成功的实现都赢了。可用户购买的是每一步正确的训练结果。至少还有三条路线也能交付。对应用组来说，还可以考虑直接去掉双表。我们把这些选项放到同一台设备上。

[测量脚本](lab/device_clock.py)中的四列保留了两项独立选择。第一项是读已有编号，还是从长度重建。第二项是立即执行，还是交给 TorchAir。只有重建的图模式需要本章的局部转换。所有输入都已在主机验证并传到设备，当前测量假定这份拓扑可以重复使用。若产品逐步重连，另加第 13 章的传输、验证和绑定成本。

真实请求只包含前向损失和消息梯度。每次开始前清掉旧梯度并同步，随后用主机单调时钟记录到反向结束且设备同步完成。停表后才回读损失和全部梯度，与 CPU 直接编号的答案比较。这里未计优化器、通信、主机拷贝和逐项验收。每个请求末尾都要求完成，不允许提交下一批来掩盖等待。它适合回答单请求的往返时间，连续流水吞吐要另测。

![图 14-34　两行两列都交付同一份损失和梯度。沿行比较编号来源，沿列比较执行方式](figures/compare.svg)

第一份是手算的三条消息。其余三份把消息尽量均匀分配给各节点，值为可精确表示的小数。每组分别保留初次调用，预热六轮，随后每轮打乱四条路径的顺序，保留 41 轮。下表是[第一进程](lab/README.md#data-device-json)每次请求的中位时间，单位微秒。名字与程序一一对应。

|节点、消息、宽度|`direct` 立即读编号|`dual` 立即重建|`ge` 图内读编号|`fixed` 图内重建|
|---|---|---|---|---|
|4、3、2|408.83|453.66|518.18|639.42|
|128、96、16|368.74|424.48|500.60|613.33|
|512、6144、32|476.19|520.19|506.71|631.73|
|2048、24576、64|421.80|478.94|516.94|704.54|

不要拿上一节某个任务的 1 微秒去除这张表的 500 微秒，再把剩余时间都归为框架开销。任务采集和这里的计时不是同一次执行，而且前一份采集在前向和反向之间另有同步。主机发射、执行、等待和实际依赖能否重叠，需要连续的时间线与边界对照。四组形状也不是一次只放大消息数的扩展性试验。

<a id="s14-9-2"></a>

### 14.9.2　在每一轮内检验额外工作

先让两条图模式路径相减。若问题确实来自需要重新生成编号，应在两次独立运行中都能找到反复出现的差额。利用[第二份原件](lab/README.md#data-device-json)，不经过预先算好的汇总表。

```python
from pathlib import Path
import json, statistics
for d in ("first","second"):
    data = json.loads(Path(f"lab/{d}/device.json").read_text())
    for r in data["runs"]:
        u = r["us"]
        dt = [a-b for a,b in zip(u["fixed"],u["ge"])]
        print(r["n"],round(statistics.median(dt),2),sum(x<0 for x in dt))
```

最大一组，补规则后重建相对于直接读编号，配对差值中位数为 188.62 和 176.78 微秒。两轮合计 82 对，其中只有一对补规则更快。最小一组也分别多花 120.22、111.46 微秒。对手若换成直接用立即执行的编号路径，当前也没有足够依据推荐这份图内重建。反过来，512 节点那一组，图内直接读编号相对立即执行的差值从 33.44 到 7.93 微秒，第二轮有 16 对图模式更快。这里尤其不该只凭一次排序断言某种执行模式处处占优。

![图 14-35　保留两次进程各自的 41 个配对。对一项改造，先数它赢了几次，再看差额有多大](figures/devicepairs.svg)

<details>
<summary>对照例题 · 逐轮复算重建编号的额外时间</summary>

| 条件 | 结果与判断 |
|---|---|
| 进程 一，节点数 2048，轮次 1 | 第 1 轮，742.15 − 530.16 = 211.99 微秒。 中位差 188.62 微秒。0 次重建更快。 |
| 进程 二，节点数 2048，轮次 1 | 第 1 轮，722.28 − 545.63 = 176.65 微秒。 中位差 176.78 微秒。1 次重建更快。 |
| 进程 一，节点数 4，轮次 1 | 第 1 轮，719.61 − 543.86 = 175.75 微秒。 中位差 120.22 微秒。0 次重建更快。 |
| 进程 一，节点数 2048，轮次 41 | 第 41 轮，704.76 − 495.27 = 209.49 微秒。 中位差 188.62 微秒。0 次重建更快。 |

</details>

初次进入的原始时间另列在 `first`。大例第一进程最先尝试 `ge`，用时约 11.91 秒，最后尝试 `fixed`，约 0.277 秒。两项在同一进程复用了已经就绪的运行环境，各份图又需要各自编译。这里没有把各项首次耗时解释为相互隔离的编译成本。若应用只处理一次任务就退出，要像 14.5 的实验一样分别起进程，另量设备初始化和加载。

<a id="s14-9-3"></a>

### 14.9.3　反向多了约十六兆，先别猜是哪张表

在计时之外再做一次独立的内存读数。清除旧梯度，等设备完成，调用[峰值复位](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/memory.py#L376-L393)，记本次开始时分配器统计的现有占用。前向结束同步后记一次当前量与峰值，再重置峰值，执行反向并同步，记第二组读数。前向仍在使用的张量并没有因为复位而释放。[统计接口](https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/devguide/memmgmt/docs/en/developer_notes/memory_management/memory_resource_overview.md)所说的分配量和缓存池保留量也要分开。这里不从有不完整内存记录警告的性能跟踪文件估算峰值。

取最大一组。两条图模式路径的起点都是 115,703,296 字节，前向峰值都是 116,228,096。反向，直接读编号的峰值为 122,520,064，重建为 140,018,688。差额 17,498,624 字节。返回时两边的当前量都为 121,995,264。单独存一份展开后的 int64 编号只需 $24576\times8=196608$ 字节。这两笔数相差太大。

再看最小一组。理论编号 24 字节，反向峰值差额仍有 16,785,920 字节。仅凭张量清单，无法断言这次临时申请来自哪一个内部环节。把整个训练步拆开，单独运行三个更小的程序。

```python
import json
from pathlib import Path
r = json.loads(Path("work/first/isolate.json").read_text())
for key in ("read-ge","expand-ge","rebuild-ge"):
    v = r[key][0][0]
    print(key,v["base"],v["peak_delta"],v["live_delta"])
```

[隔离试验](lab/isolate.py)预先准备好四行上游梯度，分别测试直接按编号读行、只从长度展开、先展开再读行。没有真正进入训练的反向引擎。每种组合先预热，再分别对两张合法表测四次。[第二进程](lab/README.md#data-isolate-json)给出相同读数。下面取第一份输入第一次，单位字节。

|图模式试题|进入前已分配|峰值减起点|返回时减起点|
|---|---|---|---|
|直接读行|16,779,776|512|512|
|只展开编号|2,560|16,785,920|512|
|展开再读行|3,584|16,785,920|512|

![图 14-36　把每项试验的起点和新增峰值叠起来。只看第二种颜色，容易把已经分配的内存当作消失了](figures/workspace.svg)

<details>
<summary>对照例题 · 把基线加回来</summary>

| 条件 | 结果与判断 |
|---|---|
| 实测程序 只读行，把进入前分配量计入峰值 关 | 起点 16,779,776 B，增量 512 B。 按当前选择为 512 B。 |
| 实测程序 只展开，把进入前分配量计入峰值 关 | 起点 2,560 B，增量 16,785,920 B。 按当前选择为 16,785,920 B。 |
| 实测程序 只读行，把进入前分配量计入峰值 开 | 起点 16,779,776 B，增量 512 B。 按当前选择为 16,780,288 B。 |

</details>

只展开就能复现同量级的新增峰值。归约、损失和整个反向引擎都不是出现这个现象的必要条件。可若把起点加回来，直接读行的峰值是 16,780,288，单独展开是 16,788,480，两者只差 8192 字节。前一组比较的是相同起点的完整训练，后一组比较的是起点不同的小程序。将小程序的增量直接当作操作的固定开销，就解释不了这两张表。

现在可以向运行时团队提出一条比“给编号表省内存”更小的需求。追踪图加载、工作区申请与复用的时间，查临时申请由哪份执行计划持有，保留每次请求进入前的常驻分配。若准备好的图换了加载顺序，重新做相同测量。**当前证据已定位到能复现的最小计算范围，尚未定位到底层具体哪一处分配。** 不能把约 16 MiB 写成这项算子的固定工作区规格。

<a id="s14-9-4"></a>

### 14.9.4　给三位维护者的答复

**先改输入与训练框架。** 对系统已经持有目的编号的有序网格，优先直接复用。双表必须共存时，把总数、归属、当前版本和重放寿命交给同一处入口验证。若消费者改用上一版以外的拓扑，拒绝这次训练提交。只收紧编译器的分区策略，挡不住同形错表。

**再看编译器。** 保留重载、分解规则、联合图与输出槽位的对照。给应用提供能看见移动前后的错误阶段、额外引用和临时量的诊断，比把重复索引强行固定在某一侧更有推广价值。若真实训练只受反向峰值约束，暂缓全局降低激活预算。先测跨步同时存活的图有多少。

**给 TorchAir 与 CANN 留一项有条件的工作。** 这条受限转换证明，可以用已有 GE 构件恢复一份应用。若其他模型只有分段长度，没有可借用的编号，或它们希望在反向之前释放长编号，可以把产品化的转换与原生分段路径放到同一试验里。要求覆盖动态总数、空段、整数范围、布局、失败语义和真实端到端质量。再查实际设备的类型转换、工作区和复制成本。若保持现有数据表示已经更便宜，优先复用现有能力。

![图 14-37　由输入能否借用、重算时能否复原，再到整步是否受限。每一次向下移交都有一项可以撤回它的试验](figures/decision.svg)

最初两份改动建议，现在都有明确的处置。当前训练程序没有理由强制把一项计算放回反向，也没有必要为了这一个负载维护全局转换规则。另一个只提供段长的模型如果来敲门，起点就变了。那时请把刚才留下的原型和测量方法一起拿出来。

<a id="s14-10"></a>

## 14.10　实验课　写一份可以被推翻的分区建议

<a id="s14-10-1"></a>

### 14.10.1　从一条保存边走到目标设备

先按[实验手册](lab/README.md)准备运行环境。在章节包的 `ch14` 下执行，给每次重放指定一个全新目录。第一组只需要基本 CPU 环境。第二组额外启用实际 C++ 代码生成、内存和编译计时。昇腾重放另有独立入口。即使手边没有同型号的设备，仍可读取随书两套硬件记录，逐项复算。

```bash
python lab/run.py trial

python lab/run.py complete --lower --timing
```

**第一项交付是原始故障单。** 在例子里圈出一份消息的去向。写出原始标量、最后一条梯度、首次使用段长的位置。只看程序，预测 `short` 在何时停止。再查[未分解的交图记录](lab/README.md#data-split-json)与[只改变一条分解的试验](lab/README.md#data-decompose-json)。用两列记录预测和观察到的差异。若只得到异常文本，还要找出哪个回调已经进入，哪一个没有。

**第二项交付是切口证明。** 从[网络记录](lab/README.md#data-cost-json)选一份有两个可行切口的输入，恢复所有横跨分界的边。强制走另一条路，再算一次。交出两张表，第一张按辅助网络的代价计，第二张按新存储、已持有的输入和相同基底计。解释你的建议到底依赖哪一项约束。

**第三项交付是一条能拒绝错误训练的回归测试。** 分别加入归属错误和重放换版。损失应当相同，梯度校验仍能识别故障。再挑一个训练时需要导数的输出，为它补上参数方向的独立参照。若想加速，只允许对通过这些检查的候选排时延。

**第四项交付是目标设备证据。** 各挑一条会停下和能执行的路径。沿 `stages` 找转换前输入，再沿 `submitted` 找一份真实提交图，在[任务记录](lab/README.md#data-tasks-json)里查哪个任务真正执行过。给观察范围以外的等待另留位置。写清建议改模型接口、训练框架、编译器或算子中的哪一处，以及看到什么证据就放弃。

<a id="s14-10-2"></a>

### 14.10.2　练习

**1　第三条消息。** 保持 `tail` 输入，令外部损失等于原损失的 $-0.5$ 倍，再让叶子钩子把梯度减半。第一条和第三条消息应分别得到什么梯度？若钩子重复执行，第三条又是多少？

**2　同样的段长。** 将目的编号改为 $[2,0,2]$，消息顺序仍为 $(2,-1),(3,4),(-1,2)$。按编号求和，写出损失和三条消息的正确梯度。长度仍为 $[1,0,2,0]$，若从它恢复编号，哪两项对调了？

**3　输出元组。** 用户让 `simple` 同时返回汇聚表，又提出在训练步结束前长期保存一份报告。能否直接把交给反向的那个返回位置删除？如果报告保存在独立缓冲，又要多核对什么？

**4　强制切边。** 保留 14.3 的四行、两列和 64 位整数，令消息数为 6。假定原来的物化判据与距离档位没有变化。求两种强制选择的最低总价，再去原件核对。若额外有一项一定要用段长的反向，强制保存展开表的方案会怎样？

**5　少交还是少留。** 输入 `n` 是一张长度 1024 的 int64 表的四项视图，只有自动微分还会持有它。另一方案保存独立的三项展开编号。共同的汇聚值另计。按有效内容和可能延长的存储寿命分别比较。若数据加载器始终持有原表，哪一项结论要改？

**6　比边界更大的错误。** 将长度改成 $[1,0,3,0]$，仍然只造三个查询位置。手算分解公式交出的编号。若梯度仍正确，能否接受这张长度表？

**7　最小预算。** 单请求里把 `full` 换成 `low`，省了多少前向末尾的增量？若 16 个独立请求都结束前向，依次执行反向，输入常驻且保存的中间表互不共享，在还没开始任何反向时一共差多少？能否直接推断整批的最高水位也降低同样多？

**8　重复计算的版本。** 前向读取 $[0,2,2]$，检查点重放读取另一个张量 $[0,2,3]$。原张量没有发生任何写入。为什么原位版本计数和默认检查点的元数据检查都可能没有意见？请给出一种能够复用内存同时不误读新网格的办法。

**9　只对能量验收。** 两份能量程序都通过一阶检查。把目标力改为 $(2.5,-1)$。手算正确的两项参数梯度。若 `Hidden` 仍然把第一项响应切断，它会交什么？再给一组让有缺陷的实现也会通过损失和训练梯度检查的目标力。

**10　少了两次接单。** `111` 的日志里没有 `gather read bw` 和 `loss read bw`。同事据此说这次没有运行两个模块的导数。用三项可读到的具体证据反驳。能否顺便证明整个反向只发射了一个设备任务？

**11　相同的提交图。** GE 的前向输出只接两条边，为什么反向仍能收到三个输入？若用户把编号张量的内容原地改掉，是否可以凭“无需再次从 GE 输出编号”来保证正确性？

**12　只有段长的下一位客户。** 入口只收到按行排好的消息流和 1024 项段长，共 32768 条消息，每步更新一次长度。没有单独保存目的编号。提出三条有现实含义的对照路径，写出分区的机会、设备要先验证的原语和一项足以终止专用算子开发的观察。

<a id="s14-10-3"></a>

### 14.10.3　解答与复查

**1**　外部权重和一次钩子的总系数为 $-0.25$。第一条得到 $(-1,0.5)$，第三条为 $(-1,-3)$。多一次钩子又减半，得到 $(-0.5,-1.5)$。检查这一行可以辨别是否执行了正确次数，单看损失无法判断。

**2**　节点 0 收到 $(3,4)$，节点 2 得 $(1,1)$。损失 $25+2=27$。沿实际编号读回得到 $(2,2),(6,8),(2,2)$。从长度恢复时先读 0 再读两次 2，前两项互换。排列必须随数据还原。这里即使另加一项“每行条数都对”的检查，也发现不了发送顺序错误。

**3**　用户持有的表和反向所需的内容可以共享存储。返回位置仍承担不同的协议责任。调整槽位还要调整调用方映射和反向输入，保证反向读取之前这块内容不会变。若另写一份独立报告，要查回写时机、旧缓冲的其他读者、是否参与求导和复制计费，不能仅凭结果相同决定省略。

**4**　编号 48 字节，权重为取整后的 52。段长和汇聚值仍各 35。只保留段长那一侧总价为 70，强制保存编号则是 87。若真实依赖另要求原段长且其他条件不变，后一方案还要多付 35，总价 122。实际仍应核对新增使用者是否改变了距离或融合判据。练习中 122 是在给定假设下推演的值。

**5**　视图有效内容 32 字节，独立编号 24 字节，相差 8 字节。视图可能延长整块 $1024\times8=8192$ 字节的寿命。这时独立表以 24 字节替代 8192 字节的长期持有。若加载器一直需要基底，保存视图不再额外延长这 8192 字节的寿命，生成一份独立编号反而会多占空间。还需考虑读写与对齐。

**6**　前缀和为 $[1,1,4,4]$。查 0、1、2 仍得到 $[0,2,2]$。恰好与正确前向相同，所有三条梯度都能碰巧正确。长度却承诺了四条消息，换一个按区间消费的程序就会出问题。总数、归属和梯度三项都要验。

**7**　每份的前向末尾相差 $65540-4=65536$ 字节。同时等待时差 $16\times65536=1048576$ 字节，即 1 MiB。整批峰值还取决于反向临时表、其他请求释放顺序和是否重叠。题设只够确定指定交接时刻。

**8**　原位版本计数跟着原对象，而重放取得了另一个合法对象。形状、类型和设备均未改变，元数据检查无法辨别含义。可以让每份拓扑持有完成计数，向最后一次反向和重放登记使用者。只有成功观察到对应完成事件、全部读者释放后，缓冲区才回到池中。不能持有这么久时，保留独立快照或推迟接纳新请求。

**9**　新残差为 $(0,-13)$，第二个点贡献 $-13(-12,-4)=(156,52)$。错误实现交出 $(0,52)$。若两项目标恰好等于预测的 $(2.5,-14)$，两份程序的残差与训练梯度都为零。还需用非零、不对称的方向检验混合导数。

**10**　运行时图中有两处 AOT 反向准备动作，随后分别能找到平方求导与按编号读行。`call_hook` 的结果进入 `call_accumulate_grad`。两份合法输入的叶子梯度也分别符合一次减半。三类证据能把工作和最终写入连起来。这个记录后端执行原图，未证明任何单核融合。

**11**　两条 GE 输出分别交出损失和汇聚表。编号属于可由原输入恢复的返回项，反向的第三个输入来自调用者给出的上游标量。别名使旧内容的寿命成为必须遵守的条件。若在最后使用前修改原对象，可能触发版本检查，也可能在某些未受监视的路径读错。应先明确所有权并加换版拒收用例。

**12**　先测按段长直接归约及对应反向。再测入口展开一次并复用于前向和反向。第三种可比较按段完成前向、按需要在反向临时生成编号的程序。完整编号若为 int64 占 256 KiB，段长只占 8 KiB。后者是否节约峰值，还要把展开临时区和实际回看次数计入。先单测目标构建上的分段归约、展开、读行及梯度转换。逐步换版时，入口的展开与传输必须进入计时。若已有按段实现或复用编号的路线在真实分布上满足峰值、时延和训练质量目标，且归约不在关键路径，就应停止为这份请求另写专用核。

<a id="s14-11"></a>

## 14.11　本章总括　画一条线，沿着两边读

回到开头。假设所有工具都暂时拿不到，你还可以在白板上画一条竖线。左边写已经算完的前向，右边写尚未到来的梯度请求。从右边最关心的一行结果开始，倒着找它需要的每一份材料。

第三条消息要读节点 2 的梯度。借用左边的编号，就要让它活到右边。只传段长，就得记住原来的顺序。若提前展开，连报错时刻都可能改变。三种安排都要求两边说的是同一次投递。

重算读到了新网格，损失仍是 45。力值正确却丢掉了参数依赖，损失仍是 85.625。**交给未来的数，属于哪一次计算？将来还能沿什么关系问下去？**

![图 14-38　从右侧的一行梯度向左追。每穿过一次分界，写出来源、有效期和重新得到它的代价](figures/memory.svg)

最后再把那条线拉宽成一段时间。线上少了 64 KiB，反向的最高水位可以原封不动。少了一个返回槽位，原输入还要活到最后。补上一个转换，兼容性问题解决了，用户却可能更愿意沿用已有编号。只有把存储、等待和真正执行的工作放回同一份请求，才能给这些改动定价。

下一章让三条消息变成五条，再改变节点数。哪些请求还能复用这张图？为了复用，系统又愿意多付多少代价？

**每一条从前向通往反向的边，都是一次给未来的承诺。先问届时还能不能拿到同一份答案，再决定现在存、到时算，还是让两边共享已有的那一份。**

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [编译器与计算图](../README.md) · [上一章](../ch13/README.md) · [下一章](../ch15/README.md)
