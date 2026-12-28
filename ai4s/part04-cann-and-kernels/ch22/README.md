# 第 22 章　FFT、复数计算与科学计算数学库

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [CANN、硬件架构与领域算子库](../README.md) · [上一章](../ch21/README.md) · [下一章](../ch23/README.md)

[随章实验与运行说明](lab/README.md) · [参考资料](references.md)

> 读取文件的代码段使用本章目录下的实验输出。先按实验手册生成所需记录，再按[命名约定](../../guide/experiments.md)区分轮次。文中的实测值可直接用于跟算。

<details>
<summary>本章目录</summary>

- [22.1 减到八分之一的是哪一段工作](#s22-1)
- [22.2 让一个亮点替我们检查整条路径](#s22-2)
- [22.3 给库的一个步幅，究竟跨过几个数](#s22-3)
- [22.4 沿着 257 追到 272](#s22-4)
- [22.5 逆变换已经写好了，为什么还要两份反向](#s22-5)
- [22.6 计划里有地址吗，命中以后还用分配吗](#s22-6)
- [22.7 缓存的十个位置够不够](#s22-7)
- [22.8 把复制追到下一位消费者](#s22-8)
- [22.9 如果确实只需要前十六项](#s22-9)
- [22.10 回到那两张差一微秒的报告](#s22-10)
- [22.11 把第一次准备也放回用户的请求](#s22-11)
- [22.12 实验课　复查一份频域加速申请](#s22-12)
- [22.13 本章总括　计划可以留，亮点已经走了](#s22-13)

</details>

你在评审一层天气模型的移植方案。每条线上有 512 个网格点。模型组把参与特征混合的频率位置从 128 个减到 16 个。提交给你的两张昇腾训练报告，一张写着 897 微秒，另一张写着 896 微秒。**哪张是改过的？**

两份工作差八倍的那个地方，似乎没有出现在用户的时钟上。有人想重写快速傅里叶变换，有人想把变换结果缓存起来，还有人指出每次只用开头十几个数，建议换成两次矩阵乘。批准其中哪一项，你需要看到什么证据？

本章用一个可以拆开复测的频域层回答这份申请。先找出模型把工作量减在了哪里，再跟着一份输入从 PyTorch 走到设备。在那里，我们会遇到一行只交出 257 个数、却给 272 个数留了位置的频谱。把这行数追到反向和下一层之后，才回到最初的三个建议。

<a id="s22-1"></a>

## 22.1　减到八分之一的是哪一段工作

<a id="s22-1-1"></a>

### 22.1.1　先写出用户在等什么

一张网格表上的数，例如经过编码的温度特征，在相邻位置上常常相近。为了把远近不同的变化分开处理，模型可以换一个表示。把一条线上起伏缓慢的部分放在前面，把起伏快的部分放在后面。每一种固定快慢的起伏，称为一个**频率模式**。下节会用四个数把它真正算出来。现在你只要记住，原来用位置作下标，换完表示以后，用起伏的次数作下标。

想象一天的气温曲线。升温和降温大致构成一个周期，早晚两段都经过某个气温值。知道每天起伏一次、起伏有多大，还不足以确定午后几点最热。还要知道这次起伏落在什么地方。这就是后面一份频率系数需要两个实数的原因。

[傅里叶神经算子（FNO）](https://arxiv.org/abs/2010.08895) 在这样的表示上学习怎样把输入通道变成输出通道。一个位置的改变会影响很多频率系数，一个频率系数的改变也能传到许多位置。模型可以通过这条路让相距很远的点互相影响。与此同时，给每个点单独作一次通道变换，保留一条局部更新的路。两路在原网格上相加。

这正是工程师应该先找的会合处。用户拿到的仍然是 **512 个位置各自的输出**。如果只交回十六组频率系数，局部支路手里还是五百多行按位置排列的特征，两者没法逐项相加。

![图 22-1　从最右边的加法往回找，在哪个位置以前允许两路使用不同的下标](figures/meet.svg)

我们用一条坐标轴把执行问题做小。输入 X 有 B 个样本，每份有 C 条通道，每条线上 N 个实数。输出通道数是 O。这一层保留频域更新、逐点线性更新和相加，暂时拿掉激活、偏置和层间状态。用合成输入，避免把某个数据集的误差要求混进系统测量。开头的两个时间就是这个教学层在一张 950DT 上的实测，包含输入和两组参数的梯度，不含优化器、数据装载和其他层。

天气模型常有更多坐标轴。[FourCastNet](https://arxiv.org/abs/2202.11214) 使用自适应傅里叶神经算子。其频域通道变换和本章的一张稠密权重表有区别。后面能带回天气系统的是找全尺寸工作、辨认变换约定和验证计划的方法。具体的时延需要回到模型重新测量。

<a id="s22-1-2"></a>

### 22.1.2　给六个动作标上形状

取 B=8、C=16、O=16、N=512。一共 128 条信号。给每条实信号做一次实输入傅里叶变换，库可以只交出从编号 0 到 256 的复数系数。这种只存一侧的表示叫**单边谱**。记它的长度为 K。先把计算 K 的规则写在旁边，K 等于 N 整除二再加一。再另设一个名字 M，表示模型实际保留并混合的频率位置数，包含编号 0。

现在把一次调用写开。下面是可在 CPU 上执行的参照。`q.w` 的最后一维把实部和虚部并排保存。`view_as_complex` 把这一对实数当成一个复数。`einsum` 的三个字母组会在下一章深入，这里只需看出 c 在结果中消失了。消失的那一维就是要求和的输入通道。

```python
import torch
from spectral import batch
q = batch(n=512, m=16)
x, w, v, h = q
f = torch.fft.rfft(x, dim=-1, norm="ortho")
a = f[:, :, :16]
z = torch.einsum("bck,kco->bok", a, torch.view_as_complex(w))
p = f.new_zeros(8, 16, 257)
p[:, :, :16] = z
u = torch.fft.irfft(p, n=512, dim=-1, norm="ortho")
y = u + v @ x
print(f.shape, z.shape, y.shape)
```

第一行变换让每一条信号独立换一次表示。缩写 FFT 指快速傅里叶变换，r 表示输入为实数。接着只取最前面 M 个位置。对于固定的一对样本 b 和频率 k，a 中有 16 个数，与这个 k 专属的 16×16 复数矩阵相乘，得到 16 个新数。各个频率在这次混合中彼此独立。

接下来 z 的最后一维只有 16，如何让逆变换知道要回到哪里？这里直接准备一张长度 257 的表，把前 16 项写进去，后 241 项全部留零。`irfft` 取回 512 个实数。最后，形状为 16×16 的实矩阵 v 对每个样本、每个位置做一次相同的通道映射，两路相加。

|边界|形状|每项的表示|只把 M 从 128 改为 16|
|---|---|---|---|
|原输入|8 × 16 × 512|实数|不变|
|正变换输出|8 × 16 × 257|复数|不变|
|选出的频带|8 × 16 × M|复数|逻辑长度改变|
|混合后的频带|8 × 16 × M|复数|矩阵数量改变|
|本程序交给逆变换的表|8 × 16 × 257|复数|填入新值的范围改变|
|相加前的两路结果|各 8 × 16 × 512|实数|不变|

![图 22-2　沿着频率编号读。先在 257 个位置中圈住 16 个，再沿逆变换的输入寻找另外 241 个位置](figures/band.svg)

<details>
<summary>对照例题 · 真正缩短了哪一张表</summary>

| 条件 | 结果与判断 |
|---|---|
| 保留频率位置 16 | M 为 16。每条线先算 257 项，混合 16 项，补 241 个零。共需 32,768 项复数乘积，局部支路仍有 1,048,576 项实数乘积。 |
| 保留频率位置 257 | M 为 257。每条线先算 257 项，混合 257 项，补 0 个零。共需 526,336 项复数乘积，局部支路仍有 1,048,576 项实数乘积。 |

</details>

在常见的大模型接口中，若真正把输入序列从 128 个位置截到 16 个，再交给逐位置的前馈层，第一份投影矩阵乘就能少处理很多行。本例的截断发生在第一次变换**之后**。把切片往前挪到 X 上，取到的是空间上的前 16 个点。那样连网格的其余部分都没读，不会得到原先那 16 个系数。

<a id="s22-1-3"></a>

### 22.1.3　在真实调用者里找那把剪刀

打开 NeuralOperator 固定版本的 [SpectralConv 前向](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L449-L472)。先从输入尺寸得到频谱尺寸。实输入路径只把最后一个变换轴的存储长度改成一半多一个，随后调用 `rfftn`。往下看[输出频谱的分配](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L477-L491)和[权重与输入切片](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L514-L546)。到把选中的输入和权重交给 `_contract` 时，正变换已经返回了。

读代码时有两个易错的计数。一个是把配置中写的模式数原封不动地当作存储长度。另一个是把所有空间轴都除以二。直接在混合边界打印被选出的维度，可以避开第一个错误。沿调用实变换时的轴列表找到最后一根轴，可以避开第二个错误。本文所有 M 都指**实际参与混合的单边位置数**。

逆向读一次[输出变换的分支](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py#L552-L588)。在实输入的多维情形，它还可能先对其他轴做复数逆变换，显式处理边界后，再沿最后一轴做实数输出的逆变换。调用次数会随所选分支而变。只在分析器里搜索一个 `irfftn`，完全可能漏掉相同任务的另一种做法。

![图 22-3　找到最后一次还能改变正变换长度的位置。继续向右，标出真正使用保留频带的那一次调用](figures/caller.svg)

<a id="s22-1-4"></a>

### 22.1.4　先算一笔上限，再去量

只数通道混合。每个样本、每个频率，要把 C 个输入送给 O 个输出。按每一项复数乘积计，工作量为 B×M×C×O。M 为 128 时有 262144 项，降到 16 时剩 32768 项。这个八倍是真实的。可是局部支路还有 8×512×16×16，即 1048576 项实数乘积。一次复数乘法和一次实数乘法付出的代价不同，不能把这两行直接相加报出时间比例。

如果有一段严格串行的请求，原先只有四分之一的时间属于这次混合，把它提速八倍，总时间将从 1 降至 0.75 加 0.25 除以 8，即 0.78125。最多只能快到原速度的 1.28 倍。若执行排在另一条更长的支路后面，还要看谁是最后一个到达加法的。

![图 22-4　把原时钟等分成 32 格。压短混合部分之后，数一数仍然保留了几格](figures/share.svg)

<details>
<summary>对照例题 · 把节省的时间放回全层</summary>

| 条件 | 结果与判断 |
|---|---|
| 混合占比 % 25，局部提速倍数 8 | 原先占 25%。若其余串行开销不动，总时间剩 78.125%，整体为原速度的 1.28 倍。 |
| 混合占比 % 100，局部提速倍数 8 | 原先占 100%。若其余串行开销不动，总时间剩 12.5%，整体为原速度的 8 倍。 |
| 混合占比 % 25，局部提速倍数 2 | 原先占 25%。若其余串行开销不动，总时间剩 87.5%，整体为原速度的 1.1429 倍。 |

</details>

现在把四分之一这个假设擦掉。开头的实测相差不到两微秒。至少有三个解释还活着。变换和局部工作可能太多。混合虽少了七分之八的乘积，实际提交的小任务数却可能几乎没变。还可能是在某些请求中，变换开始前反复做了准备。为了拆开它们，需要一个任何实现都能在纸上核对的输入。否则，最快的实现也可能只是少交了一部分答案。

<a id="s22-2"></a>

## 22.2　让一个亮点替我们检查整条路径

<a id="s22-2-1"></a>

### 22.2.1　为什么需要保留一对数

把一条线缩到四个点，第 1 号点为 1，其余为零。下标从零开始，所以输入是 [0,1,0,0]。我们叫它移位脉冲。它有一个好处，变换以后每个频率都能看到它。任何位置的重排、符号变更、尺度差异，都有机会露出来。

把两个数 a、b 写成一个复数 a+ib。可以把它看成从原点指向平面上 (a,b) 的箭头。横坐标叫实部，纵坐标叫虚部。长度是幅值，方向是相位。i 表示逆时针转四分之一圈。连续转两次指向反面，所以 $i^2=-1$。把方向关于横轴翻过去，得到 a−ib，这个操作叫取共轭。

变换的计算方法也可以靠转动看清。对编号为 k 的频率，把第 j 个样本放在一支方向已经顺时针转过 $kj/N$ 圈的单位箭头上，用样本值乘这支箭头，然后把所有箭头相加。用 $e^{i\theta}$ 表示坐标为 $(\cos\theta,\sin\theta)$ 的单位箭头，刚才的计算就是

$$
F_k=\sum_{j=0}^{N-1} x_j\,e^{-2\pi i k j/N}.
$$

这行式子定义的是离散傅里叶变换（DFT）。FFT 是一类减少重复计算、求出同样结果的算法。库接口叫 FFT 并没有规定设备任务必须叫 FFT，也没有规定每个长度必须用同一算法。

在四点例子里，只有 j=1 会留下贡献。让 k 从 0 走到 3，箭头依次向右、向下、向左、向上。得到 [1,−i,−1,i]。

![图 22-5　从正右方开始，每换一个频率，顺时针再转四分之一圈。四支箭头为什么一样长](figures/pulse.svg)

<details>
<summary>对照例题 · 沿着线移动亮点</summary>

| 条件 | 结果与判断 |
|---|---|
| 亮点位置 1 | 位置 1 的完整谱为 \[1, −i, −1, i\]。四个幅值仍为 1。 |
| 亮点位置 3 | 位置 3 的完整谱为 \[1, i, −1, −i\]。四个幅值仍为 1。 |

</details>

换成第 0 号点亮，得到 [1,1,1,1]。如果测试程序只比较绝对值，它会报告两者完全相同。第 1 号点与第 0 号点之间的区别，全在被扔掉的方向里。做复数算子适配时，第一份验收数据就应该包含一次非零位移。

<a id="s22-2-2"></a>

### 22.2.2　沿相反方向把位置找回来

要恢复第 j 个位置，分别把第 k 支箭头逆时针转回 $kj/N$ 圈，求和，再除以 N。对我们的输入，尝试恢复第 1 号点时，四支箭头都会回到正右方，和是 4。除以 4 得到 1。恢复第 0 号点时，四支箭头原地不动，两两抵消。

|要恢复的 j|转回后第 0、1、2、3 支箭头|总和|恢复值|
|---|---|---:|---:|
|0|1，−i，−1，i|0|0|
|1|1，1，1，1|4|1|
|2|1，i，−1，−i|0|0|
|3|1，−1，1，−1|0|0|

现在故意把编号 1 的系数 −i 擦掉。先预测恢复的点 1。原来聚齐了四份，现在只有三份，所以只剩 0.75。更麻烦的是点 0 原来向上向下各有一份，现在向下的少了，结果带着虚部 0.25。只改一个系数已经破坏了实数输出的条件。

```python
import torch
from lesson import pulse
x = pulse(4)
z = torch.fft.fft(x)
print(z)
z[1] = 0
print(torch.view_as_real(torch.fft.ifft(z)))
```

![图 22-6　恢复点 0 和点 1。删掉同一支箭头，分别看哪个位置少了实部，哪个位置多出虚部](figures/undo.svg)

<details>
<summary>对照例题 · 如果只删一支箭头</summary>

| 条件 | 结果与判断 |
|---|---|
| 恢复位置 0，删去频率 编号 1 | 位置 0 的实部 0，虚部 0.25。已不能作为这一点的实数答案。 |
| 恢复位置 3，删去频率 编号 1 | 位置 3 的实部 0.25，虚部 0。再核对其余三点。 |
| 恢复位置 0，删去频率 没有 | 位置 0 的实部 0，虚部 0。再核对其余三点。 |

</details>

对一条实信号，编号 k 与 N−k 的旋转方向恰好关于横轴对称。每个实样本的贡献都对称，求和以后仍然如此。于是 $F_{N-k}=\overline{F_k}$，下标按 N 循环。完整频谱有这种配对关系，称为厄米对称。四点表中，只要留下 [1,−i,−1]，最后一个 i 就能从第二项恢复。`rfft` 只交出这一侧。使用 `irfft` 时，改动一个内部位置就隐含着改动它的另一半。

<a id="s22-2-3"></a>

### 22.2.3　同样五个复数，最后一个槽的身份不同

当 N=8，留下 0 到 4。1 与 7 配对，2 与 6 配对，3 与 5 配对。0 与自己配对。4 也与自己配对，因为 8−4 仍然是 4。一个数若与自己的共轭相同，虚部只能为零。第 4 项在相邻样本上交替变号，叫作奈奎斯特频率。

当 N=9，仍然留下 0 到 4。第 4 项的另一半却是 5。第 4 项可以带有非零虚部。**只看输出缓冲区的长度，无法决定是否应该把最后一项的虚部清零。**

![图 22-7　把 8 点和 9 点的完整频谱对齐。沿着 4 号槽的配对线走，哪一张表需要保住它的虚部](figures/parity.svg)

<details>
<summary>对照例题 · 同样五个槽，最后一个虚部去了哪里</summary>

| 条件 | 结果与判断 |
|---|---|
| 原长为 9 关，恢复点号 1 | 原长 8，只给第 4 项填 i。位置 1 为 0，末槽的反向倍率为 1。 |
| 原长为 9 开，恢复点号 1 | 原长 9，只给第 4 项填 i。位置 1 为 -0.076，末槽的反向倍率为 2。 |
| 原长为 9 关，恢复点号 7 | 原长 8，只给第 4 项填 i。位置 7 为 0，末槽的反向倍率为 1。 |

</details>

故意让五个位置中只有最后一个为 i。调用者告诉库原长为 8，这份输入的最后一个虚部会被忽略，恢复结果全为零。原长为 9 时，同一个 i 必须参加合成，还会带上它未存储的共轭 −i。看看第 1 个点。两项实部加起来是 $-2\sin(8\pi/9)$，除以 9 约为 −0.0760。

```python
import torch
p = torch.zeros(5, dtype=torch.complex128)
p[4] = 1j
print(torch.fft.irfft(p, n=8))
print(torch.fft.irfft(p, n=9))
```

[PyTorch 2.10 的 irfft 接口](https://docs.pytorch.org/docs/2.10/generated/torch.fft.irfft.html) 在没有传 n 时，按一个偶数原长解释单边谱。五个位置会恢复成八个样本。把原长 9 的脉冲交给它，真实的第 1 个点从 1 变成约 0.9792，第 0 个点从 0 变成约 0.1175。此时在尾巴补一个零，虽然恢复了长度，所有已经算错的位置都还在那里。

<a id="s22-2-4"></a>

### 22.2.4　形状完全相同也要做的两次试验

前面的手算把除以 N 全留给逆变换。PyTorch 将这对约定称为 `backward`。也可以正向除以 N、反向不除，叫 `forward`。还有一种是两次都除以 $\sqrt{N}$，叫 `ortho`。本章的层采用第三种。每种约定独立使用都能往返，但跨库交接才是真考验。四点脉冲正向没有缩放，逆向却按 `ortho` 只除以 2，最后就会亮起一个值为 2 的点。

再把脉冲摆到一张 5×5 的网格上。亮点在第 1 行、第 2 列。沿两轴做实变换，压缩最后一轴，得到 5×3。为了让下游按频率连续地取数，把这张表转置成 3×5。现在要沿交换后的轴序逆变换，**结果里的行和列也交换了**。如果原接口仍然按行、列读，两个轴恰巧等长，这个错误连形状都不会变。

```python
import torch
x = torch.zeros(5, 5, dtype=torch.float64)
x[1, 2] = 1
f = torch.fft.rfftn(x, dim=(0, 1))
y = torch.fft.irfftn(f.T, s=(5, 5), dim=(1, 0))
print(y.shape, torch.nonzero(y > .99))
torch.testing.assert_close(y.T, x)
```

![图 22-8　两张同样大小的表。观察亮点从哪一行走到了哪一列，再判断转置应该留给哪位消费者](figures/axes.svg)

<details>
<summary>对照例题 · 只核对形状能发现什么</summary>

| 条件 | 结果与判断 |
|---|---|
| 把输出换回原轴序 关 | 形状为 5 × 5，亮点在 (2, 1)。 |
| 把输出换回原轴序 开 | 形状为 5 × 5，亮点在 (1, 2)。 |

</details>

二维还揭示了一个不能照搬一维结论的地方。某个二维频率 (p,q) 的伙伴为 (−p,−q)，下标分别按对应的轴长循环。即使 q=0，(1,0) 的伙伴也可能是 (4,0)。整列的虚部不能随意清零。在刚才的实验里，`f[1,0]` 约为 0.3090−0.9511i。此时再回去读 22.1 的分步逆变换，就会理解为什么它先把其他轴变回位置，之后才按一条条一维实信号处理边界。

给这份接口带走四个字段。原长决定最后一个槽如何解释，轴序决定谁在被变换，缩放决定数值要乘多少，配对决定哪一半能够省下。下一步再加上步幅。它决定库到哪里寻找这一对数。

<a id="s22-3"></a>

## 22.3　给库的一个步幅，究竟跨过几个数

<a id="s22-3-1"></a>

### 22.3.1　把一对数看成一项，地址没有变

第 5 章遇到过把两个实数配成一个复数时的对齐问题。现在需要把这个判断写进库的参数。先取一块很小的存储，每个实数占 8 字节，连续存放两份样本、三条通道、四个位置，每个位置又有两个数。

```python
import torch
a = torch.arange(48, dtype=torch.float64).view(2, 3, 4, 2)
z = torch.view_as_complex(a)
print(a.stride(), z.stride())
print(a[1, 2, 3], z[1, 2, 3])
assert a.data_ptr() == z.data_ptr()
```

第一种看法，a 的步幅是 [24,8,2,1]。第 1 份样本、第 2 条通道、第 3 个位置的实部在偏移 24+16+6=46，虚部紧挨着在 47。算到字节，实部距离起点 368 字节。第二种看法，z 的步幅是 [12,4,1]，同一个复数的偏移是 12+8+3=23。现在每个元素占 16 字节，23×16 仍是 368。

![图 22-9　沿两把尺子把第 23 个复数和第 46 个实数对齐。向右走一项，各走了多少字节](figures/units.svg)

<details>
<summary>对照例题 · 共用同一处起点</summary>

| 条件 | 结果与判断 |
|---|---|
| 复数偏移 23 | 第 23 个复数占实数偏移 46 与 47。首字节偏移 368 B。 |
| 复数偏移 0 | 第 0 个复数占实数偏移 0 与 1。首字节偏移 0 B。 |

</details>

这两份张量共享起点。把这一步登记成一次实际的数据排列会多算一份内存搬运。反过来，如果外部接口要求用复数作单位的步幅，把 a 的 8 当作相邻通道的距离，下一次读取就会跳过整条通道。

[view_as_complex 的输入要求](https://docs.pytorch.org/docs/2.10/generated/torch.view_as_complex.html) 包括末维长度 2、这根轴上步幅为 1，以及其他轴的步幅为偶数。本次安装件还有一个值得主动试的条件。切掉最前面的一个实数，再把其余十六个数排成 8×2。PyTorch 仍会报告连续。但第一对从原存储的奇数位置开始，复数视图无法用整数表示这个起始偏移。

```python
import torch
b = torch.arange(17, dtype=torch.float64)[1:].view(8, 2)
print(b.is_contiguous(), b.storage_offset())
try:
    torch.view_as_complex(b.contiguous())
except RuntimeError as e:
    print(str(e).splitlines()[0])
print(torch.view_as_complex(b.clone())[:2])
```

已经连续的输入上再调用一次 `contiguous`，可能直接拿回同一个对象。这个小例子需要一次确实获得新起点的复制。更理想的修复位置是产生这份错位切片的上游。

<a id="s22-3-2"></a>

### 22.3.2　一批信号的起点相隔多远

库的批量变换接口经常把问题问得更具体。要做几条变换？沿同一条信号走一步，要跨多少项？从这条信号的头走到下一条信号的头，又要跨多少项？分别叫批数、元素步幅和批距。

用两条长度为四的信号 [a,b,c,d] 和 [p,q,r,s] 练一次。按行放置，顺序是 a b c d p q r s。步幅 1，批距 4。按采样时刻交错，次序为 a p b q c r d s。步幅 2，批距 1。找第二条信号上的第 2 个样本 r，前者从偏移 4 走两步到 6，后者从偏移 1 走两步到 5。

![图 22-10　两张表使用同一条地址公式。沿第二条信号找到 r，再把步幅错误地换成另一种布局的值](figures/weave.svg)

<details>
<summary>对照例题 · 改变批距，保持逻辑下标</summary>

| 条件 | 结果与判断 |
|---|---|
| 信号编号 1，样本编号 2 | 要读 r。整条存放的偏移 6，交错存放的偏移 5。 |
| 信号编号 0，样本编号 2 | 要读 c。整条存放的偏移 2，交错存放的偏移 4。 |
| 信号编号 1，样本编号 3 | 要读 s。整条存放的偏移 7，交错存放的偏移 7。 |

</details>

对 B=8、C=16 的输入，正变换之前可以把 128 对样本和通道编号合在一起，作为 128 条独立信号。按通道放完整的线，形状仍为 [8,16,512]，步幅 [8192,512,1]。若每个时刻先把所有通道、所有样本放好，再沿着时间推进，用相同的逻辑下标看，步幅将变成 [16,1,128]。第 b 个样本的第 c 条线在两种布局中都是第 16b+c 条。

```python
from spectral import batch, interleave
q = batch()
a = interleave(q.x)
print(q.x.stride(), a.stride())
b, c, j = 1, 2, 3
for t in (q.x, a):
    offset = sum(k*s for k, s in zip((b,c,j), t.stride()))
    print(offset, t[b,c,j].item())
```

按通道整行存放时偏移为 9219。交错批的偏移为 402。两项的值相同。传给一维实变换库时，描述第一种输入用步幅 1、批距 512，第二种用步幅 128、批距 1。若库输出都要求一行 257 个连续复数，输出的步幅与批距又统一成 1 和 257，单位改成了复数。

这里能合批，是因为 (b,c) 每沿展平次序走一步，下一条线的起点都移动同一个距离。若同一个样本中相邻通道相隔 512，样本之间又额外隔了一块填充，跨样本那一次就不再相同。要么分成多次调用，要么选择能描述这个嵌套结构的接口，要么先整理一次。只检查最后一维连续，推不出批距是否合法。

<a id="s22-3-3"></a>

### 22.3.3　逻辑上截掉一个尾巴，物理上还留下多少

把频率移到最前面，下一步好直接为每个频率做一次小矩阵乘。先用第 1 小节的 z。把轴换成频率、样本、通道，步幅从 [12,4,1] 变成 [1,12,4]。只是换了一套坐标。再把它确实排成连续的新表，步幅才变成 [6,3,1]。

回到本章主例。用两个 FP32 保存一个复数，每项 8 字节。只留下 16 个位置，逻辑容量是 8×16×16×8=16384 字节，恰好 16 KiB。现在交出三张完全相同的表。

```python
from spectral import batch, transform
f = transform(batch().x)
wide = f.permute(2, 0, 1, 3).contiguous()[:16]
view = f[:, :, :16].permute(2, 0, 1, 3)
narrow = view.contiguous()
for a in (wide, view, narrow):
    print(a.shape, a.stride(), a.untyped_storage().nbytes())
```

这段代码默认在 CPU 上运行。`transform` 先做实变换，再把复数展开成最后一维的两个分量。第一条路 wide 先移动并复制所有 257 个位置，再截取前 16 个。第二条路 view 只改变读法。第三条路 narrow 把需要的 16 个位置另存一份。每条路都可以用相同的 [16,8,16,2] 向下一层交付。

|交付物|CPU 关联存储|950DT 关联存储|仍引用哪一份|
|---|---:|---:|---|
|wide|257 KiB|257 KiB|重排后的全表|
|view|257 KiB|272 KiB|正变换返回的原表|
|narrow|16 KiB|16 KiB|单独复制出的短表|

![图 22-11　沿三条路径分别数有效元素和仍有引用的存储。浅色尾部即使没有被下一层读取也可能不能释放](figures/retained.svg)

<details>
<summary>对照例题 · 同一张 16 KiB 短表会留住多少存储</summary>

| 条件 | 结果与判断 |
|---|---|
| 取法 view，切换到 CPU 关 | 不连续，步幅 \[2, 8704, 544, 1\]。关联存储 272 KiB。仍指向原始频谱。 |
| 取法 wide，切换到 CPU 关 | 连续，步幅 \[256, 32, 2, 1\]。关联存储 257 KiB。已分配另一份。 |
| 取法 view，切换到 CPU 开 | 不连续，步幅 \[2, 8224, 514, 1\]。关联存储 257 KiB。仍指向原始频谱。 |

</details>

数据见 [CPU 的 places](lab/README.md#data-places-json) 与 [昇腾的 tasks](lab/README.md#data-tasks-json)。第一行的短表在两边都报告连续。它依然让整份重排存储活着。第二行在昇腾上甚至比重排后的全表还大。沿一条信号的 257 个位置读完，去下一条信号时还要跳过 15 个复数。第三行多做了一次复制。如果原表仍有其他用户，这次复制一开始还会增加占用。只有原表能够提前释放，缩短其存活时间的好处才会兑现。

关联存储不是三条路径各自的峰值。我们也不能由这个表直接选 narrow。先把那额外的 15 个位置找出来。它们是上游数据带来的填充、PyTorch 在入口做的变换，还是库内部生成的？

<a id="s22-4"></a>

## 22.4　沿着 257 追到 272

<a id="s22-4-1"></a>

### 22.4.1　把一次 Python 调用拆成两个问题

拿一行 `torch.fft.rfft(x, dim=-1, norm="ortho")` 去设备报告里找同名任务，可能一无所获。先在框架源码里查它把什么交给后端，再根据后端实际接到的参数预测能看到哪些任务。

从 [ATen 的 rfft 和 irfft 入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L392-L410) 开始。正向这次调用把两个开关同时置为真。`forward` 指变换方向，`onesided` 表示只交出单边。继续进入 [fft_r2c](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L222-L246)，R2C 的意思是实数输入、复数输出。

第一步检查输入，再经过类型处理。第二步把 −1 解释为最后一根轴。当形状是 [2,4,512] 时，这就是轴 2。第三步决定长度。本次没有传 n，取这一轴原有的 512。第四步把字符串翻成[方向相关的缩放约定](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L113-L130)，`ortho` 对应除以长度的平方根。最后，没有预先指定输出张量的这次调用落到 `aten::_fft_r2c`。我们要查的分派名已经变了。

反向读 [fft_c2r](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L198-L219)。C2R 在这里指从复数系数恢复实数信号。注意这里说的是模型**前向执行中的逆变换**。自动微分的反向还有另一段程序。上一节的短频谱 z 只有 M 个位置，当指定 n=512 时，这里会先检查有没有 257 个输入项。短了就进入 [resize_fft_input](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SpectralOps.cpp#L132-L157)，用常数填充。长了可以直接切片。

![图 22-12　标出 Python 参数消失的位置。跟着最后一根轴的长度走，找出一个只给 16 项的逆变换请求何时又变成 257 项](figures/frontend.svg)

<details>
<summary>对照例题 · 删掉显式补零以后</summary>

| 条件 | 结果与判断 |
|---|---|
| 直接给短频带 关 | ZerosLike → Transpose → ConcatD → Transpose → Slice → ReverseV2 → Neg → ConcatD → MatMulV3 → BatchMatMulV3 → Transpose → Mul |
| 直接给短频带 开 | Transpose → PadV3 → Transpose → Slice → ReverseV2 → Neg → ConcatD → MatMulV3 → BatchMatMulV3 → Transpose → Mul |

</details>

现在可以给“删掉补零”做一份负对照。一个版本由调用者分配尾部的零并拼接，另一个只写 `irfft(z,n=512)`。前者在 [restore](lab/spectral.py) 里叫 pad，后者叫 short。两条路核过数值以后，再去查任务。

```python
from clocks import load
r = load("work/first/tasks.json")
for k in ("pad", "short"):
    u = next(a for a in r["events"]["windows"] if a["case"] == k)
    print(k, [a["Type"] for a in u["tasks"]])
```

在本次昇腾采集中，pad 窗口中有 ZerosLike 和两次 ConcatD。short 中那份显式的零不见了，变成一次 PadV3，仍然还有一次 ConcatD。为什么不把最后这次拼接也归到模型的补零上？两条路径里共有的逆变换还要组织共轭一侧。先看[逆变换的重组步骤](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L275-L303)，再把属于被替换部分的工作单独扣出来。仅比较 Python 行数，会把挪到框架里的填充当成节省。

<a id="s22-4-2"></a>

### 22.4.2　从安装件查到两个候选

本章 CPU 为 aarch64 上的 PyTorch 2.10.0，提交 449b1768。看到 [mkl 目录下的实现](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/mkl/SpectralOps.cpp#L205-L220)，不能就此判定使用了 MKL。读者环境安装头文件 `ATen/Config.h` 里，`AT_MKL_ENABLED()` 是 0，`AT_POCKETFFT_ENABLED()` 是 1。对应的 [PocketFFT 调用](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/mkl/SpectralOps.cpp#L278-L306) 接收形状、输入和输出步幅、轴及缩放。后面独立测试的 FFTW 是另外一份程序。

到昇腾这边，作者环境是 CANN 9.2.1、Ascend950DT_9582、torch_npu 2.10.0.post7，扩展提交 3363ea59。该提交的 op-plugin 子模块指向 79a42714。把分派查深一层。

```python
from clocks import load
d = load("work/first/board.json")["reg"]
for k in ("fft_rfft", "_fft_r2c", "_fft_c2r", "_fft_c2c"):
    print(k, [s for s in d[k] if s.startswith("PrivateUse1:")])
```

在这个安装件上，`fft_rfft` 的设备键对应组合实现，`_fft_r2c` 才显示来自 RegisterNPU 的设备登记。与 [op-plugin 的三个底层接口](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/config/op_plugin_functions.yaml#L195-L211) 对上以后，继续找函数定义。仓库中确有一个[调用 aclRfft1D 的实现](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FftRfftKernelNpuOpApi.cpp#L40-L81)。但仅凭这个名字，无法解释本次分派和后面的两次矩阵乘。

这次该打开的恰好是一个文件名写着 c2c 的文件。[里面的 _fft_r2c](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L539-L567) 先确定逻辑输出长度，再做兼容性选择。一条路通过 [动态检查的宏](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L73-L88) 查找相应执行入口。若库函数可用且具体请求符合条件，可以进入 [ASD SIP 执行分支](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L443-L486)，通过句柄提交。找不到该入口时会走 `_exec_fft`。多根变换轴等条件也会改变选择。

![图 22-13　沿登记记录向下走。看到同仓库中另一个 API 名时，先问它在本次调用链上的哪一条边](figures/dispatch.svg)

<details>
<summary>对照例题 · 沿分派继续追一层</summary>

| 条件 | 结果与判断 |
|---|---|
| 重载 fft\_rfft | PrivateUse1: registered at /pytorch/build/aten/src/ATen/RegisterCompositeImplicitAutograd\_0.cpp:16568 \[math kernel\] |
| 重载 \_fft\_r2c | PrivateUse1: registered at ../torch\_npu/csrc/aten/RegisterNPU.cpp:34993 \[kernel\] |

</details>

下一步要给这两条候选找一项能把它们分开的证据。只问“是不是比上次快”不够。我们试着在采集以前，预测两次矩阵乘的形状，甚至预测多出来的那 15 个位置。

<a id="s22-4-3"></a>

### 22.4.3　预测第一次矩阵乘的两个输入

让 B=2，C=4，N=512，共八条信号。看 [普通执行分支的布局整理](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L162-L229)。它把变换轴移到便于处理的位置，备两块轮流写入的缓冲区。进入[按轴处理的循环](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L261-L314)以后，`get_plan` 给出若干因子和与之配套的系数矩阵。

为什么可以拆开？只需理解两步。原来的 512 个位置可以用一对下标描述，写成 j=32a+b，其中 a 在 0 到 15，b 在 0 到 31。固定 b 时，从 512 项里隔 32 项取一个，得到长度 16 的小组。这样的组有 32 个。把它代入第 22.2 节的方向公式，角度中的 kj/512 变成 ka/16 加 kb/512。第一部分正好只需要在这 16 个位置上转动，第二部分的修正与后续组合可以留到下一步。旋转可以预先写成数表，同一位置上的八条信号共用。

[计划的构造代码](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L217-L238) 先分解长度，再按规则把小因子合起来。看[分解、合并和排序](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L141-L215)与[这一版的限制](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L23-L29)。512 是九个 2 的乘积。先凑到 32 用掉五个 2，余下四个凑成 16，整理以后得到 [16,32]。这不是所有 FFT 库都必须选择的分解。

![图 22-14　给一条信号编号 j=32a+b。固定 b 后每隔 32 取一个样本，再把八条信号共同组成第一次乘法的列](figures/factors.svg)

第一步有 32×8=256 组，每组交来 16 个实数。要得到 16 个复数，就要给出 32 个实分量。把旋转需要的系数按实部和虚部分成行，左边是 32×16，右边是 16×256。于是设备任务应该看到这两张表相乘。

第二步按上一步的 16 组结果分别进行。此时每次处理的 32 个数已经是复数，输入有 64 个实分量。看[系数矩阵尺寸的生成](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L85-L105)。单边输出在最后这个因子上取 32 整除二再加一，得到 17 个复数，即 34 个实分量。每组右边有八列。于是要找批数 16 的 34×64 乘 64×8。

![图 22-15　沿两次乘法追踪实分量数。圈出 16 组里的 17 个复数，再把它们与逻辑单边长度比较](figures/multiply.svg)

**16×17=272。** 这就是上一节多出来的行距。把“最后一个因子取半再加一”和“整个长度取半再加一”写在一起，就能看到它们为什么不同。按小组做的时候，那个加一出现了 16 次，按全长做的时候只出现一次。

在 [整理形状的代码](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L315-L344) 里找到最后一个因子被改变的位置。再看[输出与切片](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L357-L395)，先写到较宽的结果，再切成用户请求的形状。切片可以保留原步幅。去掉 15 个逻辑位置，不必把下一行的起点往回搬。

<a id="s22-4-4"></a>

### 22.4.4　换一个数，检验这条解释

如果只是为了某个固定的 16 项对齐边界填充，原长改成 513，K 仍为 257，多半还会看到 272。按照刚才的分解，513=19×27，27 由三个 3 组成。按 32 的合并上限，19 无法再与 3 相乘。此时最后一个因子是 27，取半后保留 14。因此我们会看到 19×14=266。两种解释作出了不同的预测。

```python
from clocks import load
r = load("work/first/board.json")
for n in ("512", "513"):
    win = next(a for a in r["events"]["windows"] if a["case"]=="R"+n)
    print(n, r["cases"][n]["ops"]["R"]["answer"])
    for a in win["tasks"]:
        if "MatMul" in a["Type"]:
            print(a["Type"], a["Input Shapes"])
```

|原长|第一次任务的两个输入|第二次任务的两个输入|每行交付|相邻行起点差|
|---:|---|---|---:|---:|
|512|[32,16] 和 [16,256]|[16,34,64] 和 [16,64,8]|257|272|
|513|[38,19] 和 [19,216]|[19,28,54] 和 [19,54,8]|257|266|

![图 22-16　同样长的输出换了不同的步幅。先用分解预测，再拿两次矩阵乘的输入形状交叉核对](figures/forecast.svg)

<details>
<summary>对照例题 · 把题里的 512 改成另一个长度</summary>

| 条件 | 结果与判断 |
|---|---|
| N 512 | 512 = 16 × 32。预测行距 16 × 17 = 272，实测 272。逻辑交付 257 项。 |
| N 480 | 480 = 16 × 30。预测行距 16 × 16 = 256，实测 256。逻辑交付 241 项。 |

</details>

两份采集均能找到相应的 MatMulV3 和 BatchMatMulV3。读 [route.py](lab/route.py) 与 [clocks.py](lab/clocks.py) 可以看到怎样把它们和其他调用隔开。每条调用之前完成准备，在它的标记区间结束前等待设备。按各任务的开始时刻和持续时间分组，逐一检查它完整落在哪个窗口内。采集工作会改变提交节奏，后面报时间另有一套关闭采集的程序。

分派、矩阵输入形状、改变长度后的非整齐步幅，三者共同支持本次执行走了矩阵分解这条路。可以据此选择下一步去检查系数表和转置。不需要推断整台机器没有安装另一个库，也不能用这个样本给所有卡和所有形状定性。

<a id="s22-5"></a>

## 22.5　逆变换已经写好了，为什么还要两份反向

<a id="s22-5-1"></a>

### 22.5.1　先问这一步欠谁一份梯度

模型的前向有两次变换。为简记，把实数到单边谱的调用记作 R，单边谱回实数的调用记作 I。沿执行顺序，输入经过 R、频率混合、I，最后与局部支路相加。反向时走另一条路。先给 I 一张按位置排列的反馈，求出单边谱上每个系数应得的梯度，记这份工作为 dI。穿过频率混合以后，需要把给 R 的单边谱反馈送回实数输入，这份工作记作 dR。

![图 22-17　把两根前向箭头反过来，分别标出进入反向和离开反向的形状。哪两步都从 512 走到 257](figures/reverse.svg)

以前向的形状看，dI 似乎就是 R，dR 似乎就是 I。真是这样，两份梯度都能直接重用前向函数。这项建议很有吸引力。我们可以把四点脉冲拿出来，分别试掉它的两个前提。

本节统一用 `ortho`，把缩放差异先排除。把一个复数看成并排的两个实数。实部增加一点对最终实数目标有多大影响，虚部增加一点又有多大影响，把这两份导数并成一个复数。这里就按这种方式读 PyTorch 交回的复数梯度。给定上游的实数反馈 h，等价于把本层输出 y 与 h 逐项相乘、相加，再求这个标量的导数。复数输出则分别对实部和虚部做这件事。

<a id="s22-5-2"></a>

### 22.5.2　I 的反向要为内部位置交两份贡献

以四点单边谱 [a,b+ic,d] 为例，首尾只取实数。恢复第 1 个位置时，完整表中编号 1 的系数乘 i，编号 3 的共轭乘 −i。分别展开，

$$
(b+ic)i=-c+ib,\qquad (b-ic)(-i)=-c-ib.
$$

两边的实部各有一个 −c。因此 $y_1=(a-2c-d)/2$。分母 2 来自 $\sqrt{4}$。如果只有第 1 个位置带着反馈 1，a 的导数是 0.5，d 的导数是 −0.5，b 的导数为零，c 的导数是 −1。合起来是 [0.5,−i,−0.5]。

直接把同一个脉冲交给 R，会拿到 [0.5,−0.5i,−0.5]。正好中间少了一倍。原因可以画出来。I 在恢复实数时让 b 和 c 同时决定了一对频率。求导时，两个位置对同一个主人产生的影响要加起来。首尾两个自配对的槽只有一份。

![图 22-18　固定只接收第 1 个点的反馈。两根线同时回到 c，沿线读出每一笔 −0.5](figures/double.svg)

<details>
<summary>对照例题 · 给同一份反馈找伙伴</summary>

| 条件 | 结果与判断 |
|---|---|
| 原长 8 | 从位置 1 开始，连续 3 项乘二。逐项倍率 \[1, 2, 2, 2, 1\]。 |
| 原长 4 | 从位置 1 开始，连续 1 项乘二。逐项倍率 \[1, 2, 1\]。 |

</details>

[PyTorch 的求导登记](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/tools/autograd/derivatives.yaml#L2915-L2925) 把三种底层变换分别交给对应的规则。在 [昇腾插件的 fft_c2r_backward](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2rKernelNpuOpApi.cpp#L24-L34)，先调一次 `_fft_r2c`，再从位置 1 开始选中 N−K 项，把实部和虚部一起乘二。代 N=8，K=5，从 1 开始取三项，保留最后一个槽不变。代 N=9，K 还是 5，现在取四项，必须把第 4 项也乘二。写成“跳过首尾”就会只在偶数样本上通过。

```python
from clocks import load
r = load("work/first/lesson.json")["points"]
for n in ("4", "8", "9"):
    print(n, [round(v) for v in r[n]["ratios"]])
```

用单点脉冲做这项检查还有一个小便利。它的所有系数幅值相同且非零，逐项取比值不会遇到零除。

<a id="s22-5-3"></a>

### 22.5.3　R 的反向不能把上游没有给的那一半补成共轭

换一个任务。R 只交给下游三个复数，下游也只会给三个复数的反馈。假设反馈分别是 [1+3i,2+2i,3+i]。只改变输入的第 0 个实数，三个系数的实部都增加一半的改变量，虚部都不变。于是这个位置的梯度是 (1+2+3)/2=3。

若直接调用 I，中间一项会被当作一对，给回 (1+2+2+3)/2=4。凭空多领了一份反馈。这里应当问的是“完整复数变换后只取前三个数”这次切片的反向如何做。被切走的项没有被下游使用，应该送回**零**。

```python
import torch
g = torch.tensor([1+3j, 2+2j, 3+1j], dtype=torch.complex128)
extra = g.new_zeros(1)
full = torch.cat((g, extra))
print(torch.fft.ifft(full, norm="ortho").real)
print(torch.fft.irfft(g, n=4, norm="ortho"))
```

第一行结果是 [3,−2,1,0]。用原函数的实际导数独立核对。

```python
import torch
from lesson import pulse
x = pulse(4).requires_grad_()
y = torch.fft.rfft(x, norm="ortho")
g = y.new_tensor([1+3j, 2+2j, 3+1j])
dx, = torch.autograd.grad(y, x, g)
torch.testing.assert_close(dx, x.new_tensor([3,-2,1,0]))
```

![图 22-19　把编号 3 分别填成共轭、填成零。只核对四个数中的第一个，就能否决哪条实现](figures/zerofill.svg)

<details>
<summary>对照例题 · 谁给了第 3 个位置反馈</summary>

| 条件 | 结果与判断 |
|---|---|
| 用中间项的共轭补齐 关 | 第 0 个输入的实梯度为 (1 + 2 + 3 + 0) / 2 = 3。被切走的坐标接收零。 |
| 用中间项的共轭补齐 开 | 第 0 个输入的实梯度为 (1 + 2 + 3 + 2) / 2 = 4。多出了一份下游没有给的反馈。 |

</details>

到 [fft_r2c_backward 的单边分支](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTr2cKernelNpuOpApi.cpp#L26-L54) 去找这些动作。它先向实数视图多加一个分量轴，给完整的长度申请零表，把已有部分复制到前面，再作为复数执行反方向的 `_fft_c2c`，最后只取实部。C2C 表示输入和输出都是复数。回到本章主例，模型自己从 257 取到 16 的切片在反向还要先从 16 回到 257。两次补表发生在不同的求导节点。

<a id="s22-5-4"></a>

### 22.5.4　拿两次分配检查这段代码

如果没有上面的推理，看到 257 个复数在反向产生一张长度为 512 的表，可能以为发生了错误扩容。现在反过来，可以先算出量级，再看实际分配。仍取八条线，每个分量为 FP32。

|时刻|新出现的逻辑对象|单份容量|
|---|---|---:|
|上游已经交付|8 × 257 个复数|16448 B|
|为切掉的一侧补零|8 × 512 × 2 个实数|32768 B|
|反方向的复数变换返回|8 × 512 个复数|32768 B|
|只取实部以后|8 × 512 个实数|16384 B|

在 [CPU 原件](lab/README.md#data-host-json) 的 `memory.dR512` 下找两次 `aten::empty`，各自独占的分配都是 32768 字节。父事件给出它们的来路。此时若再把父事件包含的字节加一次，就会重复记账。

```python
from clocks import load
r = load("work/first/host.json")
for event in r["memory"]["dR512"]:
    if event["own"] == 32768:
        print(event["name"], event["parents"])
print(r["cases"]["512"]["ops"]["dR"]["answer"])
```

实数梯度报告的步幅为 [4096,1024,2]，逻辑长度为 16384 字节，关联存储仍有 32768 字节。沿最后一维走一步跳过两个实数位置，中间那个正是未被选中的虚部。若这份梯度马上被下一步使用，强制连续化是否值得要看消费者。如果要把它排队保存很久，复制一份紧凑结果可能反而有利。作决定前还得查旧存储是否有别的用户。

![图 22-20　沿时间线找出零表和复数结果同时在场的时刻，再看实部视图为什么让第二块存储继续存活](figures/lifetime.svg)

<a id="s22-5-5"></a>

### 22.5.5　昇腾上多出来的十六兆从哪里查

在 [950DT 单项记录](lab/README.md#data-board-json) 中，dR 的标记区间有 ZerosLike、ViewCopy、Transpose、MatMulV3、BatchMatMulV3、Transpose 和 Mul。dI 中则能看见正变换任务之后的切片、乘法和写回。现在从四次调用中各选一个窗口，观察另一项容易被忽略的数字。

|八条线，长度 512|第一份完成时间中位数，μs|相对起点分配峰值增量，B|调用后保留增量，B|
|---|---:|---:|---:|
|R|74.96|16894464|17408|
|I|122.34|16893440|16384|
|dI|111.93|16894464|17408|
|dR|114.29|16908800|32768|

这些是四个相互独立的窗口。测 dR 时正向对象和上游反馈已经就绪，调用 `autograd.grad`，保留图以重复单测。每列完成时间来自 31 轮打乱顺序的同步窗口。峰值在另一个窗口清零统计后测量。不能把四个峰值相加当成整层峰值。

先算 dR。返回时多占 32768 字节，与实部视图的底层存储吻合。可是在调用中途，一度比原来多占约 16 MiB。我们在[第二种采集程序](lab/scale.py)中记录分配器的请求和释放次序，把同一个地址换成同一个小编号。下面读[实际事件](lab/README.md#data-scale-json)。

```python
from clocks import load
for name in ("R", "dR"):
    q = load("work/first/scale.json")["memory"][name]
    print(name, q["peak"], q["kept"], q["output"])
    for action, slot, size in q["stream"]:
        if action == "alloc" and size >= 32768:
            print(slot, size)
```

在第一份 dR 中，开始时申请 32768 字节。之后有三个这样的块。看最大那一次，四个都还没有释放，又申请了 16777728 字节。这五笔合计为 16908800 字节。最后只剩第二个大约 32 KiB 的块交给调用者。把同一地址在不同时刻的三次大申请都相加会大大高估峰值。

再独立核 R。最大一次附近有两块 32768、一块 17408，以及一块 16811520。合计 16894464。这次连求导都没有发生。**单凭十六兆这个数字就去删反向补表，连前向中同样大小的现象都无法解释。**

![图 22-21　用申请和对应的释放把横条画完整。在最高处画一根竖线，只把竖线穿过的条相加](figures/peak.svg)

<details>
<summary>对照例题 · 逐笔复算峰值</summary>

| 条件 | 结果与判断 |
|---|---|
| 阶段 I，逐笔按 512 B 取整 关 | 16384 + 32896 + 32896 + 16320 + 16794112 = 16892608 B。实测 16893440 B，相差 832 B。 |
| 阶段 R，逐笔按 512 B 取整 关 | 32768 + 32768 + 17408 + 16811520 = 16894464 B。实测 16894464 B，相差 0 B。 |
| 阶段 I，逐笔按 512 B 取整 开 | 16384 + 33280 + 33280 + 16384 + 16794112 = 16893440 B。实测 16893440 B，相差 0 B。 |

</details>

拿 I 再复算一次，却会遇到一笔差额。峰值附近的五项申请分别是 16384、32896、32896、16320 和 16794112 字节。相加得 16892608，比表里小 832。少算了哪一项？

先别急着找第六笔。沿[分配记录与统计更新](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L1470-L1491) 看，同一次分配把原始请求尺寸写进事件，把实际取得的块大小计入统计。再看[最小块大小](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L93-L102)和[取整分支](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/core/npu/NPUCachingAllocator.cpp#L2172-L2185)。把每一笔按 512 字节向上取整，两项 32896 各多占 384，16320 多占 64，合计正好补齐 832。两份记录都能这样复原。改变分配器的策略、额外填充或块的可分割条件后，应重新核对实际块大小。这里能成立的等式，不能当成所有配置的固定公式。

这里的两份轮换缓冲有[执行程序中的申请位置](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/FFTc2cKernelNpuOpApi.cpp#L217-L229)可对照。大的临时申请需要进一步把分配和具体库调用关联起来。仅凭分配器记录不能把它全部算给某一次矩阵乘，也不能把 PyTorch 统计的峰值当成整卡物理内存。若要申请改工作区，下一步应沿相同形状把每个库调用隔离，对齐其工作区查询与释放，再检查能否分时复用。

此时另一条线索出现了。R 和 dI 都调用了实数到单边的变换，dR 却多用了复数到复数的变换。若“老请求已经准备好了”是指前向两步都已做过，第一次训练仍可能缺一份准备。

<a id="s22-6"></a>

## 22.6　计划里有地址吗，命中以后还用分配吗

<a id="s22-6-1"></a>

### 22.6.1　先让同一份安排执行两次

把 512 拆成哪些小组，先处理哪个方向，几条信号可以并在一起，内存中相邻两列相距多远？把为了执行一次变换而提前做出的选择和准备保存起来，就得到一份**变换计划**。保存到哪里、里面装了什么，取决于具体的库。

先在 CPU 上拿一份真实计划。随书的 [many.cpp](lab/many.cpp) 独立链接 FFTW 3.3.11 单精度库。打开 `Storage` 与 `Pair`。每次同时变换 64 条实信号。输入名为 x，输出复数表名为 f，逆变换恢复到 y。先选择 n=512、输入按采样时刻交错。调用可以缩成下面几行。

```cpp
int n[] = {512}, half[] = {257};
auto plan = fftwf_plan_many_dft_r2c(
    1, n, 64, x, n, 64, 1,
    f, half, 1, 257, FFTW_ESTIMATE);
fftwf_execute(plan);
```

第一个 1 是变换的维数。n 是要变换的长度，64 是变换的条数。x 后面的 n 描述输入物理尺寸，接着 64 和 1 分别是步幅与批距。f 后面的三个参数则要求把一条信号的 257 个复数排在一起。可以在纸上挑第 5 条的第 3 个输入，其偏移是 5+3×64=197。第 5 条输出的第 3 个复数偏移为 5×257+3=1288。

注意最后一次调用只有一个参数 plan。普通 `fftwf_execute` 已经知道该从哪里读、往哪里写。把 x 变量改指另一块内存，不会把此前绑定的那块内存跟着换掉。它必须在使用期间有效。要让同一份计划服务另一批地址，可以用[指定新数组的执行入口](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html)。新旧数据布局、就地关系和对齐等条件还要相容。随书程序专门检查了两份独立数组的对齐类别。

![图 22-22　第一次在 x 里放一支脉冲，第二次把脉冲挪一格。换内容与换地址分别沿哪一条路](figures/bind.svg)

程序每次换一个亮点。先逐个位置验收复数输出，再做逆变换。FFTW 这对变换不自动消掉来回的 N 倍，恢复结果要除以 N。并且，复数到实数的变换有可能改动输入表。若先执行逆变换再去核 f，就不再保证看到正变换刚交出的那一份。

[FFTW 对实数布局的说明](https://www.fftw.org/fftw3_doc/Real_002ddata-DFT-Array-Format.html) 还解释了另一种常见的额外容量。如果正逆共用同一块存储，一行 512 个实数需要给 257 个复数留空间，即至少 514 个实数位置。513 点也要 514 个实数位置。这里多出的物理尾部与 22.4 节的因子分解是两件事。我们的程序采用分开的输入和输出，不能拿这种就地要求去解释前面的 272。

<a id="s22-6-2"></a>

### 22.6.2　多花时间找计划，要用多少次才赚得回来

[FFTW 规划选项](https://www.fftw.org/fftw3_doc/Planner-Flags.html) 里，ESTIMATE 主要靠估计作选择，MEASURE 会试跑候选。后者在规划期间还可能覆盖输入。程序先分配、建好正逆两份计划，再填入第一批样本。每种组合开始时清理已记住的规划经验，避免有的候选直接沿用上一种组合的搜索结果。首次执行单列，再换 19 份输入。

```python
from statistics import median
from clocks import load
r = load("work/first/fftw.json")
for q in r["cases"]:
    if q["n"] == 512:
        print(q["step"], q["measure"], q["plan_us"],
              median(t[0] for t in q["samples"]))
```

|输入步幅|选项|创建正逆两份计划，μs|一批正变换中位数，μs|
|---:|---|---:|---:|
|1|ESTIMATE|680.78|44.54|
|1|MEASURE|6406.96|56.10|
|64|ESTIMATE|734.38|82.61|
|64|MEASURE|7497.23|125.84|

![图 22-23　把创建费用和单次执行放在两根不同的数轴上。对于只反复调用正变换的请求，哪一组没有正收益交点](figures/prepare.svg)

<details>
<summary>对照例题 · 把 FFTW 的准备和执行分开</summary>

| 条件 | 结果与判断 |
|---|---|
| 原长 512，交错布局 关，第二份 关 | ESTIMATE 备两份 680.78 μs，正向一批 44.54 μs。 MEASURE 备两份 6406.96 μs，正向一批 56.10 μs。 |
| 原长 480，交错布局 关，第二份 关 | ESTIMATE 备两份 2892.44 μs，正向一批 44.27 μs。 MEASURE 备两份 23211.67 μs，正向一批 64.05 μs。 |
| 原长 512，交错布局 开，第二份 关 | ESTIMATE 备两份 734.38 μs，正向一批 82.61 μs。 MEASURE 备两份 7497.23 μs，正向一批 125.84 μs。 |
| 原长 512，交错布局 关，第二份 开 | ESTIMATE 备两份 686.04 μs，正向一批 44.58 μs。 MEASURE 备两份 6465.22 μs，正向一批 55.96 μs。 |
| 原长 512，交错布局 开，第二份 开 | ESTIMATE 备两份 731.19 μs，正向一批 82.32 μs。 MEASURE 备两份 7557.37 μs，正向一批 125.65 μs。 |

</details>

在这台主机这一组尺寸上，昂贵的搜索还交出了一份正向较慢的计划。[第二份运行](lab/README.md#data-fftw-json) 中步幅 1 的两个正变换时间是 44.58 和 55.96 微秒。若服务约定启动时备好两个方向，在线只重复正向，增加次数没有机会让 MEASURE 追回差额。若在线每次都需要正向加逆向，就要改用两者合起来的时间再计算。不能把 64 条信号的批时间当成单条，也不能由这次结果断言另一台机器或另一个长度不值得搜索。

<a id="s22-6-3"></a>

### 22.6.3　cuFFT 给框架留了哪些选择

换到 NVIDIA。打开 [cuFFT 的高级布局说明](https://docs.nvidia.com/cuda/cufft/index.html#advanced-data-layout) 和[随书程序](lab/geometry.cpp)。仍然让实输入交错、复数输出一行一条。为便于查错，程序取八条信号。这次分成三步，先要一个句柄，再决定由谁管工作区，最后用一份完整的布局描述制作计划。

```cpp
int dims[] = {512}, in[] = {512}, out[] = {257};
cufftHandle r;
size_t wr = 0;
cufftCreate(&r);
cufftSetAutoAllocation(r, 0);
cufftMakePlanMany(r, 1, dims,
                  in, 8, 1, out, 1, 257,
                  CUFFT_R2C, 8, &wr);
```

紧凑例子省略返回码，实际文件逐项核查。数到第一个 8，表示同一条信号上相邻项距离八个实数。最后那个 8 才是批数。这里显式传入 in、out 数组。cuFFT 中，把嵌入尺寸指针设为空会触发基本布局约定，不能指望它仍按给出的高级步幅和批距寻址。单条、连续的测试很容易漏过这项错误。

wr 是库报告的工作区字节数。程序还创建反向的句柄 i，得到 wi。只在同一条流上依次执行时，可以申请两者中的较大值，让两份计划在不同时间使用。需要时用 `cufftSetWorkArea` 绑定。若请求改为重叠执行，就要重新做这道题。查看 [cuFFT 关于流和工作区的约定](https://docs.nvidia.com/cuda/cufft/index.html)，并发执行所使用的工作区需要彼此独立。在线程中交替设置共享句柄的流、指针，本身也需要解决并发访问问题。

![图 22-24　先画串行时间轴，再把逆变换换成另一请求的正变换并让二者重叠。哪个时间段不能再只备一块工作区](figures/work.svg)

<details>
<summary>对照例题 · 计算两份工作区的预算</summary>

| 条件 | 结果与判断 |
|---|---|
| 第一份 MiB 8，第二份 MiB 12，实际重叠 关 | 假设分别要 8 和 12 MiB，串行共用至少需要 12 MiB。这里没有代入 GPU 实测值。 |
| 第一份 MiB 32，第二份 MiB 12，实际重叠 关 | 假设分别要 32 和 12 MiB，串行共用至少需要 32 MiB。这里没有代入 GPU 实测值。 |
| 第一份 MiB 8，第二份 MiB 32，实际重叠 关 | 假设分别要 8 和 32 MiB，串行共用至少需要 32 MiB。这里没有代入 GPU 实测值。 |
| 第一份 MiB 8，第二份 MiB 12，实际重叠 开 | 假设分别要 8 和 12 MiB，并发独占至少需要 20 MiB。这里没有代入 GPU 实测值。 |

</details>

在 `cufftExecR2C(r,x,f)` 中，地址随执行调用给出。计划、输入输出、工作区是可以分别追踪的对象。还要防止一个常见的跨库误读。在 FFTW 里用普通执行入口时，输入地址是此前绑定的。在这里，每次能换执行地址，仍须满足布局、类型、设备和对齐等前提。

<a id="s22-6-4"></a>

### 22.6.4　缓存计划，为什么下一次还有分配

从这版 PyTorch 的 [CUDA FFT 入口](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L158-L221) 向下读。先组织批维、变换维和输出，再从这些已经整理过的尺寸和步幅创建参数。看 [CuFFTParams](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L30-L60)，其中有尺寸、输入与输出步幅、变换类型和数据类型。设备的归属还由[按设备索引的计划缓存](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L86-L106)体现。只把输入形状拿来做整个缓存的键，既可能错误复用，也可能为已经被框架整理成相同布局的请求重复建计划。

如果输入的步幅读法无法直接编码，[布局适配](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L157-L205) 可能标记需要复制。进入[计划创建段](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/CuFFTPlanCache.h#L314-L345)，框架使用扩展的规划接口，关闭自动分配。再回到[查找计划、绑定流和工作区的执行段](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L215-L267)。即使已经得到缓存的计划，仍要按当前执行需要安排输入、工作区和流。在[实数输出的分支](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SpectralOps.cpp#L409-L434)，还会考虑复数输入可能被覆盖的问题。

![图 22-25　用手遮住创建计划的那一格。第二次调用仍需做哪些事，哪一笔复制在执行前就可能出现](figures/cuda.svg)

文中记录使用 cuFFT 12.5.0 头文件与动态库，完成编译、链接、符号核查和六组宿主地址覆盖检查。主机程序逐项走完连续与交错输入的下标，确认无越界、无别名、无漏读。`--verify` 会在实际设备上检查两组脉冲、完整频谱、恢复结果和工作区查询。作者环境没有 NVIDIA GPU，本章未拿到这一步的执行证据。这里不能填入 GPU 上节省的微秒数，连工作区有多大都要等目标配置给出。

可以带到昇腾现场的是查问题的顺序。先定义“这份计划包含什么”，再决定哪些参数的变动会让它失效。假设缓存只存分解因子与系数矩阵，那么仅仅换一块输入存储，还需要新做一次系数表吗？

<a id="s22-7"></a>

## 22.7　缓存的十个位置够不够

<a id="s22-7-1"></a>

### 22.7.1　让一份错误的缓存先通过一次测试

把长度为 512 的脉冲从位置 1 移到位置 2。输入地址可以换，步幅、批量和变换参数保持相同。给两次请求分配相同的计划键，这是合乎直觉的。如果把第一次计划执行的输出也放进这个条目，第二个请求就可以完全省掉运算。

先按幅值验收。误差为零。再比较复数本身，最大绝对误差为 2。在第 256 号位置，亮点每向右移动一步，符号就翻转一次。第一次为 −1，第二次应为 1。前面的移位试验在这里成了一份缓存回归测试。

```python
from plans import toy
r = toy()
print(r["lookup"])
print(r["mag_error"], r["old_error"])
```

[随书原型](lab/plans.py) 的 `PlanKey` 描述一批二维表上的一维 R2C 请求，固定单边、异地输出，固定输出每行连续。输入步幅和批距可以变化。程序连续交入原表、挪动亮点后的同布局新表、交错批的同值表和原长改成 513 的表。四次查找只命中第二次。原型把“生成什么条目”交给调用者，例子用长度代替计划对象，不保存任何计算输出。

![图 22-26　按同一个键查两次。上路只复用安排，下路连上次的值也拿走。沿第 256 个位置找到错误](figures/stale.svg)

这把键服务于一个特定接口。如果增加了就地方案、其他变换轴、规划策略或绑定地址，还要重审。反过来，如果计划只是一份供若干条信号共同使用的系数表，它可能根本不需要知道实际输入跨了多少个元素。把所有已知参数一股脑塞进键，会损失本来可用的复用机会。

<a id="s22-7-2"></a>

### 22.7.2　沿着昇腾的一次查找走进队列

先读 [FFTMixCache 的比较和执行入口](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h#L36-L68)。条目有不同类型。一般执行分支走 [get_plan](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L106-L114)，按轴长度、方向、模式与实分量类型填入[计划键](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/fft_plan_op_api.h#L50-L60)。进入另一套句柄接口时，走的是 [getHandle](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L116-L121)，需要比较另一套参数。不要把第一种键的结论套给第二种。

一般分支的形状整理、缩放与真正的矩阵执行都在使用计划的那层完成。把八条信号换成四条，系数矩阵仍然可以左乘，只是右边的列数变了。把 `ortho` 改掉，结尾的缩放可以单独变。信号的长度改变，旋转的角度和分解方式都可能变化，这才直接影响表里的数。

现在展开 [FFTMixCache::get](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L20-L51)。在这个提交中，队列初始容量为 10。查找动作在互斥锁保护内完成。命中时把这一项带到队尾，并移走旧位置。未命中且容量已满，先处理队首。如果队首保存的是另一套库的句柄，源码有显式销毁步骤。随后才根据哪一种键到来，创建句柄或调用 `make_plan`，把结果放到尾部。后者还要[生成并向设备复制系数表](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTPlanNpuOpApi.cpp#L227-L237)。

![图 22-27　容量为二，先来 A、B，再来 A、C。第三次请求虽然没建新表，却改变了第四次请求要淘汰谁](figures/lru.svg)

<details>
<summary>对照例题 · 把命中的项放回队尾有何作用</summary>

| 条件 | 结果与判断 |
|---|---|
| 只在首次插入时排队 关 | A 缺 \[A\] → B 缺 \[AB\] → A 中 \[BA\] → C 缺 \[AC\] → A 中 \[CA\] → B 缺 \[AB\] |
| 只在首次插入时排队 开 | A 缺 \[A\] → B 缺 \[AB\] → A 中 \[AB\] → C 缺 \[BC\] → A 缺 \[CA\] → B 缺 \[AB\] |

</details>

可以用四个请求检查一个缓存是否真的实现了最近最少使用淘汰。A、B 依次到达后，队首是 A。第三次又要 A，队首应该变成 B。第四次的 C 挤掉 B。若程序只在新增时排队，就会挤掉 A。二者的条目数从头到尾完全相同。

还要圈出锁的右边界。这里未命中时连创建都在锁内，所以一条长的准备路径可能拖住另一条本可命中的查找。锁没有覆盖整段后续设备变换。只读这段代码，既不能推出请求一定被完全串行化，也不能承诺多流之间的资源使用天然安全。

<a id="s22-7-3"></a>

### 22.7.3　先不填满，观察什么会多占一格

一个容易犯的错误是把容量调成 2，连续调用以后看到条目数始终是 2，便宣布后面全部命中。更好的第一次实验是留出足够空间，每次只改变一个相关条件。

在开发环境里，从 [Python 的缓存对象](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/npu/_fft_plan_cache.py#L7-L23) 走进 [扩展的绑定](https://github.com/Ascend/pytorch/blob/3363ea59d49f3e08cfd8d4a1f532b756ccda0682/torch_npu/csrc/npu/Module.cpp#L2264-L2309)，继续追到 [op-plugin 的容量与清理函数](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.cpp#L86-L104)。本章使用的这个入口能读容量、条目数、清空并修改容量，不能直接读出每个条目的命中次数。该版 setter 会直接忽略小于 1 或大于 99 的请求。写完最好再读一次。

```python
from clocks import load
a = load("work/first/cache.json")
print(a["default"])
for row in a["trail"]:
    print(row["name"], row["before"], row["after"])
```

|紧接着做的事情|从空缓存起累计条目数|可能多出的对象|
|---|---:|---|
|512 点 R|1|正向实到单边|
|512 点 I|2|复到实|
|给 I 求导|2|先前的实到单边可以复用|
|给 R 求导|3|反方向完整复变换|
|仍做 512 点 R，换批量、步幅和缩放|3|本组共同变化未新增条目|
|把请求长度改为 513|4|另一轴长的系数表|

![图 22-28　第三步再次使用了第一步的变换。为什么第四步还会再上一级](figures/entries.svg)

<details>
<summary>对照例题 · 在足够大的缓存中逐步观察</summary>

| 条件 | 结果与判断 |
|---|---|
| 执行到第几步 4 | 步骤 4，dR。条目 2 → 3。结果步幅 \[4096, 1024, 2\]。 |
| 执行到第几步 6 | 步骤 6，length。条目 3 → 4。结果步幅 \[1064, 266, 1\]。 |

</details>

两次独立进程都得到这串数字。第五步把几个预计无关的量一起改掉，观察到没有增加，说明这组变化与源码预期相符。不能仅凭这一行反推出任意步幅都受支持。即使计划相同，入口整理输入的代价仍可能不同。

<a id="s22-7-4"></a>

### 22.7.4　用三种长度制造一场每次都缺的请求

给三个长度各起一个字母。A 为 480，B 为 512，C 为 513。容量是 2。到达顺序为 A、B、C、A、B、C。第三次来时丢掉 A，第四次又要 A，于是丢掉 B。始终差一个位置。每次都没命中，但第三次以后，条目数再也没变过。

将 A、B、C 各来六次，先按轮转方式排，再按同样的长度分成三组。把条目生成的假设价格定为 40 个单位，实际执行定为 5 个单位。前者十八次都要生成，费用为 18×45=810。后者只生成三次，费用为 3×40+18×5=210。容量改成 3，轮转的价格也变成 210。这些单位仅用来检查推算，稍后才量微秒。

```python
from plans import stream, predict
for s in ("cycle", "group", "reuse"):
    for cap in (2,3):
        p = predict(stream(s), cap)
        print(s, cap, p["misses"], p["cost"])
```

![图 22-29　先把容量从二调到三，再把到达顺序从轮转换成分组。找出两种方案分别改变了什么](figures/thrash.svg)

<details>
<summary>对照例题 · 独立模拟计划价格</summary>

| 条件 | 结果与判断 |
|---|---|
| 到达 ABC 轮转，容量改成 3 关 | 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺 缺。共准备 18 次，假设计价 810 单位。 |
| 到达 按长度分组，容量改成 3 关 | 缺 中 中 中 中 中 缺 中 中 中 中 中 缺 中 中 中 中 中。共准备 3 次，假设计价 210 单位。 |
| 到达 ABC 轮转，容量改成 3 开 | 缺 缺 缺 中 中 中 中 中 中 中 中 中 中 中 中 中 中 中。共准备 3 次，假设计价 210 单位。 |

</details>

现在用 [plans.py 的实际请求](lab/plans.py) 再做一次。每个长度轮换三份已驻留的输入，防止只算出同一帧也过关。容量和顺序组合每轮打乱，九轮独立重放。每个窗口开始前等设备、清空计划并设置容量。输入准备、清空和改容量不在钟内。随后每条请求都从主机调用前开始，到等待其结果完成为止，保留每一份输出，最后统一与 CPU 双精度参照比较。我们逐轮加总十八个完成时钟，再对九个总数取中位数。

|18 次 R|容量|预测准备次数|实测第一份，ms|实测第二份，ms|
|---|---:|---:|---:|---:|
|ABC 轮转|2|18|10.07|10.31|
|ABC 轮转|3|3|2.78|3.29|
|分成三组|2|3|2.69|2.83|
|分成三组|3|3|2.81|3.35|
|固定 B|2|1|1.78|2.25|

最后一行的尺寸组成已经变了，用来找固定长度的行为，不能用来估计改调度的收益。前四行才是同一批输入。两份原件在[第一次](lab/README.md#data-cache-json)和[第二次](lab/README.md#data-cache-json)。增加容量和重新排列都有机会降低总时间。但对必须等上一帧结果才能做下一帧的请求，分组可能根本不可行。在线服务里，即使允许互换顺序，等同组到齐的时间也未计在这个表里。

![图 22-30　把预测的缺失次数与两份真实时钟并排。哪两种排法在容量三时已经没有预期的命中差异](figures/price.svg)

<details>
<summary>对照例题 · 把上一幅的假设换成九轮完成时间</summary>

| 条件 | 结果与判断 |
|---|---|
| 到达 cycle，第二份 关 | 容量 2 的十八次合计中位数为 10.07 ms。 容量 3 的十八次合计中位数为 2.78 ms。 |
| 到达 group，第二份 关 | 容量 2 的十八次合计中位数为 2.69 ms。 容量 3 的十八次合计中位数为 2.81 ms。 |
| 到达 cycle，第二份 开 | 容量 2 的十八次合计中位数为 10.31 ms。 容量 3 的十八次合计中位数为 3.29 ms。 |

</details>

<a id="s22-7-5"></a>

### 22.7.5　两个线程都命中，为什么还可能不快

拿 FFTW 做一个可以单独控制的并发反例。[它的线程安全约定](https://www.fftw.org/fftw3_doc/Thread-safety.html) 区分计划创建和执行。我们在一个线程里完成创建、分配和销毁。两份数组不重叠，对齐已经核对。给两个工作线程同一份只读计划，使用接受新数组的执行函数。每人处理 32 批、每批 64 条、每条 512 点。用三种安排提交完全相同的工作。

第一种用一个工作线程做完两份，另一个只参加集合与结束。第二种各做各的，不过在执行之前先拿同一把锁，整段做完才释放。第三种去掉这把人为添加的锁。三种顺序交错 19 轮，每次都从主线程进入起始屏障前计到结束屏障返回。线程构造在起表前，起步调度仍可能计入。校验两个输出在计时之后完成。

|允许调度到的逻辑 CPU|单线程执行，ms|两线程持锁，ms|两线程独立执行，ms|
|---|---:|---:|---:|
|20 和 21|2.897|2.900|2.975|
|20 和 22|2.889|2.892|1.451|

为什么改变了一个逻辑编号，第三列的工作才开始并行获益？读 [Linux 拓扑记录](lab/README.md#data-siblings-txt)。20 和 21 属于同一个物理核，22 属于另一核。允许两条线程同时推进，未必就多得到一份可用的计算资源。换成两核以后，持锁案每轮较久的那份等待中位数约 1.43 毫秒，撤掉锁才让两份执行有条件重叠。两次试验给出的是允许调度的集合，未记录每条指令的落核位置。

![图 22-31　把拿到计划、等待锁与真正执行分开。仅改允许使用的 CPU 集合，哪一栏才出现接近两倍的差距](figures/threads.svg)

<details>
<summary>对照例题 · 将计划和两份数组保持不变</summary>

| 条件 | 结果与判断 |
|---|---|
| 改到两个物理核 关，安排 并发 | 逻辑 CPU 20 和 21。一轮为 2.975 ms，较长的进锁前后间隔中位数 0.03 μs。 |
| 改到两个物理核 开，安排 并发 | 逻辑 CPU 20 和 22。一轮为 1.451 ms，较长的进锁前后间隔中位数 0.03 μs。 |
| 改到两个物理核 关，安排 单线程 | 逻辑 CPU 20 和 21。一轮为 2.897 ms，较长的进锁前后间隔中位数 0.03 μs。 |

</details>

[同核记录](lab/README.md#data-fftw-json)和[分核记录](lab/README.md#data-split-json)验证的是诊断方法。实验中的大锁是人为添加的，不能指认某个设备库也有这样一把锁。回到真实系统，至少记录到达、允许出队、查找返回、提交完成和结果就绪五个时刻。缓存命中了九成而尾部变长，先看迟的是哪两个时刻之间。只有把等待从执行中剥出来，才知道该改队列、锁、句柄数量，还是硬件上的工作。

<a id="s22-8"></a>

## 22.8　把复制追到下一位消费者

<a id="s22-8-1"></a>

### 22.8.1　第一个矩阵乘吃到了什么

回到三个同样大小的短频带。最省事的 view 既没改变内容，也没申请一张连续表。只看这一步，应该已经得出结论了。可是沿着调用栈再向下走一行，真正的消费者才刚要开始工作。

每个频率现在有一张复数输入表和一张复数权重表。先按最自然的写法，令这两张表直接做批矩阵乘。CPU 这条路可以执行。本章的 Ascend 安装件在 [native 请求](lab/README.md#data-npu-json) 中报了一个错误。沿提示找到 [BmmKernelNpuOpApi.cpp 的库调用](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/BmmKernelNpuOpApi.cpp#L264-L277)，出错点在提交给 aclnnBatchMatMul 的这一处。这个请求中的复数乘法并没有完成。前一个 `rfft` 能返回复数结果，不能据此把所有复数类型的后续算子都标为可用。

要给当前设备交出一条能训练的路径，可以先把复数乘法拆开。设输入是 A+iB，权重是 U+iV。各张表只含实数。以一个频率为例，把 8×16 的 A 与 16×16 的 U 相乘，输出 8×16。乘开以后，实部为 AU−BV，虚部为 AV+BU。所有频率一起处理，就是四次批矩阵乘。

```python
from spectral import batch, transform, separate
q = batch()
f = transform(q.x)
a = f[:,:,:16].permute(2,0,1,3)
print(a.shape, a.stride())
r, i = a.unbind(-1)
print(r.stride(), i.storage_offset())
z = separate(a, q.w)
print(z.shape)
```

这段程序里 `unbind` 沿长度为 2 的轴把一对数拆开。留意 r 的最后一根轴沿输入通道移动。第一个频率在第一个通道表头，第二个通道的第一个频率却要跨过一整条频谱才能碰到。权重的情况略有不同。同一个通道上的实部后面紧跟虚部，只沿实部往下读，末维步幅为 2。两张表都能通过形状检查，矩阵乘是否能按这些步幅读就要另外看了。

![图 22-32　四个乘积中 A 和 U 分别出现几次？沿同一条通道数出连续两个实部之间跳过的虚部](figures/split.svg)

<a id="s22-8-2"></a>

### 22.8.2　第一张报告里的零次复制，接上乘法以后还剩多少

先看 CPU。把 [places 的事件](lab/README.md#data-places-json) 分成两个窗口。一个窗口只取出 a，另一个包括从取出 a 到四份乘积重组成一张复数结果的整段。找出每次复制的父事件。

```python
from clocks import load
r = load("work/first/places.json")["memory"]
for k in ("view", "mix_view"):
    copies = [e for e in r[k] if e["name"] == "aten::clone"]
    print(k, len(copies), sum(e["delta"] for e in copies))
    if copies:
        print(copies[0]["shape"], copies[0]["parents"])
```

第一个窗口里没有 clone。第二个窗口里有八个。查第一对，输入一侧形状是 [16,8,16]，8192 字节。权重一侧形状是 [16,16,16]，16384 字节。父节点中依次出现 `contiguous` 与 `bmm`。四次乘法共出现四对，总计 98304 字节。这个和只用于统计这组克隆事件记下的分配规模，不能当成同时占用的峰值，仍须区分实际读写的流量。

到当前 NPU，先在 [tasks](lab/README.md#data-tasks-json) 中只看提取频带的窗口。view 没有独立设备任务。wide 和 narrow 都分别有 Slice 和 Transpose。若只按任务名和数量看，它们甚至完全一样。读 Transpose 输入形状，才看到一份是 [8,16,257,2]，另一份是 [8,16,16,2]。

```python
from clocks import load
r = load("work/first/tasks.json")["events"]["windows"]
for k in ("wide","narrow","mix_view","mix_narrow"):
    ops = next(a["tasks"] for a in r if a["case"] == k)
    print(k, [v["Input Shapes"] for v in ops if v["Type"]=="Transpose"])
```

把四次矩阵乘也包含进来。mix_view 中现在出现四次转置和八次 StridedSlice。mix_narrow 中转置只保留了一次，仍有八次 StridedSlice。把复数对整体排得很整齐，并没有把一张只含实部的矩阵排整齐。

![图 22-33　把观察窗口从切片向右移，直到四个矩阵乘全部完成。分别圈出输入一侧和权重一侧的准备工作](figures/clones.svg)

<details>
<summary>对照例题 · 在同一次混合里找复制</summary>

| 条件 | 结果与判断 |
|---|---|
| 写法 view，看 CPU 关 | 19 项，含 8 次 StridedSlice，4 次 Transpose。 |
| 写法 plane，看 CPU 关 | 10 项，含 0 次 StridedSlice，2 次 Transpose。 |
| 写法 view，看 CPU 开 | 8 次 clone，所记分配相加为 96 KiB。 |

</details>

这时也不要只用字节数选路。两套 NPU 里，包含混合的 wide 约 116 和 120 微秒，narrow 约 122 和 121 微秒，view 约 133 和 128 微秒。最少移动有效元素的写法未必占优。这里是同步的短任务组合，还混有提交成本与不同形状的选择。把前两个方案间几微秒的差额全归因于某一次转置，还缺少足够证据。

<a id="s22-8-3"></a>

### 22.8.3　把共同的准备只做一遍

回到式子 AU−BV 和 AV+BU。A 在左边和右边各用了一次，B 也一样。U、V 也都有两个用户。既然买单的是矩阵乘入口要求的连续实数表，就尝试把两个实分量分开排到最外层，令 A、B、U、V 自己各自连续。这样同一个操作数下一次出现时可以原样交给它的第二位用户。

```python
from spectral import batch, transform
from planes import planes
q = batch()
f = transform(q.x)
a = f[:,:,:16].permute(3,2,0,1).contiguous()
w = q.w.permute(3,0,1,2).contiguous()
print(a.shape, w.shape)
print([z.is_contiguous() for z in (*a.unbind(0), *w.unbind(0))])
print(planes(f,q.w).shape)
```

这个候选在 [planes.py](lab/planes.py) 中叫 plane。CPU 的克隆变成两次，一次 16384 字节把 A、B 一起排好，一次 32768 字节把 U、V 排好，合计 49152 字节。如果是权重长期不变的推理，可以再提前做第二次准备，叫 stored。它在混合窗口里只剩第一个克隆。若参数刚更新，就不能直接拿上一个版本的 U、V。训练还要保持与当前参数的求导关系。程序拒绝给需要权重梯度的这条路传入提前分离的权重表。

再查昇腾。[plane_npu 采集](lab/README.md#data-plane-npu-json) 中，16 模式的混合从 19 项设备任务减到 10 项。八次 StridedSlice 全部消失，还有两个 Transpose 和一次 Slice。矩阵乘仍然是四次。假设现在只看计算图或任务计数，确实有理由认为这个改动有吸引力。

![图 22-34　把两个复数操作数分别排成实部表和虚部表。两次共同整理以后，每张实表沿哪两条路被使用](figures/planes.svg)

<details>
<summary>对照例题 · 确定减少复制后能否合入</summary>

| 条件 | 结果与判断 |
|---|---|
| 看 CPU 关，保留 128 项 关，第二份 关 | train\_plane16 减 train\_view16 的配对差中位数为 40.96 μs 。前者用时更短 7 / 31 轮。 |
| 看 CPU 开，保留 128 项 关，第二份 关 | train\_plane16 减 train\_view16 的配对差中位数为 -69.29 μs 。前者用时更短 30 / 31 轮。 |
| 看 CPU 关，保留 128 项 开，第二份 关 | train\_plane128 减 train\_view128 的配对差中位数为 37.06 μs 。前者用时更短 4 / 31 轮。 |
| 看 CPU 关，保留 128 项 关，第二份 开 | train\_plane16 减 train\_view16 的配对差中位数为 34.96 μs 。前者用时更短 2 / 31 轮。 |
| 看 CPU 开，保留 128 项 开，第二份 开 | train\_plane128 减 train\_view128 的配对差中位数为 -418.03 μs 。前者用时更短 31 / 31 轮。 |

</details>

最后把窗口展回整个训练层。以下是另一档 M=128 的独立比较。两份实现都交回 Y、输入梯度、频域权重梯度和局部权重梯度，每次都重新建立求导关系。用当前一轮程序内部交错的两个候选比较，每组 31 轮。

|硬件|原先的 view，μs|分别整理的 plane，μs|第二份运行的 view 与 plane，μs|
|---|---:|---:|---:|
|CPU 单核|3300.23|2887.33|3291.43 与 2880.33|
|950DT|924.11|957.20|882.65 与 910.44|

16 模式的第一份设备训练时间也从 919.49 增到 957.92 微秒。核对 [CPU 原件](lab/README.md#data-plane-cpu-json) 和[设备第二份记录](lab/README.md#data-plane-npu-json)时，注意采集计数来自 16 模式。这里没有拿它充当 128 模式的任务清单。能确认的是两种规模在设备计时中的先后顺序相同。若想解释为什么，下一步需要把两次整理、乘法与反向布局还原的耗时逐一隔离，不能凭“少发了九个任务”就猜出每个任务快慢。

还须再设一道更强的对照。CPU 的原生复数批乘能执行，后面要把它放回同一场比较。击败一条手拆的基准只能说明做对了一件事，离默认路径还有一步。

<a id="s22-8-4"></a>

### 22.8.4　把四个乘法交成一个，代价转移到哪里

可以把 [A,B] 横向拼起来，给它一张有四个区域的实矩阵。左上 U，右上 V，左下 −V，右下 U。乘出的左半是 AU−BV，右半是 AV+BU。原来四次矩阵乘的总乘积数并没有减少。相同的乘积现在属于一次更大的调用。

![图 22-35　对着左侧的 [A,B] 先读权重块的第一列，再读第二列。请把 U、V 在反向各有几个去处也画出来](figures/block.svg)

[pack 和 block](lab/spectral.py) 保留了两类测试。block 每次把权重拼好，fixed 在已有固定权重的推理中使用事先生成的表。对每个 k，原权重占 2CO 个实数位置，新的矩阵要 4CO 个。O=C=16、M=128 时，两者分别为 256 KiB 和 512 KiB。若原权重还必须保留，第二份表是追加费用。参数变化时还要付更新费用。求导时 U 的两个位置都要收回，V 的两份贡献中还要处理负号。

设备上 16 模式的混合采集只剩一次 BatchMatMulV3。一共却还有 17 项任务，包括整理两侧、拼接、取负、拆开输出与重新配对。第一份实测中，现拼的这条混合路径约 133 微秒，原来四次乘法的版本也约 133 微秒。问“少掉三次乘法提交”能挣回多少之前，先看提交前后长出来的操作。

<a id="s22-8-5"></a>

### 22.8.5　把选择留到上游交付之后

还有一个更靠前的判断。若输入本来就是 `[16,1,128]` 步幅的交错批，应当让变换直接接收它，还是在入口先连续化？现在把计时起点固定在收到这份交错数据以后。比较直接消费与复制到通道连续表再消费。先只做到 R，再放回混合、逆变换和局部更新。两条路径使用相同的 view 混合。

|第一份，μs|只做 R，直接读|先复制再做 R|整层直接读|先复制再做整层|
|---|---:|---:|---:|---:|
|CPU|116.25|191.60|752.77|738.71|
|950DT|88.24|82.89|330.29|339.72|

CPU 上，单独做正变换时，提前复制赔掉了一段时间。把局部路径也接入后，连续输入给了另一位用户，结果很接近，顺序甚至换了。昇腾上也能看到两个窗口的先后不同。第二份整层直接读与先复制，在设备上为 338.84 和 339.44 微秒。这样小的差额不支持加一条通用的强制复制规则。

![图 22-36　第一根时钟在 R 结束，第二根在两路相加结束。再把起点移到原始通道连续表，交错批从谁手里来](figures/consumer.svg)

<details>
<summary>对照例题 · 收到交错批以后</summary>

| 条件 | 结果与判断 |
|---|---|
| 看 CPU 关，把局部路径、混合与逆变换放回计时 关 | R\_inter 88.24 μs · R\_copy 82.89 μs |
| 看 CPU 开，把局部路径、混合与逆变换放回计时 关 | R\_inter 116.25 μs · R\_copy 191.60 μs |
| 看 CPU 关，把局部路径、混合与逆变换放回计时 开 | consume 330.29 μs · normalize 339.72 μs |
| 看 CPU 开，把局部路径、混合与逆变换放回计时 开 | consume 752.77 μs · normalize 738.71 μs |

</details>

如果调用者已经交出一条通道连续表，就不要把交错批当作免费的输入。第一份中从这张表原样做完整层是 315.36 微秒，先人为改成交错批再计算是 353.01 微秒。换个起点，已经是另一份申请。真正需要稳定的，是用户交给你的条件与最后要交回的结果。

<a id="s22-9"></a>

## 22.9　如果确实只需要前十六项

<a id="s22-9-1"></a>

### 22.9.1　先把改写的许可写清楚

到这里，我们仍然坚持完整地做 R 和 I，只改动了中间的排法。现在回到开篇那位建议用两次矩阵乘的同事。他提出一个可以真正改变所做工作的问题。

如果下游只读前 M 个位置，能不能从全长的实输入直接算出这 M 个数？如果逆变换已知除前 M 项外全是零，能不能直接用这 M 项合成整条信号？

这是两份各自需要确认的许可。假设还有一个损失在混合之前取完整谱，计算未保留部分的能量，第一份许可就不成立。若另一条支路会把非零残差加到高频段，第二份也不成立。又如模型根据输入能量挑最大的 M 个频率，连要哪一组位置都是算完才知道的，预先固定前十六列会改变算法。

![图 22-37　依次接入高频能量损失和高频残差。每加一条边，哪一份部分计算申请需要收回](figures/permit.svg)

<details>
<summary>对照例题 · 再给频谱接两个用户</summary>

| 条件 | 结果与判断 |
|---|---|
| 损失读取高频 关，残差写入高频 关 | 可试用 P。可试用 Q。 |
| 损失读取高频 开，残差写入高频 关 | 正变换须交完整谱。可试用 Q。 |
| 损失读取高频 关，残差写入高频 开 | 可试用 P。恢复端不能丢掉新写入的高频。 |
| 损失读取高频 开，残差写入高频 开 | 正变换须交完整谱。恢复端不能丢掉新写入的高频。 |

</details>

本章的调用满足两项条件。频域支路只有一个消费者，读固定的前 M 项。写回的其余项严格为零。另一个容易混淆的选择叫剪枝 FFT，可以在原变换的分解结构里去掉不会影响目标输出的计算。[FFTW 作者关于剪枝的讨论](https://www.fftw.org/pruned.html) 指出了减少算术次数与在已有高度优化的实现上取得实际收益之间的距离。我们先做更容易独立验收的一种改写，直接把需要的方向写成一张矩阵。它会多付一些乘法，适用范围必须靠对照确定。

<a id="s22-9-2"></a>

### 22.9.2　第一张表，每个位置向两列投票

把上节的实部、虚部分开来看。对固定的 k，第 j 个样本对实部的贡献为 $x_j\cos(2\pi kj/N)$，对虚部的贡献为 $-x_j\sin(2\pi kj/N)$。两者都再除以 $\sqrt N$，就符合本章的 `ortho` 约定。

令 P 是 N 行、2M 列的实表。第 2k 列放这一组余弦，第 2k+1 列放负正弦，缩放也放进表里。现在把每条信号写成一行，直接右乘 P。所有 N 个输入都参加，只交出 M 对分量。对网格上相同的一条轴，整批信号可以共用同一份 P。

先取 N=4、M=2，保留 0 和 1 两个频率。下面每一项还要乘共同的 1/2。

|原位置 j|实 0|虚 0|实 1|虚 1|
|---:|---:|---:|---:|---:|
|0|1|0|1|0|
|1|1|0|0|−1|
|2|1|0|−1|0|
|3|1|0|0|1|

拿 [0,1,0,0] 乘这张表，就是取第 1 行除以二。得到 [0.5,0,0,−0.5]，还原成复数即 [0.5,−0.5i]。与四点变换的前两项吻合。这里没有第 2 个频率的位置，更没有先算好再把它抛掉。

![图 22-38　从第 1 行读出脉冲的两对分量。改变亮点，哪张表可以不变，哪条输出必须重算](figures/analysis.svg)

<a id="s22-9-3"></a>

### 22.9.3　第二张表，别忘了没有写进来的伙伴

将混合后的实部和虚部写成一行 [r0,i0,r1,i1,…]。把它右乘一张 2M×N 的表 Q，就能给每个空间位置一份答案。

如何从 P 得到 Q？看第 22.5 节对 I 的分析。内部频率代表相互配对的两项。恢复第 j 个实数时，实部乘余弦、虚部乘负正弦，合成的实数贡献要算两份。只有第 0 项，以及 N 为偶数且被保留的第 N/2 项，才只有一份。于是先把 P 转置，再按频率给对应的两行同乘一个系数。

$$
Q_{2k+s,j}=\lambda_k P_{j,2k+s},\qquad
\lambda_k=\begin{cases}
1 & k=0\ \text{或}\ 2k=N,\\
2 & \text{其余情况}.
\end{cases}
$$

这里 s 取 0 或 1。特别留意“被保留的最后一项”和“完整单边谱里的最后一项”。在 512 点只保留 16 个位置时，第 15 项有一个编号 497 的伙伴，当然还要乘二。若按短表的尾巴决定是否乘二，程序只在几个恰巧保留到奈奎斯特频率的用例上正确。

接着做四点例子。把混合暂时换成原样传递。Q 生成的四个值是 [0.25,0.75,0.25,−0.25]。这不是原来的亮点。因为 M=2，我们确实把编号 2 的实数系数舍掉了。验收目标应该是**同样只保留两个位置、其余填零的完整变换**。

```python
from spectral import basis, project
from lesson import pulse
import torch
x = pulse(4).view(1,1,4)
p, q = basis(4, 2, dtype=x.dtype)
band = project(x, p)
y = band.flatten(2) @ q
z = torch.fft.rfft(x, norm="ortho")
z[...,2:] = 0
print(y)
torch.testing.assert_close(y, torch.fft.irfft(z, n=4, norm="ortho"))
```

![图 22-39　分别把被保留的两项送回网格。把第 2 项也加回来后，四个数才重新组成一个亮点](figures/synthesis.svg)

<details>
<summary>对照例题 · 最后一项该乘几份</summary>

| 条件 | 结果与判断 |
|---|---|
| 原长 8，保留到最后一个位置 关 | 保留到第 3 项，其伙伴为 5，乘 2。 |
| 原长 4，保留到最后一个位置 关 | 保留到第 1 项，其伙伴为 3，乘 2。 |
| 原长 8，保留到最后一个位置 开 | 保留到第 4 项，其伙伴为 4，乘 1。 |

</details>

<a id="s22-9-4"></a>

### 22.9.4　把正确性检查伸进求导边界

前后两张表只依赖变换规格。频域混合权重仍然是模型参数。本章的样本坐标固定、均匀，P 和 Q 可以作为常量。如果位置本身要通过训练移动，或者需要对坐标求导，照搬这个常量约定就可能截断梯度。

[partial](lab/spectral.py) 把第一张表的输出排成 [B,C,M,2]，复用上一节已经检查过的混合，再把 [B,O,M,2] 展成 [B×O,2M] 去乘 Q，最后接回同一个局部支路。把参照实现独立写成 CPU 双精度复数计算。验证时同时比较输入频谱中真正保留的部分、混合后的复数、最终输出以及三份导数。

```python
from spectral import batch, basis, partial, correct, audit
q = batch(n=9, m=5, b=2, c=3, o=2)
tab = basis(9, 5)
report = audit(q, lambda a: partial(a, tab), correct(q), prefix=True)
for k, (maximum, relative) in report.items():
    print(k, maximum, relative)
```

第一个数是最大分量绝对差，第二个是误差的二范数除以参照的二范数，接近零的分母另设下限。这里的频谱和混合系数用成对的实数分量检查。实数输出与导数也逐项检查。`prefix=True` 只允许对正变换的交付范围作相应缩短，最终 Y 和所有要求的梯度仍要完整。

[小例子](lab/lesson.py) 中特意让输入、输出通道数不同，包含 8 和 9 两种原长、只剩 0 号位置、保留到最后和中途截断。又用双精度有限差分检查了九点实表和分块混合组合的求导。有限差分专门回答局部导数是否一致。它不能证明改写等价于我们本来要算的层，因此仍须与独立复数参照对照。

还有一个对照不能忘。改变输入，保留权重与两张表，再算一遍。用 [512_16 的重放记录](lab/README.md#data-npu-json) 查看。保持表不变、重新计算的 partial 最大绝对差约为 $2.6\times10^{-7}$。若把上次混合过的频谱原样交给本次逆变换，只让局部支路接到新输入，最大绝对差变成了 0.532。这个错误比直接复用整个输出难发现，因为部分输出确实跟着新输入变了。

![图 22-40　换掉输入而保持所有参数。右侧两份答案都能随输入变化，为什么仍然要逐个检查中间系数](figures/fresh.svg)

<a id="s22-9-5"></a>

### 22.9.5　先找出一种必然令人担心的规模

P 和 Q 各有 2NM 个实数位置。使用 FP32，并分别紧凑地保存这两张表，合计要 $16NM$ 字节。N=512、M=16 时是 128 KiB。N=4096、M=16 时是 1 MiB。把 M 加到 2048，立刻涨到 128 MiB。这还没有算创建时临时生成的双精度角度和三角函数值。

计算也有同样的警告。第一张表做 $2BCNM$ 项实乘积，第二张表做 $2BONM$ 项。M 随 N 成比例增长时，单条信号的这些工作按 N 的平方增长。快速分解的意义恰恰是让中间结果能在不同频率之间复用。眼下只需十六项时，可以把直接投影视为候选。不能把它包装成替代所有 FFT 的通用实现。下面给两条路径同样的输入和同一只时钟，找出判断改变的地方。

<a id="s22-10"></a>

## 22.10　回到那两张差一微秒的报告

<a id="s22-10-1"></a>

### 22.10.1　让四种宽度在相同的时段里竞争

现在可以回答开篇的第一个问题了。897 微秒对应 128 个保留位置，896 微秒对应 16 个。这里把 897.31 和 895.62 都取到了整数。若接着说“减少模式让这层快了”，还差两次检查。

先看输入。频率系数的选择改变了，层的函数就可能改变。我们的比较使用同一批 X、局部权重和上游反馈。M=16 的权重与 M=128 的前 16 份逐项相同。用 [joint.py](lab/joint.py) 中的双精度参照分别计算，再与同一输入上 M=256 的结果比较。128 的相对二范数差约为 0.561，16 的差约为 0.767。这些是合成数据上的截断影响，不能当作实际天气预报误差。它们提醒我们，改变 M 不是无损的工程加速。能否接受要由模型质量验收决定。

再看时钟。分开跑完 128 的所有变体，再让 16 上场，可以做很细的单项调试，但两组面对的运行状态可能已有差异。[分档实验](lab/README.md#data-npu-json) 中同一个 512 点、16 模式的 view 推理，第一次约 479 微秒，[另一个进程](lab/README.md#data-npu-json) 则约 309 微秒。程序只记录了这个差异，没有量到足以把它归因于某个频率或系统活动的计数器。

因此专门再做一组实验。先准备 4、16、128、256 四种宽度的输入、权重和允许复用的对象。以一次完整推理为一个候选，或者以一次重新求导的完整训练为一个候选。在同一种交付要求内，每轮打乱所有候选的次序，重复 31 轮。计时前等待此前工作结束，从主机开始提交量到结果就绪。校验在独立步骤中进行。

![图 22-41　沿第 7 轮找出两个候选。先算出该轮的配对差，再把 31 份差值排列起来取中位数](figures/matched.svg)

<details>
<summary>对照例题 · 取完中位数再相减，结果一样吗</summary>

| 条件 | 结果与判断 |
|---|---|
| 看 CPU 关，第二份 关，只比较推理 关 | 各自中位数相减为 -1.69 μs。view\_16 减 view\_128 的配对差中位数为 6.54 μs 。前者用时更短 14 / 31 轮。 |
| 看 CPU 开，第二份 关，只比较推理 关 | 各自中位数相减为 -1048.41 μs。view\_16 减 view\_128 的配对差中位数为 -1050.79 μs 。前者用时更短 31 / 31 轮。 |
| 看 CPU 关，第二份 开，只比较推理 关 | 各自中位数相减为 -4.87 μs。view\_16 减 view\_128 的配对差中位数为 -5.93 μs 。前者用时更短 22 / 31 轮。 |
| 看 CPU 关，第二份 关，只比较推理 开 | 各自中位数相减为 1.87 μs。view\_16 减 view\_128 的配对差中位数为 3.89 μs 。前者用时更短 10 / 31 轮。 |
| 看 CPU 开，第二份 开，只比较推理 开 | 各自中位数相减为 -330.98 μs。view\_16 减 view\_128 的配对差中位数为 -334.37 μs 。前者用时更短 31 / 31 轮。 |

</details>

这里有两个不同问题。“各自的一次典型时间是多少”可以分别取中位数。“同一轮里切换候选一般省多少”应先在每一轮相减，再取中位数。这两个计算次序一般不能交换。

```python
from statistics import median
from clocks import load
for folder in ("first","second"):
    p = load("lab/"+folder+"/match.json")["panel"]["times"]["train"]
    a, b = p["samples"]["view_16"], p["samples"]["view_128"]
    d = [i[1]-j[1] for i,j in zip(a,b,strict=True)]
    print(round(median(d), 2), sum(v<0 for v in d), len(d))
```

第一份中，16 减 128 的配对差中位数为 **+6.54 微秒**，16 只快了 14 轮。第二份为 **−5.93 微秒**，16 快了 22 轮。两个独立进程给出的方向都不相同。用户可以说这个层里改变了一大批乘积，不能据这两份样本承诺训练稳定提速。

<a id="s22-10-2"></a>

### 22.10.2　哪一个时钟没有跟着缩短

在同一套交错实验里，再将 R、从取频带到混合完成、从混合结果填表到 I 完成三件事单独拿出来测。中间结果提前就绪。以下为 [950DT 第一份](lab/README.md#data-match-json) 的 view 路径，时间单位均为微秒。

|保留 M|R|混合|填表与 I|完整推理|完整训练|
|---:|---:|---:|---:|---:|---:|
|128|69.35|134.25|139.54|286.60|897.31|
|16|70.53|132.33|140.41|288.47|895.62|

把第一行前三个数加起来，已经比带上局部支路的完整推理还大。这个现象并不矛盾。每个独立窗口都让主机等到设备完成，完整层可以连续发出多个操作。独立中位数也并不来自同一个请求。绝不能把三项之和从全层中扣除，声称局部支路花了负的时间。

看 R，实际输入始终有 128 条长度 512 的线，根本没有收到 M。看 I，全部 257 项的表仍然存在，只是零尾巴长短不同。看混合，从四个批矩阵乘和它们周围的整理操作入手。小矩阵的批数减少了，四次调用和前后步骤依然存在。单独计时显示这一段也没有八倍的变化。要进一步区分主机提交、工作不足和设备访存的比重，还要补对应形状的设备跨度和计数器。这些数足以否定八倍的预测，却不足以宣判只有哪一个瓶颈。

![图 22-42　前三项分别从自己的起点开始。先找出重复等待，再看第一列到底在哪一步才能读到 M](figures/clocks.svg)

<details>
<summary>对照例题 · 只改变截取的位置</summary>

| 条件 | 结果与判断 |
|---|---|
| M 16，看 CPU 关 | R\_16 70.53 μs · mix\_16 132.33 μs · I\_16 140.41 μs · 与 256 项参照的输出相对差为 0.7669。 |
| M 4，看 CPU 关 | R\_4 70.39 μs · mix\_4 132.65 μs · I\_4 137.95 μs · 与 256 项参照的输出相对差为 0.7869。 |
| M 16，看 CPU 开 | R\_16 90.25 μs · mix\_16 253.67 μs · I\_16 143.55 μs · 与 256 项参照的输出相对差为 0.7669。 |

</details>

换平台做一次反证。[同程序 CPU 第一份](lab/README.md#data-race-json) 中，view 的混合从约 543 降到 254 微秒，完整训练从约 3371 降到 2323 微秒。两套 CPU 记录中，训练各 31 轮全都朝着缩短的方向。正变换仍然是同样的工作。因而“FFT 先做完”只解释了为什么 R 不变，不能单独解释两台机器的全层差距。

<a id="s22-10-3"></a>

### 22.10.3　让每个候选面对正确的对手

在固定 M=16 下比较，才进入本次系统改写的验收。以下均为第一组交错中位数。每行都包含局部支路。已有的两张方向表可以复用，block 和 pblock 在本表每次都现拼复权重，没有假设参数固定。

|计算路径|CPU 推理，μs|CPU 训练，μs|950DT 推理，μs|950DT 训练，μs|
|---|---:|---:|---:|---:|
|完整变换，view 四乘|656.24|2322.94|288.47|895.62|
|完整变换，原生复数批乘|460.46|1719.64|该请求失败|未进入|
|完整变换，block 实块|540.90|1910.82|299.41|869.95|
|直接投影，partial 四乘|664.07|2016.34|154.47|555.83|
|直接投影，pblock 实块|556.36|1643.37|165.54|541.76|

在 CPU 上，假如只和四乘版本比训练，会认为 partial 已经很有吸引力。恢复原生复数批乘，它就失去了这个理由。再改成 pblock，才有资格竞争训练路径。推理中又是原生入口较快。先有一条能跑的替代路径，然后找一条值得击败的路径，这两步不能互相替代。

昇腾这组的部分投影值得继续。还能否把两个推理版本的结果直接沿用到训练？对比最后两行，推理和训练的先后顺序已经相反。把权重提前拼好，固定权重推理的 pfixed 在两次交错中为 125.95 和 137.06 微秒，完整 FFT 的 fixed 仍需走两次完整变换。若模型版本刚换过，提前准备的代价仍需交代。下一节把它放回去。

![图 22-43　固定 M=16，先沿一列找到最快的一行，再把同一行横着读到其他交付。缺失的格子没有时间值](figures/leaders.svg)

<details>
<summary>对照例题 · 挑出同一交付下的对手</summary>

**M 16，看 CPU 关，需要梯度 关，第二份 关**

时间中位数最小为 pfixed\_16。pfixed\_16 减 partial\_16 的配对差中位数为 -26.92 μs 。前者用时更短 31 / 31 轮。pfixed\_16 125.95 μs · partial\_16 154.47 μs · pblock\_16 165.54 μs · fixed\_16 263.50 μs · view\_16 288.47 μs · block\_16 299.41 μs

**M 4，看 CPU 关，需要梯度 关，第二份 关**

时间中位数最小为 pfixed\_4。pfixed\_4 减 partial\_4 的配对差中位数为 -21.70 μs 。前者用时更短 30 / 31 轮。pfixed\_4 131.67 μs · partial\_4 154.45 μs · pblock\_4 169.46 μs · fixed\_4 259.53 μs · view\_4 291.99 μs · block\_4 303.70 μs

**M 16，看 CPU 开，需要梯度 关，第二份 关**

时间中位数最小为 native\_16。native\_16 减 fixed\_16 的配对差中位数为 -44.51 μs 。前者用时更短 31 / 31 轮。native\_16 460.46 μs · fixed\_16 504.20 μs · pfixed\_16 521.77 μs · block\_16 540.90 μs · pblock\_16 556.36 μs · view\_16 656.24 μs · partial\_16 664.07 μs

**M 16，看 CPU 关，需要梯度 开，第二份 关**

时间中位数最小为 pblock\_16。pblock\_16 减 partial\_16 的配对差中位数为 -13.89 μs 。前者用时更短 22 / 31 轮。pblock\_16 541.76 μs · partial\_16 555.83 μs · block\_16 869.95 μs · view\_16 895.62 μs

**M 16，看 CPU 关，需要梯度 关，第二份 开**

时间中位数最小为 pfixed\_16。pfixed\_16 减 partial\_16 的配对差中位数为 -25.73 μs 。前者用时更短 31 / 31 轮。pfixed\_16 137.06 μs · partial\_16 161.59 μs · pblock\_16 177.63 μs · fixed\_16 280.11 μs · view\_16 308.64 μs · block\_16 318.70 μs

**M 16，看 CPU 开，需要梯度 开，第二份 开**

时间中位数最小为 pblock\_16。pblock\_16 减 native\_16 的配对差中位数为 -82.47 μs 。前者用时更短 31 / 31 轮。pblock\_16 1617.99 μs · native\_16 1711.52 μs · block\_16 1881.56 μs · partial\_16 1987.56 μs · view\_16 2287.63 μs

</details>

<a id="s22-10-4"></a>

### 22.10.4　主动把会赢的形状换掉

刚才一次只做 128 条线，每条 512 点。若想把直接投影做成算子库的默认实现，先加大工作集，让那个按 N×M 增长的成本显出来。

在 [scale.py](lab/scale.py) 中，用 64 个样本、32 条输入和输出通道，共 2048 条线。分别取 N 为 512、2048 和 4096。每档都把 M=16 与 M=N/2 放在一起交错，分别测完整 FFT 和直接投影的推理。注意这里较宽的一档仍然舍掉了最后一个奈奎斯特槽。两种实现都采用同样的四次实矩阵乘混合。方向表现成，权重和输入已在设备。每组 19 轮。每个候选对同样 M 的双精度结果作过完整输出比较。

|N|M|完整 FFT，μs|直接投影，μs|两张方向表|
|---:|---:|---:|---:|---:|
|512|16|512.42|158.45|128 KiB|
|512|256|595.97|352.89|2 MiB|
|2048|16|1066.23|193.03|512 KiB|
|2048|1024|1177.84|1626.47|32 MiB|
|4096|16|1666.90|229.66|1 MiB|
|4096|2048|1886.36|5552.82|128 MiB|

![图 22-44　把横向三档都分成窄带和宽带两条路线。在哪两档之间，应当撤回“直接投影一律更快”的建议](figures/scale.svg)

<details>
<summary>对照例题 · 让窄带的胜者面对宽带</summary>

| 条件 | 结果与判断 |
|---|---|
| 线长 4096，M 改到 N/2 关，第二份 关 | 两张表 1 MiB。direct16 减 fft16 的配对差中位数为 -1434.57 μs 。前者用时更短 19 / 19 轮。direct16 229.66 μs · fft16 1666.90 μs |
| 线长 512，M 改到 N/2 关，第二份 关 | 两张表 0.125 MiB。direct16 减 fft16 的配对差中位数为 -353.70 μs 。前者用时更短 19 / 19 轮。direct16 158.45 μs · fft16 512.42 μs |
| 线长 4096，M 改到 N/2 开，第二份 关 | 两张表 128 MiB。direct2048 减 fft2048 的配对差中位数为 3655.63 μs 。前者用时更短 0 / 19 轮。direct2048 5552.82 μs · fft2048 1886.36 μs |
| 线长 4096，M 改到 N/2 关，第二份 开 | 两张表 1 MiB。direct16 减 fft16 的配对差中位数为 -1434.67 μs 。前者用时更短 19 / 19 轮。direct16 227.36 μs · fft16 1669.24 μs |
| 线长 4096，M 改到 N/2 开，第二份 开 | 两张表 128 MiB。direct2048 减 fft2048 的配对差中位数为 3677.26 μs 。前者用时更短 0 / 19 轮。direct2048 5558.09 μs · fft2048 1881.59 μs |

</details>

只看宽带，实际配对结果十分明确。512 点时，两次独立记录各 19 轮，直接投影都更快。2048 与 4096 点，两次记录中它都没有赢过一轮。第二份的 4096 点宽带耗时分别为 1881.59 与 5558.09 微秒。回到相同的 4096 点，换成固定的 16 个模式，第二份又变成 1669.24 与 227.36 微秒。两组原件分别在[第一份](lab/README.md#data-scale-json)和[第二份](lab/README.md#data-scale-json)。

这里不能在 512 和 2048 中间画一条直线，求出一个可供所有网络使用的切换点。我们没有对这段区间逐点采样，分解因子也会随长度改变。更不能把这张表当作训练结果。它做成了一件更重要的事。给出同一设备、相同任务定义、同一套数值验收下的反例，让“一律替换”的立项条件无法成立。

<a id="s22-11"></a>

## 22.11　把第一次准备也放回用户的请求

<a id="s22-11-1"></a>

### 22.11.1　同一个输入长度，谁在替你提前工作

上一节计时以前，投影表已经建好，库计划也得到过使用。若服务只收到一个新尺寸就结束，用户并不会免费得到这些东西。我们把起点移到模型权重和输入已经驻留设备、但本轮变换还没有准备的时刻。计时前同步，清空这个进程中实验所用的计划缓存，设置本次容量。重置操作不计入请求时间。计时开始以后，首次查找、生成、必要的数据传送与执行都要算。

直接投影也从空表开始。每次遇到一个新长度，就在 CPU 以双精度生成角度、余弦和负正弦，再转成设备上的实表。一轮之内复用。这里可以拿长度作局部字典的键，是因为这个字典被约束在同一设备、同一种精度、同一种缩放和相同 M 的单次请求里。若将它挪到进程级别，就得把这些前提补进键或归属关系。

专门保留一个慢对照 remake，每一步都重建方向表。另一个候选 pfixed 在第一次使用时把权重也排成实块，之后使用相同的参数。不对 pfixed 报告训练时间。多个时间步换 X 和反馈，接入三份预先驻留的样本轮换，不能一直用昨天的频谱。

![图 22-45　把窗口起点移到第一份计划生成以前。每次重造、每个长度造一次和固定权重额外预排，分别在哪几步付钱](figures/window.svg)

<details>
<summary>对照例题 · 从第一份准备开始算</summary>

| 条件 | 结果与判断 |
|---|---|
| 步数 12，训练 关 | fft 4324.36 μs · partial 2020.17 μs · remake 6915.43 μs |
| 步数 1，训练 关 | fft 1393.29 μs · partial 637.78 μs · remake 631.84 μs |
| 步数 12，训练 开 | fft 12065.46 μs · partial 6453.29 μs · remake 11585.96 μs |

</details>

[连续程序](lab/joint.py) 中的完整训练，一步取回输出、X 梯度、复数权重两个实分量的梯度和局部权重梯度。每步是独立的求导图，所有步骤的交付物保留到窗口末尾。每轮以同一顺序定义输入，不同候选顺序随机。窗口末尾才显式等待。若调用内部发生同步，时间也留在里面。这与 22.7 节每次正变换都同步的时钟不同。这里没有把上一步的输出当成下一步的输入，也没有做跨步反向传播。

|固定 512 点，M=16|完整 FFT|按需生成并保留投影表|每步重建投影表|投影且固定权重预排|
|---|---:|---:|---:|---:|
|一次推理|1.393|0.638|0.632|0.650|
|三次推理|1.990|0.907|1.803|0.876|
|十二次推理|4.324|2.020|6.915|1.790|
|一次训练|2.568|1.040|1.051|不适用|
|十二次训练|12.065|6.453|11.586|不适用|

表中是 [950DT 第一份数据](lab/README.md#data-match-json)，各行单位为毫秒，取 13 轮的完整请求中位数。第一次只用一次，保留与重建本来就各建一次，几微秒之差不值得解释。推理到了十二次，不保留表的版本反而输给了完整 FFT。看[第二份](lab/README.md#data-match-json)，十二次推理依次为 4.428、1.995、6.991、1.781 毫秒。此时才有充分理由给这个形状保留一份可复用的投影表。

<a id="s22-11-2"></a>

### 22.11.2　三种长度需要几份计划

假设保留原来的 FFT 路径。480、512、513 三种长度轮换四轮，共十二步。分派、方向和上一节的实际条目数已经告诉我们怎么作第一个预测。

推理每个长度需要 R、I 两个对象。容量只有 3，可以使同一个长度连续重用。轮转到相同的长度前，还要经过其他四个对象，原先那两个都不在了。容量提高到 6 才能同时放下各自两份。

训练的每步顺序为 R、I、R、C。第三次是 dI 又用 R，第四次是 dR 所需的反方向完整复数变换，记为 C。虽然调用四次，按当前实现的键只有三个不同对象。于是三个长度同时保留需要 9 个位置。容量 6 原本足够推理，带反向后又会反复淘汰。

![图 22-46　让三种长度在同一条队列轮流出现。不要为第三个 R 多造一个对象，也不要漏掉最后一个 C](figures/working.svg)

把预测做成可重放的代码。只在这个模型里将类型与变换轴约定固定，键简写成长度和角色。

```python
from plans import predict
for calls in ("RI", "RIRC"):
    keys = [(n,k) for n in (480,512,513)*4 for k in calls]
    print(calls, [predict(keys,c)["misses"] for c in (3,6,9)])
```

推理输出 [24,6,6]，训练输出 [36,36,9]。现在才看时钟。

|950DT 完整请求|容量 3，ms|容量 6，ms|容量 9，ms|
|---|---:|---:|---:|
|轮转推理|14.85 / 15.11|6.16 / 6.35|6.16 / 6.35|
|轮转训练|30.38 / 29.34|30.44 / 29.34|15.77 / 15.40|
|分组推理|6.27 / 6.36|6.29 / 6.39|6.30 / 6.40|
|分组训练|15.33 / 15.97|15.28 / 15.99|15.27 / 15.89|

每格是两套记录各自的中位数，展示到 0.01 毫秒。观察变化发生在哪一步。只加到 6，推理已经改善，训练还没动。提高到 9，训练才出现大变化。把输入按长度分组，容量仍是 3，现象又消失。总的信号数、长度组成和 M 都没变。这个对照比“第二次更快”更能支持对计划复用的解释。具体缺失次数仍来自模型，实机能直接读到的是占用条目数和时间。

![图 22-47　第一步把容量从三加到六，第二步从六加到九。先把训练行遮住，试着从推理行猜出训练的转折点](figures/turn.svg)

<details>
<summary>对照例题 · 同样十二步需要多少准备</summary>

| 条件 | 结果与判断 |
|---|---|
| 训练 关，按长度分组 关，第二份 关 | 容量 3，预测准备 24 次，实测 14.85 ms。 容量 6，预测准备 6 次，实测 6.16 ms。 容量 9，预测准备 6 次，实测 6.16 ms。 |
| 训练 开，按长度分组 关，第二份 关 | 容量 3，预测准备 36 次，实测 30.38 ms。 容量 6，预测准备 36 次，实测 30.44 ms。 容量 9，预测准备 9 次，实测 15.77 ms。 |
| 训练 关，按长度分组 开，第二份 关 | 容量 3，预测准备 6 次，实测 6.27 ms。 容量 6，预测准备 6 次，实测 6.29 ms。 容量 9，预测准备 6 次，实测 6.30 ms。 |
| 训练 关，按长度分组 关，第二份 开 | 容量 3，预测准备 24 次，实测 15.11 ms。 容量 6，预测准备 6 次，实测 6.35 ms。 容量 9，预测准备 6 次，实测 6.35 ms。 |
| 训练 开，按长度分组 开，第二份 开 | 容量 3，预测准备 9 次，实测 15.97 ms。 容量 6，预测准备 9 次，实测 15.99 ms。 容量 9，预测准备 9 次，实测 15.89 ms。 |

</details>

本次安装件初始容量是 10，原本就比 9 大。为了制造反例才主动把容量压小。若服务真实序列只有这些计划，便不能拿容量 3 的反例去承诺“调大默认缓存可以把训练加快一倍”。还要给其他层和请求留位置，统计真实工作集、每份条目的设备占用、请求之间是否互相驱逐，以及重排会不会破坏时序或增加等待。

<a id="s22-11-3"></a>

### 22.11.3　把低精度请求送到能完成的地方

还剩一个上线问题。模型调用者递来的是 FP16。你是否可以把第 22.10 节 FP32 的数字直接填回去？

先用 [route.py](lab/route.py) 在小输入上逐段尝试原生入口，记录失败在正变换、逆变换还是求导。当前两套 CPU 记录中，FP32 与 FP64 完成往返与求导，FP16 和 BF16 在 R 阶段被拒绝。当前 950DT 两套记录中，FP32 通过。Half 和 BFloat16 这两份请求在 R 阶段收到类型拒绝，Double 则在普通执行分支调用矩阵乘处失败。最后一种错误还提供了路径上的反向证据，但它属于另一种类型，不能用来替代 FP32 的实际任务采集。

允许计算内部使用 FP32 时，可以写一个非常短的边界适配。最外层的数据、两组参数、上游反馈都是调用者类型。层内部转成 FP32，最后把输出转回。外部反馈穿过输出转换，输入与参数的梯度穿过各自的输入转换。真正验收的是外部读到的这些数。

```python
from spectral import batch, basis
from promote import execute
import torch
q = batch().move(dtype=torch.float16)
out = execute(q, "direct", basis(512,16), True)
print([(list(a.shape), str(a.dtype)) for a in out])
```

[适配程序](lab/promote.py) 在设备上另量三条路。第一条升到 FP32 后做完整变换。第二条升到 FP32 后走已有表的部分投影。第三条用最朴素的方式把请求送回 CPU，按 FP32 走普通层，再把结果带回，计入在设备边界拿回全部所需梯度的时间。第三条直接转换整个输入记录，包括记录里的反馈字段，前向并不需要读那一份反馈。这是按整份记录搬运的保底对照，还可以进一步缩小搬运范围。

|512 点，M=16，第一份中位数|设备上完整变换|设备上部分投影|经主机的保底路径|
|---|---:|---:|---:|
|FP16 请求，推理|446 μs|255 μs|1104 μs|
|FP16 请求，训练|1130 μs|740 μs|3208 μs|
|BF16 请求，推理|428 μs|247 μs|1056 μs|
|BF16 请求，训练|1070 μs|726 μs|3111 μs|

[第一组](lab/README.md#data-promote-json)和[第二组](lab/README.md#data-promote-json)每组交错 23 轮。参照取的是同一批已经按外部类型舍入的输入，再升到双精度计算。所有候选的输出和所需梯度中，最大的相对二范数误差约为 FP16 的 0.00021、BF16 的 0.00175。这个比较回答“收到这份输入以后还能交付到什么程度”，没有覆盖把原模型从 FP32 改成低精度时的输入量化损失，也不保证很多步迭代以后误差仍然很小。

![图 22-48　把发起调用时的数据类型写在两端。任何一条跨过设备或精度的边，都要给去程与回程各留一个位置](figures/fallback.svg)

<details>
<summary>对照例题 · 把转换与回退放回来</summary>

| 条件 | 结果与判断 |
|---|---|
| 外部用 BF16 关，包含梯度 关 | promote\_infer 445.67 μs · direct\_infer 255.33 μs · host\_infer 1104.27 μs |
| 外部用 BF16 开，包含梯度 关 | promote\_infer 427.64 μs · direct\_infer 246.98 μs · host\_infer 1055.72 μs |
| 外部用 BF16 关，包含梯度 开 | promote\_train 1130.24 μs · direct\_train 739.76 μs · host\_train 3207.99 μs |
| 外部用 BF16 开，包含梯度 开 | promote\_train 1070.16 μs · direct\_train 725.90 μs · host\_train 3111.34 μs |

</details>

<a id="s22-11-4"></a>

### 22.11.4　将申请分给四位工程师

现在可以重写立项意见。先写下一条不可破坏的约定，再写一条能推翻建议的实验。这样即使硬件换代，复查仍然有起点。

|责任位置|这一轮值得尝试的改动|看到什么就撤回或改道|
|---|---|---|
|模型接口与图优化|证明只有固定频带被消费，其余项在逆变换前为零，将两侧模式选择传给实现|存在完整谱消费者、动态选频、额外的高频写入或需要坐标导数|
|PyTorch 与算子适配|保留奇偶长度、轴序和缩放，在复数乘法边界验证实分量表示，按真实消费者安排复制|重复整理虽少，完整请求却不快，或者任一份梯度失配|
|CANN 与数学库|在合适的长度与频带比例下比较小范围投影，检查计划生成、参数绑定、任务和临时空间|宽带反例出现，表占用挤走其他工作，或者现有库的新实现已经更快|
|训练和推理运行时|按真实到达顺序估算工作集，给计划和固定参数分别管理失效，必要时按长度分组|默认为现有请求留足了容量，或分组增加的等待超过节省|

开篇第一份“重写 FFT”的申请需要补充证据。完整变换在本组窄带里确实有可绕开的工作。已经有调用级别的改法能替它省下很多，不必把第一轮投入全部放在新的变换内核上。若宽带是线上主力，先把真实计划工作集留住，比较不同布局与已成熟的完整变换。还剩下显著并可定位的设备变换成本，才进入内核设计。

第二份“缓存频谱”的申请应当退回。现有证据支持共用变换安排、固定方向表和经过版本管理的权重表。新的一帧必须从新输入算出这一次的频率系数。

第三份“两次矩阵乘”可以进入限定形状的试用。先以当前窄带样本试点，带着实测过的完整 FFT 回退。到线上还要量真实输入形状分布、整网质量、持续占用和尾部时延。把 4096 点、2048 模式的反例也带进验收，保证未来的自动选择器有机会作出相反的判断。

![图 22-49　从左侧输入开始，依次检查读者、准备、容量与交付。走到任意一个否决点以后，找到仍可用的那条路](figures/decision.svg)

<a id="s22-12"></a>

## 22.12　实验课　复查一份频域加速申请

<a id="s22-12-1"></a>

### 22.12.1　从一条不依赖硬件的否决意见开始

进入 ch22 目录。先看[实验手册](lab/README.md)，用未加载设备扩展的 CPU 环境执行。每次输出到一个尚未创建的目录。

```bash
python lab/run.py local

python lab/run.py cpu --full
```

第一步只看 local 的四个点。用一个带非零虚部的系数、一个奇数长度和一个非对称脉冲，否决三种错误实现。再给程序一个新的输入，检查即使计划没变，输出是否确实随新值而变。

第二步读 cpu 的 host、places 与 plane_cpu。在一张空白纸上画出 dR 需要的表。逐项找父事件，把可共享存储的视图与必须另排的拷贝分开。用一对 m 相同的程序验证输出和三份导数，然后才打开计时记录。CPU 上原生复数入口可用，就应当给它参加对照的机会。

第三步把自己放回请求入口。打开随书的两套数据，写下先验预测，分别按“已有方向表”“本次首次生成”“每次重新生成”进行比较。检验这三个条件有没有让两条路径交换先后。

```python
from clocks import load
for name in ("first", "second"):
    w = load("lab/"+name+"/match.json")["series"]["windows"]
    for k in ("infer_once","infer_same12","train_same12"):
        z = w[k]
        print(name, k, [z["median"][p] for p in ("fft","partial","remake")])
```

第四步，在已经配置好库的开发环境里把主机计划和设备试验分开。给出可用逻辑 CPU 编号后再运行并发对照。给 cuFFT 的开关只会编译、链接并执行宿主检查。昇腾入口需要已分配的单卡，分别在独立进程执行。以下是可单独选择的命令。

```bash
python lab/run.py plans --fftw
python lab/run.py geometry --cuda-build
python lab/run.py trace --npu --only board cache
python lab/run.py whole --npu
```

若只有 CPU，仍然可以从两套随书采集重建所有时序。把“我在本机量到”和“我从固定版本记录复算”分别标注。把本次支持的设备、版本和请求写到报告第一行。在报告最后写出一种应当退出候选的形状，附上足以让下一位复查者重做判断的输入与程序。

![图 22-50　先用小输入回答算得对不对，再用请求窗口回答省下什么。哪些格子不能只凭一次计时打勾](figures/accept.svg)

<a id="s22-12-2"></a>

### 22.12.2　练习

**1　工作量真的减了八倍吗。** 令 B=4、C=12、O=20、N=1025，M 从 64 改为 8。请写出完整单边谱、保留的输入、混合结果和恢复后的形状。两次分别有多少项复数乘积？若可缩短的部分只占原串行时钟的 20%，其余部分不动，给出整体提速的极限和这一段恰好提速八倍时的结果。

**2　一份过于宽松的验收。** 四点亮点从位置 1 向右移动到位置 2。写出默认正向尺度下的两份完整频谱。若实现把符号方向写反，为什么只用第二份输入验收也抓不到它？设计两个互补的断言。

**3　奇数轴的最后一笔。** n 为 10 和 11 时，单边谱各有几项？若上游对 I 的输出只在第 0 号点给出反馈 1，使用 `ortho`，请写出最后一个单边位置的实部梯度。把每个位置都乘二会错在哪里？

**4　没有消费者的另一半。** 保持 22.5 节的四点 R 和 `ortho`，把单边上游反馈改为 [0,2i,0]。手算四个输入的实梯度。若直接用 I，哪个非零数最先暴露错误？

**5　描述符的两个单位。** 六条长度 9 的 FP32 信号按采样时刻交错。输出按信号连续，类型为复数 FP32 对。请给出两侧的步幅、批距，并分别算出编号 4 的信号在时间 3 和频率 3 的字节偏移。若改用 FFTW 就地实变换的常规连续行布局，每行最少要放几个实数？

**6　多出的行距还在不在。** 仍走本章固定提交的普通单轴 R 分支。原长 480，已知质因子为五个 2、一个 3 和一个 5。按从大到小、能乘且积不超过 32 就合并的规则，求两组因子及其排序。预测逻辑输出长度、最后一个因子取半后的暂存行距。哪些设备证据能推翻预测？

**7　一个峰值，两次申请。** 某录制窗口开始时已有 100 MiB，接着申请 8 MiB 的 A、16 MiB 的 T，释放 T。申请 4 MiB 的 B、又申请 16 MiB 的 T，释放 T 和 A，返回 B 的一半视图。假定每次释放立刻可复用，忽略对齐。总申请量、相对峰值、结束增量和返回值逻辑容量分别是多少？若想降低队列的长期保留，哪一次复制值得试？

**8　条目数没有变化。** 空的容量二缓存收到 A、B、A、C、A、B。每次命中移到队尾，写出命中序列和最终次序。若改成仅在新建时排队，结果有什么不同？为什么读两次 size 不能替代本题？

**9　计划做完只算一半。** 一种方案准备 1.2 毫秒，每批执行 75 微秒。另一种准备 6 毫秒，每批执行 45 微秒，但要额外整理 12 微秒才能交给下一层。最少要几批才严格省时？若另一方案还要用 8 MiB 不可重叠共享的工作区，四条流并发各有一份在执行，至少要为工作区准备多大空间？

**10　一个不合法的固定权重优化。** 在一次训练前预先把 U、V 拼成实块，在十步内一直使用。每步优化器都更新 U 和 V，程序却重用拼出的张量。列出两个不同的错误。若只把拼接提前到每次前向开始时，反向中 U 和 V 各应怎样合并对应块的反馈？

**11　只做 16 个位置。** N=2048，M=16，输入和输出各有 24 条通道，B=8。求 P 和 Q 的 FP32 总容量，以及两次直接投影合计的实数乘积项数。再给系统加一个完整谱上的高频损失，哪一半还能保留？如果模型只保留 16 个位置却从每个输入动态选取，结论又如何变化？

**12　迁移到预报服务。** 三种长度的每批训练次序是 R、I、R、C。服务将请求按长度凑满六个才提交，查计划命中率上升到九成，尾部时延反而增加。请设计最少两组能区分等待、锁竞争和实际变换成本的对照。若产品要求同一条轨迹严格按时序推进，应撤回什么做法？

<a id="s22-12-3"></a>

### 22.12.3　解答与复查

**1**　K=513。四个形状依次是 [4,12,513]、[4,12,M]、[4,20,M]、[4,20,1025]。混合需要 4×12×20×M 项复数乘积，分别为 61440 和 7680。把这一段完全消掉，总时钟也至少剩 0.8，提速上限为 1.25 倍。该段提速八倍，总时间为 0.8+0.2/8=0.825，约为原速度的 1.212 倍。若不同支路重叠，先找出末端还在等待的工作再计算。

**2**　位置 1 的频谱为 [1,−i,−1,i]，位置 2 为 [1,−1,1,−1]。第二份只含实数，正负旋转的差异被对称性消掉。第一个断言要求位置 1 的第 1 个频率系数的虚部为 −1。第二个断言给逆变换一份由手算得到的正确频谱，要求峰值回到指定位置。如果只做经过同一对程序的往返，两边恰好都改了方向时仍有可能互相抵消。

**3**　两者都存 6 项。从第 0 号点来的反馈，先作 R，各项都是 1 除以原长的平方根。10 点的第 5 项与自己配对，导数为 1/√10。11 点的第 5 项还有第 6 项这个伙伴，导数为 2/√11。无差别乘二会把两个长度的 0 号槽都算错，也会算错偶数长度的最后一项。

**4**　先在后面补一个零。唯一一支 2i 依次乘 1、i、−1、−i，取实部再除以二，得到 [0,−1,0,1]。直接用 I 会额外给出来自完整谱第 3 项的贡献，得到 [0,−2,0,2]。从第 1 个位置就能判错。把反馈改到 0 号槽会使错误的规则碰巧通过，所以应同时保留内部与边界测试。

**5**　输入步幅 6、批距 1，按实数计。输出步幅 1、批距 5，按复数计。时间 3 的字节偏移为 (4+3×6)×4=88，频率 3 的字节偏移为 (4×5+3)×8=184。改为就地、连续实数行，需要为 5 个复数留 10 个实数位置，原长仍是 9。

**6**　先把 5、3、2 乘为 30。再乘 2 就超过 32。余下四个 2 合成 16，排序为 [16,30]。逻辑长度是 241，暂存行距预计为 16×(15+1)=256。要核相邻通道起点差、第二个批矩阵乘中有无 16 组、每组输出的 32 个实数分量以及末尾切片。若实际选了另一条库路径，就不能要求它服从这次预测。可以把 [route.py](lab/route.py) 的采集长度加入 480，在新目录增加核查。

**7**　四笔申请之和为 44 MiB。两个短时高点分别比起点多 24 和 28 MiB，所以相对峰值为 28 MiB，对应绝对峰值 128 MiB。返回视图逻辑长度 2 MiB，但仍关联整个 B，结束增量为 4 MiB。若没有别的用户持有 B，可以在入队前复制两兆并释放 B。那一刻可能暂时同时保留两份，是否能降峰值取决于队列与其他对象的存活时刻。

**8**　最近最少使用策略依次为缺、缺、中、缺、中、缺。队列从旧到新依次为 A，AB，BA，AC，CA，AB。仅在新建时排队的策略依次为缺、缺、中、缺、缺、缺，队列依次为 A，AB，AB，BC，CA，AB。除了第一次，条目数始终是 2。逻辑不同的两条实现甚至能在最后保有相同的内容。需要比较中间访问序列。

**9**　额外准备为 4800 微秒。每批净省 75−45−12=18 微秒。266 批只能省 4788 微秒，267 批才严格超过准备费用。四份独占的 8 MiB 需要 32 MiB。这笔预算还没算计划本身、输入、输出和整理缓冲。若内存限制迫使减小并发度，就要重新测排队时间。

**10**　即使数值不立即报错，第二步开始也可能使用旧参数。若保留第一次拼接的求导关系，还可能再次访问已释放的反向对象。若干脆把它分离，参数又收不到梯度。每一轮都应从当前参数建立本轮的拼接，允许框架追踪。把四个块收到的反馈按左上、右上、左下、右下记成 G11、G12、G21、G22。U 接收 G11+G22，V 接收 G12−G21。负号来自左下块的 −V。

**11**　P、Q 合计 16×2048×16=524288 字节，即 512 KiB。两次乘积总数为 2×8×(24+24)×2048×16=25165824。新增完整谱损失后，正向的 P 不能替代完整输出。若混合写回高位仍为零，Q 还可以试用。动态选取时，若事先不知位置，固定的前 M 列不能代替选择过程。即使索引来自另一条支路，还得按实际的频率选对应的方向和成对系数，再计入索引与重排的时间。

**12**　先用相同到达日志，在不分组、限定等待时间分组和凑满再提交之间轮换，保持计划容量和并发不变。若增加的是到达到出队这一段，先改等待上限。第二组把输入预先备齐，用同一组已热计划比较单线程与并发执行，记录进入查找、返回、提交和结果就绪的时刻。可以再令容量分别足够和不足，隔离创建与锁的影响。若取计划已经很快，设备区间却变长，检查独立工作区、流上其他工作与布局任务。报告全程分位数时保留每个请求自己的阶段记录，不把各阶段的高分位直接相加。同一条轨迹有先后依赖时，撤回会跨越依赖的重排，只在相互独立的成员之间尝试分组。

<a id="s22-13"></a>

## 22.13　本章总括　计划可以留，亮点已经走了

合上这一章，请在纸上重新画那条四点的线。第 1 个点亮起。手里有四支同样长的箭头，只有方向告诉你亮点在哪里。让亮点再往右走一格。所有的幅值都没变，正确答案却已经换了位置。

这幅小图足够用来复查一份复杂的频域系统。给它再画三条线。

**第一条线从用户要的答案往前走。** 哪些位置必须交付，哪些频率会有人读？如果要把输出加回整张网格，保留十六个频率并不能把网格缩成十六个点。如果其他分支从不读高频，就有机会只算指定的投影。为了确定自己究竟省掉了什么，要找到代码里真正开始少算的那一行。

**第二条线跟着数走。** 一个逻辑位置里有两个实分量，一个没存下来的伙伴可能给它带回第二份梯度。反过来，切片没有交给任何人的位置，就没有人会送回反馈。底层存储、通信和临时分配只认实际的步幅与存活时刻。只看半谱的形状，既算不出反向要交几份贡献，也算不准最忙时要留多少内存。

**第三条线跨过两次调用。** 画箭头的规则可以留给下一次，箭头所描述的亮点已经走了。变换计划、方向表、固定参数和本次频谱，各自需要不同的失效条件。命中的那一刻，用户可能还在等同组的其他请求，也可能仍要为工作区和下一层的读法付钱。

![图 22-51　让亮点移动一格，保留画箭头的规则。遮住图以后，从答案、数据与两次调用之间的关系重新画出三条线](figures/remember.svg)

<details>
<summary>对照例题 · 合上书再移一次亮点</summary>

| 条件 | 结果与判断 |
|---|---|
| 新亮点 2 | 旧位置 1，新位置 2。方向表可以保留。频谱要重算。第 1 项从 −i 变为 −1。 |
| 新亮点 3 | 旧位置 1，新位置 3。方向表可以保留。频谱要重算。第 1 项从 −i 变为 i。 |

</details>

现在再看开头的两张报告。我们能解释为什么少做七分之八的通道乘积，训练时钟却几乎没动。也能给出一种更快的窄带实现，亲手构造一种让它输掉的宽带输入。真正值得带走的习惯是，**先问谁还在等哪几个数，再决定哪些数可以不算，哪些工作可以只做一次。**

下一章把这层程序中间的 `bck,kco->bok` 单独取出来。式子只写了要交回哪些下标，没有说要先排哪张表、先乘哪两项，更没有要求哪一份中间结果必须真的落到内存。现在，轮到我们替这个式子做选择了。

---

[AI Infra 一本通](../../../README.md) · [AI4S 全书目录](../../README.md) · [CANN、硬件架构与领域算子库](../README.md) · [上一章](../ch21/README.md) · [下一章](../ch23/README.md)
