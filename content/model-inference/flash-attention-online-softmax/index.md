---
title: "一行还没算完，FlashAttention 为什么能丢掉注意力分数？"
date: 2026-12-24T01:28:18+08:00
lastmod: 2026-12-24T01:28:18+08:00
draft: true
description: "用四个分数和四个二维 Value 手算 FlashAttention 的分块前向，推导最大值、指数和与加权向量的更新，再用 Python 验证掩码和不同块大小。"
summary: "后一块里出现更大的分数，前一块算出的结果还算数吗？用四个 token 手算一次，再算一算 4K 序列上两张中间矩阵的读写量。"
tags: ["模型推理", "FlashAttention", "Online Softmax", "Attention", "GPU"]
categories: ["模型推理"]
math: true
ShowToc: true
TocOpen: true
---

在[讨论 Softmax 优化](https://zhangge.dev/ai-fundamentals/softmax-optimization/)时，我们用一次扫描求出了最大值和归一化分母。最后还留了一个问题。如果要输出每个位置的概率，算完分母以后，还得再看一遍每个分数。

那 FlashAttention 怎么就能把算过的分数丢掉？

关键在于 Softmax 后面紧跟着一次矩阵乘法。假设当前只关心一个 Query，最终要交给下一层的是一个加权和。**分母还没算完时，分子也可以跟着算。** 后面遇到更大的分数，把两者按同一个比例缩放就行。

先用四个 token 算一遍。

## 四个分数，分成两块

固定一个注意力头、一个 Query，不考虑 Dropout。记已经做过缩放的分数为 $s_j=q^\mathsf{T}k_j/\sqrt d$，对应的 Value 向量为 $v_j$。把分数选成几个自然对数，取指数后刚好是整数。

| 位置 | 分数 | 指数 | Value |
| --- | ---: | ---: | --- |
| 1 | $0$ | 1 | $(2,0)$ |
| 2 | $\ln 2$ | 2 | $(0,2)$ |
| 3 | $\ln 4$ | 4 | $(4,2)$ |
| 4 | $0$ | 1 | $(2,4)$ |

如果四个位置一次全部读进来，Softmax 概率为 $(1,2,4,1)/8$。代入加权和，得到

$$
\begin{aligned}
o&=\frac{v_1+2v_2+4v_3+v_4}{8}\\
 &=\frac{(20,16)}{8}=(2.5,2).
\end{aligned}
$$

现在假设每次只能看到两个位置。先看位置 1 和 2，算完就要把这两个分数丢掉。手里应该留下什么？

### 第一块只留下三个量

为了数值稳定，先减去当前块的最大值 $m_A=\ln 2$。两个位置的指数权重变成了 $1/2$ 和 $1$。

把它们加起来，可以得到归一化分母。再用同样的权重乘上 $v_1$ 和 $v_2$，可以得到一个还没有除以分母的向量。

$$
\begin{aligned}
\ell_A &= \tfrac12+1=1.5,\\
u_A &= \tfrac12(2,0)+1\cdot(0,2)=(1,2).
\end{aligned}
$$

只需保存 $m_A$、$\ell_A$ 和 $u_A$。前两个是标量，最后一个向量的长度等于 Value 的维度。此时如果序列结束，直接返回 $u_A/\ell_A$ 就行。

### 第二块出现了更大的分数

位置 3 和 4 中，最大值是 $m_B=\ln 4$。相对于这个最大值，权重分别是 $1$ 和 $1/4$。

$$
\begin{aligned}
\ell_B &=1+\tfrac14=1.25,\\
u_B &=(4,2)+\tfrac14(2,4)=(4.5,3).
\end{aligned}
$$

两块直接相加会得到 $(5.5,5)/2.75$，第一个分量是 2，和刚才的 2.5 对不上。

问题出在位置 2 和位置 3。它们在各自块内都拿到了权重 1，但位置 3 的原始指数恰好是位置 2 的两倍。直接相加，等于把它们当成同样重要。

要把第一块换算到 $\ln 4$ 这个新基准上，所有旧权重都要乘

$$
a=e^{m_A-m_B}=e^{\ln 2-\ln 4}=\tfrac12.
$$

这个因子和旧位置的编号无关。于是可以直接缩放已经累加好的分子与分母。

$$
\begin{aligned}
\ell &=\tfrac12\cdot1.5+1.25=2,\\
u &=\tfrac12(1,2)+(4.5,3)=(5,4),\\
o &=u/\ell=(2.5,2).
\end{aligned}
$$

结果对上了。整个过程中，我们没有再读取位置 1 和 2 的分数，也没有重新读取这两个位置的 Value。

{{< worked-example "attention" >}}

把位置 3 的指数从 4 改成 2，两块的最大值就一样了，这时直接相加也能算对。再改成 8，看看哪一块需要缩小。还有个小问题留给你，这个例子里无论怎么改，正确输出的第二个分量为什么始终等于 2？

## 从两块推广到任意多块

假设已经处理了集合 $A$ 中的所有可见位置。手里保存的三个量满足

$$
\begin{aligned}
m &=\max_{j\in A}s_j,\\
\ell &=\sum_{j\in A}e^{s_j-m},\\
u &=\sum_{j\in A}e^{s_j-m}v_j.
\end{aligned}
$$

读入下一块 $B$，先更新最大值 $m'=\max(m,\max_{j\in B}s_j)$。对任意一个旧位置，都有

$$
e^{s_j-m'}=e^{m-m'}e^{s_j-m}.
$$

把公共因子 $a=e^{m-m'}$ 提到求和符号外，就得到了可以直接写进循环的更新式。

$$
\begin{aligned}
\ell' &=a\ell+\sum_{j\in B}e^{s_j-m'},\\
u' &=au+\sum_{j\in B}e^{s_j-m'}v_j.
\end{aligned}
$$

如果新块没有刷新最大值，$a=1$。如果最大值变大，$0\lt a\lt 1$，历史贡献就等比例缩小。只要处理完每一块后都维持上面的三个定义，最后做一次除法就能得到整行输出。

这里沿用了 [FlashAttention-2 的前向写法](https://arxiv.org/pdf/2307.08691#page=6)，循环中保留未归一化的加权向量。读[第一篇 FlashAttention 论文的 Algorithm 1](https://arxiv.org/pdf/2205.14135#page=5) 时会看到分块更新已归一化输出的写法。用 $u=\ell o$ 在两种表示之间换算，就能把它们对应起来。

## 算到这里，到底省了哪些读写？

把一个 Query 换成一块 Query。每个线程块可以让多行共享刚读进来的 K、V 分块，算出一小块分数，完成行归约和加权累加，随后复用这块片上空间。每一行有自己独立的 $m$、$\ell$ 和 $u$。

看一组具体的形状。取单条序列、单个头、序列长度 $N=4096$、头维度 $d=128$，按完整的稠密注意力计算。为了只比较张量大小，下面统一按每个元素 2 字节估算。

| 张量 | 形状 | 大小 |
| --- | --- | ---: |
| $Q$、$K$、$V$、$O$ 中的任意一个 | $4096\times128$ | 1 MiB |
| 分数矩阵 $S$ | $4096\times4096$ | 32 MiB |
| 概率矩阵 $P$ | $4096\times4096$ | 32 MiB |

假设基线用三个独立算子，显式保存两张中间矩阵。第一个算子写出 $S$，第二个读入 $S$ 并写出 $P$，第三个再读入 $P$。沿着这四次操作数一遍，单个头就有 $4\times32=128$ MiB 的逻辑读写。

FlashAttention 把这两张矩阵的计算和使用放在同一个分块循环里，省去了完整 $S$、$P$ 的写出和读回。**128 MiB 是这条基线路径的中间张量读写量。** 实际 HBM 流量还取决于片上缓存命中、K/V 分块重读、数据类型和具体实现，不能把这个数直接当作实测节省量。

这里也能看出两种性能现象。

- 长序列 Prefill 里，$N$ 翻倍，完整分数矩阵会变成原来的四倍。避免存下整张矩阵很有价值。
- 单步 Decode 只算一个新位置时，每个头的分数形状已经是 $1\times N$。历史 K、V 仍然要读。若问题是常驻的 KV Cache 太大，可以继续看[滑动窗口](https://zhangge.dev/ai-fundamentals/mistral-sliding-window-attention/)或 [MLA](https://zhangge.dev/ai-fundamentals/multi-head-latent-attention/)怎样改变缓存内容。

对完整的稠密注意力，$QK^\mathsf{T}$ 和 $PV$ 的主要计算量仍然随 $N^2d$ 增长。分块改变了数据搬运和中间结果的保存方式。

## 用 Python 验证分块大小和掩码

下面只验证一行的等价性。输入是已经算好的分数和同维度的 Value 向量，要求长度相同、非空，块大小为正整数。掩码位置用负无穷表示。运行只需要 Python 标准库。

```python
from math import exp, inf, isclose, log


def attention_row(scores, values, tile):
    # scores 已经做过缩放和掩码。这里只保存当前块和一个输出向量。
    m, z = -inf, 0.0
    u = [0.0] * len(values[0])
    for start in range(0, len(scores), tile):
        block = scores[start:start + tile]
        peak = max(block)
        if peak == -inf:
            continue
        new_m = max(m, peak)
        scale = exp(m - new_m)
        u = [a * scale for a in u]
        z *= scale
        for j, score in enumerate(block, start):
            w = exp(score - new_m)
            z += w
            for k, v in enumerate(values[j]):
                u[k] += w * v
        m = new_m
    return [a / z for a in u] if z else u


s = [0.0, log(2), log(4), 0.0]
v = [[2, 0], [0, 2], [4, 2], [2, 4]]
for tile in (1, 2, 3, 4):
    out = attention_row(s, v, tile)
    print(tile, out)
    assert max(abs(a - b) for a, b in zip(out, [2.5, 2.0])) < 1e-12
assert attention_row([-inf] * 4, v, 2) == [0.0, 0.0]
masked = [-inf, -inf, log(4), 0.0]
result = attention_row(masked, v, 2)
assert all(isclose(a, b) for a, b in zip(result, [3.6, 2.4]))
```

四种块大小的输出都是 `[2.5, 2.0]`。其中 `tile=3` 还覆盖了最后一块不满的情况。

最后一组输入把前两个位置设为负无穷。块大小为 2 时，第一块全部被遮住，应该直接跳过。否则第一轮就可能计算 $-\infty-(-\infty)$，让后面所有累加都变成 NaN。剩下两个有效位置按 $4:1$ 加权，答案为 `[3.6, 2.4]`。

整行都被遮住时，数学上分母为 0。示例约定返回零向量。接入实际框架时要单独确认它对全掩码行的约定。

## 回头看最开始的问题

单独求 Softmax，输出有 $N$ 个概率。后面接了 $PV$，最终需要的是一个固定维度的向量。正是这个差别，使我们可以在扔掉一块分数之前，把它对最终输出的贡献完整地累加下来。

前面留下的小问题也能用加权和回答。位置 1、2、4 的第二个分量按 $1:2:1$ 加权，均值正好是 2。位置 3 的第二个分量也是 2。两边怎么重新分配权重，都不会改变这个均值。

这里验证的是实数运算下的等价关系。实际内核还会受到精度、归约顺序和并行切分的影响。上面的 Python 循环适合验证公式，评估吞吐或延迟还要在目标 GPU 上用相同形状、掩码和精度比较。

## 延伸阅读

- [Online normalizer calculation for softmax](https://arxiv.org/pdf/1805.02867#page=3) 的 Algorithm 3 给出了在线更新最大值和分母的过程。
- [FlashAttention](https://arxiv.org/pdf/2205.14135#page=6) 的 Theorem 2 分析了受限片上存储条件下的 HBM 访问量。
- [FlashAttention-2](https://arxiv.org/pdf/2307.08691#page=5) 解释了为什么可以推迟输出的归一化。
