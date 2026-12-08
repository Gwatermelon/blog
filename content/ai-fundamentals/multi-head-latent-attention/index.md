---
title: "Multi-Head Latent Attention"
date: 2026-12-08
lastmod: 2026-12-08
draft: false
description: "精读 DeepSeek-V2 的 Multi-Head Latent Attention（MLA）：低秩 KV 联合压缩、矩阵吸收与解耦 RoPE 如何共同降低 KV Cache 开销。"
summary: "精读 DeepSeek-V2 的 Multi-Head Latent Attention（MLA）：低秩 KV 联合压缩、矩阵吸收与解耦 RoPE 如何共同降低 KV Cache 开销。"
tags: ["AI 基础", "MLA", "DeepSeek", "KV Cache", "RoPE"]
categories: ["AI 基础原理"]
math: true
imageLoading: eager
ShowToc: true
TocOpen: true
---

Multi-Head Latent Attention（MLA）最早提出于 DeepSeek-V2 论文

[https://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

其主要在

第 2.1 节 “Multi-Head Latent Attention: Boosting Inference Efficiency”，重点是：

- 2.1.2：低秩 Key-Value 联合压缩；
- 2.1.3：解耦旋转位置编码（Decoupled RoPE）；
- 2.1.4：与 MHA、GQA、MQA 的 KV Cache 开销比较。

![MHA、GQA、MQA 与 MLA 的注意力机制和缓存方式对比](mla-attention-mechanisms.png)

它和我们前面聊的 GQA、SWA 一样，核心目标都是：在大模型推理时大幅压缩 KV Cache 显存占用、降低内存带宽瓶颈，同时尽可能保住甚至提升模型效果。

## MLA 解决的核心痛点

在自回归生成时，传统的多头注意力（MHA）需要为每个 Token 的每个注意力头保存完整的 Key 和 Value 向量，随着上下文变长和并发增大，KV Cache 会迅速吃光显存并拖慢解码速度。

此前业界主要有两类思路：

1. 减少头数（MQA / GQA）：让多个 Query 头共享同一组 KV 头。这虽然省了显存，但因为 KV 头数量变少了，有时会在表达能力上有所妥协。
2. 丢弃/覆盖旧历史（SWA + Rolling Buffer Cache）：只保留固定窗口大小 $W$ 内的 KV，窗口外的直接覆写。这在局部滑动窗口内极其省显存，但如果是全局注意力场景，依然需要存全量历史的 KV。

MLA 走出了第三条路：不硬砍头数，而是做低秩联合压缩（Low-Rank Joint Compression）使用MLA不仅能够在每token存储kv cache元素上有所减少，还能有更强的表达能力

| 注意力机制 | 每个 Token 的 KV Cache 元素数 | 能力表现 |
| --- | --- | --- |
| Multi-Head Attention（MHA） | $2n_hd_hl$ | Strong |
| Grouped-Query Attention（GQA） | $2n_gd_hl$ | Moderate |
| Multi-Query Attention（MQA） | $2d_hl$ | Weak |
| MLA | $(d_c+d_h^R)l\approx\frac{9}{2}d_hl$ | Stronger |

其中 $n_h$ 是注意力头数，$d_h$ 是每头维度，$l$ 是层数，$n_g$ 是 GQA 的组数，$d_c$ 是 KV 压缩维度，$d_h^R$ 是解耦 Query 和 Key 的每头维度。DeepSeek-V2 中 $d_c=4d_h$、$d_h^R=d_h/2$，因此其 KV Cache 相当于只有 2.25 组的 GQA，但性能强于 MHA。

GQA 和 MQA 省显存的办法是把多个头的 K/V 硬合并成少数几组，导致不同注意力头被迫看相同的 K/V，表达能力受损；而 MLA 是先把当前词的信息浓缩进一个低维保险箱 $c_t^{KV}$ 存起来，要用的时候再由各个头各自解码还原出自己的 K 和 V，既省了显存，又保住了每个头的独立视角

## MLA 的核心机制

其核心机制为把 KV 压进潜在向量Latent Vector

可以把 MLA 想象成先压缩打包进保险箱，要用时再解压还原

### 低秩压缩（Down-Projection）

在存入 KV Cache 之前，MLA 不直接缓存各注意力头原本庞大的 Key 和 Value，而是通过一个降维投影矩阵，把当前 Token 的信息压缩成一个维度很小的共享潜在向量。推理时，显存里只需要存这个压缩后的潜在向量（有时 Query 侧也会做类似的低秩压缩以减少激活值开销）。

原文内容如下

$$
\mathbf{c}_t^{KV}=W^{DKV}\mathbf{h}_t \tag{9}
$$

$$
\mathbf{k}_t^C=W^{UK}\mathbf{c}_t^{KV} \tag{10}
$$

$$
\mathbf{v}_t^C=W^{UV}\mathbf{c}_t^{KV} \tag{11}
$$

输入 $\mathbf{h}_t \in \mathbb{R}^d$：第 $t$ 个 Token 进入注意力层的隐藏状态向量（在 DeepSeek-V2 中，$d=5120$）。

1. 公式 (9) 向下联合压缩（Down-Projection）：$\mathbf{c}_t^{KV}=W^{DKV}\mathbf{h}_t$

矩阵 $W^{DKV}$ 里的 D 代表 Down（降维），KV 代表它是同时为 Key 和 Value 服务的信息浓缩。

它把 5120 维的 $\mathbf{h}_t$ 压成只有 $d_c=512$ 维的潜在向量 $\mathbf{c}_t^{KV}$。

推理时，显存里只存这个 $\mathbf{c}_t^{KV}$！

2. 公式 (10) 和 (11) 向上还原（Up-Projection）：

$$
\mathbf{k}_t^C=W^{UK}\mathbf{c}_t^{KV},\qquad \mathbf{v}_t^C=W^{UV}\mathbf{c}_t^{KV}
$$

- 矩阵 $W^{UK},W^{UV}$ 里的 U 代表 Up（升维）。
- 上标 C 代表 Compressed（表示它们是从压缩潜在向量还原出来的“内容向量”）。
- 在 DeepSeek-V2 中，注意力头数 $n_h=128$，每头维度 $d_h=128$，所以还原后的多头总维度是 $n_h\times d_h=128\times128=16384$ 维！
- 对比一下：存的时候只存 512 维，算的时候能展开成 16384 维（整整 32 倍的压缩比）。

### 按需升维还原（Up-Projection）

当计算注意力需要用到各个头的 Key 和 Value 时，再通过对应的升维矩阵把潜在向量映射回各头的 K 和 V

为什么效果能打甚至超越 MHA？

因为降维和升维矩阵都是模型在训练过程中端到端学习出来的，它能把多头之间冗余或相关的信息浓缩进低维潜在空间里——相当于用更精炼的摘要代替了冗长的原始记录

### 矩阵吸收-Weight Absorption

模型训练好之后，所有的权重矩阵（$W^{UQ},W^{UK},W^{UV},W^O$）全都是固定不变的常数

假设没有位置编码，第 $i$ 个注意力头（$i=1,\dots,128$）在推理生成第 $t$ 个词时，要做的两件事：算注意力分数（用 K）和加权求和输出（用 V）。

1. Key 侧吸收：$W^{UK}$ 被吸收进 $W^{UQ}$

按论文定义，第 $i$ 个头的 Query 和历史第 $j$ 个词的 Key 都是从压缩向量升维还原出来的：

- 当前词的 Query：$\mathbf{q}_{t,i}^C=W_i^{UQ}\mathbf{c}_t^Q$（其中 $W_i^{UQ}$ 形状为 $128\times1536$）
- 历史词的 Key：$\mathbf{k}_{j,i}^C=W_i^{UK}\mathbf{c}_j^{KV}$（其中 $W_i^{UK}$ 形状为 $128\times512$，$\mathbf{c}_j^{KV}$ 存在缓存里）

现在我们要算它俩的点积得分 $(\mathbf{q}&#95;{t,i}^C)^\top\mathbf{k}&#95;{j,i}^C$：

$$
\begin{aligned}
\text{得分}_{t,j,i}
&=(\mathbf{q}_{t,i}^C)^\top\mathbf{k}_{j,i}^C \\
&=(W_i^{UQ}\mathbf{c}_t^Q)^\top(W_i^{UK}\mathbf{c}_j^{KV}) \\
&=(\mathbf{c}_t^Q)^\top\underbrace{\left[(W_i^{UQ})^\top W_i^{UK}\right]}_{\text{两个固定权重矩阵相乘！}}\mathbf{c}_j^{KV}
\end{aligned}
$$

看括号里的那一项：$(W_i^{UQ})^\top W_i^{UK}$

- 这两个矩阵在模型部署上线前就是完全固定的！
- 所以在推理引擎加载模型时，我们直接离线把它们乘好，合并成一个新的静态权重矩阵 $W_i^{Q\text{-abs}}$（形状为 $1536\times512$）。这就叫 $W^{UK}$ 被吸收进了 Query 侧权重里。
- 吸收后的效果：在线推理时，我们根本不需要把缓存里的 $\mathbf{c}&#95;j^{KV}$ 乘以 $W_i^{UK}$ 还原成 $\mathbf{k}&#95;{j,i}^C$，直接让 $\mathbf{c}_t^Q$ 穿过合并后的矩阵去和压缩缓存 $\mathbf{c}_j^{KV}$ 算内积就行了！

2. Value 侧吸收：$W^{UV}$ 被吸收进输出矩阵 $W^O$

同样的事也发生在 Value 侧！按论文公式，第 $i$ 个头的输出是所有历史词 Value 的加权和（设注意力权重为 $a_{t,j,i}$），最后再乘以输出投影矩阵 $W_i^O$（形状为 $5120\times128$）汇总：

$$
\begin{aligned}
\text{第 }i\text{ 个头的最终贡献}
&=W_i^O\mathbf{o}_{t,i} \\
&=W_i^O\left(\sum_{j=1}^t a_{t,j,i}\mathbf{v}_{j,i}^C\right) \\
&=W_i^O\left(\sum_{j=1}^t a_{t,j,i}\underbrace{W_i^{UV}\mathbf{c}_j^{KV}}_{\text{还原 }\mathbf{v}_{j,i}^C}\right)
\end{aligned}
$$

注意，$W_i^{UV}$（形状 $128\times512$）和 $W_i^O$ 都与历史位置 $j$ 无关，根据矩阵乘法分配律，我们可以把 $W_i^{UV}$ 直接提出来，和 $W_i^O$ 乘在一起：

$$
\text{第 }i\text{ 个头的最终贡献}=\underbrace{\left[W_i^O W_i^{UV}\right]}_{\text{离线合并成 }W_i^{O\text{-abs}}}\left(\sum_{j=1}^t a_{t,j,i}\mathbf{c}_j^{KV}\right)
$$

1. 在加载模型时，把 $W_i^O$（$5120\times128$）和 $W_i^{UV}$（$128\times512$）提前乘好，合并成一个静态矩阵 $W_i^{O\text{-abs}}$（$5120\times512$）。
2. 在线推理时，我们同样不需要把缓存里的 $\mathbf{c}&#95;j^{KV}$ 还原成 $\mathbf{v}&#95;{j,i}^C$！而是直接对显存里的 512 维 $\mathbf{c}_j^{KV}$ 做注意力加权求和，最后再统一乘一次合并后的 $W_i^{O\text{-abs}}$。

所以我们会发现，矩阵吸收是一个非常好的技术。但是当我们准备给 Query 和 Key 加上 RoPE 位置编码时就有问题：

RoPE 的数学本质是：第 $t$ 个词的 Query 要乘上位置 $t$ 的旋转矩阵 $R_t$，第 $j$ 个历史词的 Key 要乘上位置 $j$ 的旋转矩阵 $R_j$。由于旋转矩阵是正交矩阵（满足 $R_t^\top R_j=R_{j-t}$），原来的点积公式变成了：

$$
\text{加了 RoPE 的得分}_{t,j,i}=(\mathbf{c}_t^Q)^\top(W_i^{UQ})^\top\underbrace{R_{j-t}}_{\text{随历史位置 }j\text{ 变化的旋转矩阵}}W_i^{UK}\mathbf{c}_j^{KV}
$$

此时就不能把 $(W_i^{UQ})^\top$ 和 $W_i^{UK}$ 提前合并了。因为它俩中间插进了一个 $R_{j-t}$——这个矩阵对第 1 个词是 $R_{1-t}$，对第 2 个词是 $R_{2-t}$……每一个历史词都不一样，而且矩阵乘法不满足交换律（$R_{j-t}W_i^{UK}\neq W_i^{UK}R_{j-t}$），没法把 $R_{j-t}$ 挪开。

### 解耦 RoPE（Decoupled RoPE）

![论文原文：RoPE 与低秩 KV 压缩的兼容性问题](mla-rope-incompatibility.png)

DeepSeek的解决方案是把RoPE 和 $W^{UK}$分开

把每个头的 Query 和 Key 都切成两半拼在一起（`[ 内容段 ; 位置段 ]`）：

内容段（占大头，128 维/头，不加 RoPE）：

- 走低秩压缩路径 $\mathbf{c}_j^{KV}\to W_i^{UK}\mathbf{c}_j^{KV}$，完全不施加 RoPE。
- 因为没有 $R_{j-t}$ 捣乱，$W_i^{UK}$ 依然可以 100% 吸收进 Query 侧，继续享受“不解压直接算”的极致速度！

位置段（极小维度，仅 64 维，且 128 个头共用一个 $k_t^R$）：

- 不经过 $\mathbf{c}_j^{KV}$，也不需要任何升维矩阵 $W^{UK}$，直接用一个小投影矩阵算出 64 维的 $\mathbf{k}_t^R$ 并加上 RoPE，单独存进 KV Cache。
- 推理时，这 64 维直接拿来和位置 Query $\mathbf{q}_{t,i}^R$ 算点积，最后把内容得分 + 位置得分加起来送入 Softmax。

原文中对应公式如下

公式（14）：生成多头位置 Query $\mathbf{q}_{t,i}^R$

$$
[\mathbf{q}_{t,1}^R;\mathbf{q}_{t,2}^R;\dots;\mathbf{q}_{t,n_h}^R]=\mathbf{q}_t^R=\text{RoPE}(W^{QR}\mathbf{c}_t^Q) \tag{14}
$$

从 Query 压缩向量 $\mathbf{c}_t^Q$ 出发，专门投影出一条只负责携带位置信息的 Query 分支，并加上 RoPE 旋转位置编码。

维度变化：

输入 $\mathbf{c}_t^Q$：1536 维

投影矩阵 $W^{QR}\in\mathbb{R}^{(d_h^Rn_h)\times d_c'}$：形状为 $(64\times128)\times1536=8192\times1536$

乘完得到总向量 $\mathbf{q}&#95;t^R$：8192 维 $\xrightarrow{\text{加上位置 }t\text{ 的 RoPE}}$ 切成 128 个头，每个头分到一个 64 维的 $\mathbf{q}&#95;{t,i}^R$。

注意：每个头 $i$ 都有自己独立的 $\mathbf{q}_{t,i}^R$（所以带着下标 $i$）。

公式（15）：生成全局共享的位置 Key

$$
\mathbf{k}_t^R=\text{RoPE}(W^{KR}\mathbf{h}_t) \tag{15}
$$

专门投影出一条只负责携带位置信息的 Key 分支，并加上 RoPE。

公式（16）和（17）：把“内容”和“位置”拼成完整的 Q 和 K

$$
\mathbf{q}_{t,i}=[\mathbf{q}_{t,i}^C;\mathbf{q}_{t,i}^R] \tag{16}
$$

$$
\mathbf{k}_{t,i}=[\mathbf{k}_{t,i}^C;\mathbf{k}_t^R] \tag{17}
$$

公式（18）：注意力打分与加权求和

$$
\mathbf{o}_{t,i}=\sum_{j=1}^t\text{Softmax}_j\left(\frac{\mathbf{q}_{t,i}^\top\mathbf{k}_{j,i}}{\sqrt{d_h+d_h^R}}\right)\mathbf{v}_{j,i}^C \tag{18}
$$

这里有三个值得留意的细节：

1. 分子 $\mathbf{q}&#95;{t,i}^\top\mathbf{k}&#95;{j,i}$ 自动拆成两项相加：

因为 $\mathbf{q}&#95;{t,i}$ 和 $\mathbf{k}&#95;{j,i}$ 都是两段拼接的，所以两个 192 维向量的内积，等价于“前 128 维内积 + 后 64 维内积”：

$$
\mathbf{q}_{t,i}^\top\mathbf{k}_{j,i}=\underbrace{(\mathbf{q}_{t,i}^C)^\top\mathbf{k}_{j,i}^C}_{\text{内容相似度（推理时走矩阵吸收）}}+\underbrace{(\mathbf{q}_{t,i}^R)^\top\mathbf{k}_j^R}_{\text{相对位置相似度（携带 RoPE）}}
$$

2. 分母缩放因子为什么是 $\sqrt{d_h+d_h^R}$？

标准注意力除以 $\sqrt{d_k}$，而这里拼接后的 Query 和 Key 维度变成了 $d_h+d_h^R=128+64=192$，所以缩放因子相应变成 $\sqrt{192}$。

3. 为什么后面的 Value 只有 $\mathbf{v}_{j,i}^C$，没有 $\mathbf{v}^R$？

因为位置信息只需要在“计算注意力权重（Q 和 K 匹配）”时起作用，一旦注意力权重（Softmax 概率）算出来了，加权汇总语义内容时只需要纯粹的内容向量 $\mathbf{v}_{j,i}^C$（维度保持 $d_h=128$ 维），不需要再拼位置段

公式（19）：多头合并与输出投影

$$
\mathbf{u}_t=W^O[\mathbf{o}_{t,1};\mathbf{o}_{t,2};\dots;\mathbf{o}_{t,n_h}] \tag{19}
$$

- 这一步和标准多头注意力（MHA）完全一模一样。
- 把 128 个头的输出 $\mathbf{o}_{t,i}$（每个 128 维）拼接成一个 $128\times128=16384$ 维的长向量。
- 乘以输出投影矩阵 $W^O\in\mathbb{R}^{5120\times16384}$，投影回原始隐藏层维度 $d=5120$ 维，得到这一层注意力模块的最终输出 $\mathbf{u}_t$。

参考视频

[https://www.youtube.com/watch?v=9y-0rpEnPrg](https://www.youtube.com/watch?v=9y-0rpEnPrg)
