---
title: "YOCO"
date: 2026-11-30
lastmod: 2026-11-30
draft: false
description: "精读 YOCO：通过 Decoder-Decoder 架构、跨层共享全局 KV Cache 与无损 Prefill 早退，降低长上下文推理的显存占用和首字延迟。"
summary: "精读 YOCO：通过 Decoder-Decoder 架构、跨层共享全局 KV Cache 与无损 Prefill 早退，降低长上下文推理的显存占用和首字延迟。"
tags: ["论文研读", "YOCO", "KV Cache", "Gated Retention", "Sliding-Window Attention"]
categories: ["论文研读"]
aliases: ["/ai-fundamentals/yoco/"]
series: ["论文研读"]
paperStatus: "已读"
paperDomain: "长上下文推理"
paperVenue: "arXiv"
paperUrl: "https://arxiv.org/abs/2405.05254"
authors: ["Yutao Sun", "Li Dong", "Yi Zhu", "Shaohan Huang", "Wenhui Wang", "Shuming Ma", "Quanlu Zhang", "Jianyong Wang", "Furu Wei"]
math: true
imageLoading: eager
ShowToc: true
TocOpen: true
---

[https://arxiv.org/abs/2405.05254](https://arxiv.org/abs/2405.05254)

YOCO = You Only Cache Once，是一种 decoder-decoder架构，核心目标是解决标准 Transformer 中 KV Cache 随层数和上下文长度线性膨胀、显存占用大、prefill 慢的问题。

由 微软研究院 + 清华 在202405 提出

尽管这是一篇24年的方法文章，但是到2026年，YOCO 的核心思想（双解码器 / 跨层 KV Cache 共享 + Prefill 早退）不仅没有过时，反而在 2025–2026 年迎来了大规模落地

| 模型 | 架构 / 变体名称 | 与 YOCO 的关系及核心改进 | 主要场景 |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash (2026.09) | CED (Causal Encoder-Decoder) | YOCO 的直接演进版。将 40 层拆分为 20 层 Causal Encoder + 20 层 Decoder，Decoder 的全局 KV Cache 直接由 Encoder 顶层投影生成，配合非对称 MoE（输入激活 8B / 输出激活16B），将 KV Cache 的 HBM 占用砍至约 1/4、SSD 存储砍至约 1/8。 | 1M 长上下文、多模态、长程Agent 任务 |
| Microsoft Phi-4-mini-flash-reasoning (2025.07) | SambaY (Decoder-Hybrid-Decoder) | 微软自家团队在 YOCO + Samba 基础上的升级版。Self-Decoder 融合了 SSM 与注意力机制，Cross-Decoder 引入GMU（门控记忆单元） 与跨层共享机制，在长推理链下实现极高吞吐。 | 3.8B 轻量级端侧数学与逻辑推理 |
| Google Gemma 3n / Gemma 4 (E2B, E4B) (2025–2026) | 跨层 KV 共享 (KV Cache Sharing) | 在模型的上层采用了类似 YOCO 的跨层 KV 共享机制，大幅压缩端侧内存占用并加速 Prefill。 | 手机、笔记本等端侧部署 |
| Apple Foundation Models (AFM) (2025) | 两段式KV Cache Sharing | 将 3B 端侧模型按 62.5% / 37.5% 划分为两个块，上层（第二块）不存独立缓存（cache-free），直接复用前一块生成的KV 状态，思路与 YOCO 高度一致。 | Apple Intelligence 端侧推理 |
| 腾讯Hunyuan-Large & Character.AI | 跨层共享(偏 CLA 路线) | 属于 YOCO 的同宗兄弟路线（Cross-Layer Attention），按相邻层分组共享 KV Cache，而非全局只存一份。 | 高并发在线对话与大模型推理 |

本文将和读者一起重新精读一遍YOCO的论文

## 概览

传统的 Decoder-only Transformer（如 Llama、GPT）每一层都要做自注意力，因此每一层都必须单独存一份 KV Cache。例如把一个 token送进一个 80 层的大模型里

Token 进 第 1 层 → 算出 $(K^1, V^1)$→ 存进显存（第 1 次）

进 第 2 层 → 特征变了，权重矩阵 $W_K^2, W_V^2$也变了 → 算出全新的 $(K^2, V^2)$ → 存进显存（第 2 次）

所以对于普通 Transformer 来说，每输入 1 个 token，整个模型就要为它存 $L$ 份完全不同的 KV Cache（80 层就缓存 80 次）

YOCO针对这点做出了突破。同一个词，全局 KV 只缓存 1 次。同样是80层的模型，

在 YOCO 里：

第 1～40 层（Self-Decoder）：不存随序列增长的全局 KV Cache（只更新一个固定大小的压缩状态矩阵，或固定长度的局部小窗口）。

第 40 层结束时：统一生成一份全局 $(\hat{K}, \hat{V})$→ 存进显存（全模型唯一这 1 次）。

第 41～80 层（Cross-Decoder）：这 40 层不再生成、也不再保存任何新的 KV Cache，每一层都直接去读第 40 层存好的那同一份 $(\hat{K}, \hat{V})$

对外来看，它依然是一个标准的自回归语言模型，但内部彻底改变了缓存的产生和消费方式。

这样的设计带来了两个收益

- 显存大幅下降，且不丢全局视野：全局 KV Cache 从每层一份变成全局只存一份，显存占用断崖式下跌；但因为上半段每一层都能通过 Cross-Attention 看到完整的全局 KV，模型并没有牺牲长距离全局注意力的能力。
- 无损的 Prefill 早退：这是非常亮眼的一个工程特性。在 Prefill阶段，传统模型必须让所有输入 token 走完整个网络，否则后面层没有 KV Cache(因为prefill的 kv ca che 要经过80层计算才能最终输出)。而在 YOCO 中，既然只有 Self-Decoder 负责生成全局 KV，那么绝大多数输入 token 跑到一半就可以直接退出计算，完全不需要经过 Cross-Decoder——而且这不会改变最终的输出结果（数学上等价，属于无损加速），从而大幅降低首字延迟（TTFT）

接下来我们通过通读文章来进一步学习和理解这两个收益是怎么来的

## 模型结构

![YOCO 的 Self-Decoder 与 Cross-Decoder 架构概览](yoco-architecture.png)

假设模型总共有 $L$ 层，YOCO 把它均匀切成两半：

前 $L/2$层：Self-Decoder，输入是词嵌入 $X^0$，输出中间表示 $X^{L/2}$

后 $L/2$层：Cross-Decoder，输入也是 $X^{L/2}$，但同时接收一份由 $X^{L/2}$生成的全局 KV Cache（$\hat{K}, \hat{V}$），

最终输出 $X^L$用于预测下一个 token。

在基础组件上，两层都沿用了现代 LLM 的标配：Pre-RMSNorm、SwiGLU 和 GQA，唯一本质的区别就在于注意力模块。

### Self-Decoder 层

Self-Decoder：显存必须是 $O(1)$ 的高效编码器 其每一层公式如下

$$
Y^l = \text{ESA}(\text{LN}(X^l)) + X^l
$$

$$
X^{l+1} = \text{SwiGLU}(\text{LN}(Y^l)) + Y^l
$$

这是一个标准的Llama风格的Transformer单层结构。唯一替换的就是把标准注意力替换成了ESA 是很好理解的，下面进行逐个元素的解释

对于

$$
Y^l = \text{ESA}(\text{LN}(X^l)) + X^l
$$

我们挨个解释是什么意思

假设当前输入第l层的token的特征矩阵是 $X^l$

$\text{LN}(X^l)$ 是在把数据做一次归一化， ESA() 代表Efficient Self-Attention， 这个位置可以是任意的满足单向因果且占O(1) 显存的注意力模块。 都可以拿过来用。

满足的这两个条件也不难理解：

（1）单向因果：保证整个模型对外依然是自回归的。

（2）推理显存复杂度为 $O(1)$（与序列长度 $N$无关），这是 YOCO 能“省显存”的前提。如果 Self-Decoder 内部用标准注意力，那前 $L/2$层照样要存 $O(LN)$的 KV Cache，YOCO 就失去意义了

那么什么样的模块满足 $O(1)$ 显存？

（1） 滑动窗口注意力（SWA）：每层只缓存固定窗口大小 $C$内的 KV（比如用环形缓冲 Rolling Buffer），序列再长，每层缓存也不超过 $C$

（2）线性注意力 / 状态空间类：把历史信息压缩进一个固定大小的隐藏状态矩阵里，显存同样是常数。

最后$+ X^l$ 就是（残差连接）

对于

$$
X^{l+1} = \text{SwiGLU}(\text{LN}(Y^l)) + Y^l
$$

就是一个前馈神经网络

这个神经网络的输入就是刚才的注意力层的输出，$Y^l$

$\text{LN}(Y^l)$ 还在做一层归一化

$\text{SwiGLU}(\cdot)$ 是现代LLM (LLama Qwen DeepSeek)标准的门控FFN

$$
\text{SwiGLU}(X) = (\text{swish}(XW_G) \odot XW_1)W_2
$$

门控分支 $\text{swish}(XW_G)$把输入线性变换后过一个 $\text{swish}$激活函数，算出每个维度的“开合程度”（权重开关）。

内容分支 $XW_1$：把输入投影到高维特征空间。

逐元素相乘 $\odot$：用门控开关去过滤内容（重要的特征放行，不重要的压低）

输出投影 $W_2$：再把维度映射回原来的 $d_{\text{model}}$

$+ Y^l$:残差连接

### Cross-Decoder层

离开 Self-Decoder 拿到 $X^{L/2}$ 后，先做一次线性投影，生成全模型唯一的一份全局 KV Cache

$$
\hat{K} = \text{LN}(X^{L/2})W_K, \qquad \hat{V} = \text{LN}(X^{L/2})W_V
$$

这里所谓的投影也只不过是去乘Wk和Wv,没有什么复杂的。

接下来，后 $L/2$ 层的 Cross-Decoder 每一层都按下面公式 计算：

$$
\hat{Q}^l = \text{LN}(X^l)W_Q^l
$$

$$
Y^l = \text{Attention}(\hat{Q}^l, \hat{K}, \hat{V}) + X^l
$$

$$
X^{l+1} = \text{SwiGLU}(\text{LN}(Y^l)) + Y^l
$$

这里的Xl在后 40 层里，每一层算完的结果就是以隐藏特征的形式一路垂直往上传递给下一层，用完即弃，不再存进 KV Cache。Xl乘Wq得到 QKV中的Q

$Y^l = \text{Attention}(\hat{Q}^l, \hat{K}, \hat{V}) + X^l$ 是在用本层的Q 去查全局的KV

$X^{l+1} = \text{SwiGLU}(\text{LN}(Y^l)) + Y^l$ h和self decode 一模一样，就是让每个 token 独立做非线性变换，提炼特征送给下一层

### 推理阶段的两大红利

#### 显存大幅下降

| 模型架构 | KV Cache Memory |
| --- | --- |
| Transformer | $O(LND)$ |
| YOCO | $O((N+L)D)$ |

Table 1: Inference memory complexity of KV caches. $N, L, D$ are the sequence length, number of layers, and hidden dimension.

假设序列长度是 $N$，模型总层数是 $L$，隐藏层维度是 $D$：

标准 Transformer：每一层都要存一份完整的 KV Cache，总显存复杂度是 $O(LND)$

这里我们解释一下 $O(LND)$是怎么来的。

单个 token 在单层的开销是$2D$ 因为 一个 token 经过线性投影后，会算出一个 Key 向量（长度 $D$）和一个 Value 向量（长度 $D$）。 所以 1 个 token 在 1 层里占 $2 \times D$

整条序列在单层的开销：$2 \times N \times D$ 因为 上下文长度是 $N$个 token，这一层需要把所有历史 token 的 $K$和 $V$都留着，供新 token 做注意力查询。所以 1 层总共要存 $2 \times N \times D$个。

整个模型所有层的开销：$2 \times L \times N \times D$

标准 Transformer 共有 $L$层，每一层都有自己独立的特征空间和投影矩阵 $W_K^l, W_V^l$。第 1 层算出来的 $K, V$和第 2 层完全不同，没法共用，因此每一层都必须各自存一份完整的缓存。乘以层数 $L$ 总元素个数就是：

$$
2 \times L \times N \times D
$$

去掉系数2, 总显存复杂度是 $O(LND)$s

YOCO：缓存拆成了两部分：

（1）Self-Decoder 部分：前 $L/2$层用的是上面说的 ESA（比如滑动窗口或线性注意力），每层只占常数级缓存 $C$，加起来是 $O(CLD)$。

(2)Cross-Decoder 部分：后 $L/2$层全部共用同一份全局 $\hat{K}, \hat{V}$，只占 $O(ND)$。

把这两部分加在一起，YOCO 的总缓存复杂度是 $O((N + CL)D)$。

在长上下文场景下，序列长度 $N$ 远远大于常数 $CL$，前一项完全主导，所以总显存就近似等于 $O(ND)$——对比标准 Transformer 的 $O(LND)$，相当于直接把层数因子 $L$ 省掉了，显存大约降了 $L$ 倍。

这也直接带来了夸张的工程数字：

- 对于 65B 模型（80 层），KV Cache 显存直接减少了约 80 倍。
- 哪怕是 3B 小模型，在 32K 长度下整体推理显存能省一半，在 1M 长度下能省 9 倍以上

#### 无损的 Prefill 早退

Cross-Decoder 的公式为 $Y^l = \text{Attention}(\hat{Q}^l, \hat{K}, \hat{V}) + X^l$

在 Cross-Decoder 里，不同 token 之间不互相通信。第 $t$ 个 token 在后半段每一层算注意力时，只用到它自己的 $\hat{Q}^l_t$ 和全局共享的 $\hat{K}, \hat{V}$，完全不会去读前面 token（$x_1 \dots x_{t-1}$）在 Cross-Decoder 里的任何隐藏状态

![YOCO 的 Prefilling 与 Generation 推理流程](yoco-inference.png)

假设用户输入了一段长度为 $N$ 的 Prompt，模型需要预测第一个输出词。对于前面那 $N-1$个输入 token，只要跑完 Self-Decoder，把它们的 $\hat{K}, \hat{V}$算出来存好，它们的任务就已经结束了。哪怕强行让它们继续跑完 Cross-Decoder，算出来的结果后面也绝对不会有人用到

真正需要走完 Cross-Decoder 去“查表预测”的，只有最后一个 token $x_N$以及之后新生成的每一个 token）

所以，前面 $N-1$ 个 token 在离开 Self-Decoder 后直接早退，在数学上是 100% 等价、完全无损的。

## ESA 具体实现

### 方案1-Gated Retention

这是微软在自家前作 RetNet（Retention） 基础上做的关键升级

原版 RetNet 的痛点：用了一个固定不变的标量衰减系数 $\gamma$来遗忘历史信息——不管当前读到的是废话还是关键线索，遗忘速度一视同仁。

Gated Retention 的改进：把 $\gamma$改成了数据相关的动态门控（data-dependent gating），让模型根据当前 token 的内容自己决定“忘多少、记多少”（和 Mamba / GLA 的核心直觉一致）。

和 RetNet 一样，gRet 最大的魅力在于同一个数学公式，有三种完全等价的计算形态，分别吃透训练、解码和长序列三种场景

并行形态（Parallel Representation）—— 适合常规训练

$$
Q = (XW_Q) \odot \Theta, \qquad K = (XW_K) \odot \bar{\Theta}, \qquad V = XW_V, \qquad \Theta_n = e^{in\theta}
$$

$$
\gamma = \text{sigmoid}(XW_\gamma)^{1/\tau}
$$

$$
D_{nm} =
\begin{cases}
\prod_{i=m+1}^{n} \gamma_i, & n \ge m \\
0, & n \lt m
\end{cases}
$$

$$
\text{gRet}(X) = (QK^\top \odot D)V
$$

逐项拆解这几个符号：

$\Theta, \bar{\Theta}$：复数形式的位置编码（本质上就是 RoPE 旋转位置编码），让 $QK^\top$天然带有相对位置信息。

$\gamma = \text{sigmoid}(XW_\gamma)^{1/\tau}$：这就是动态遗忘门。通过线性投影 、$XW_\gamma$算出每个 token 对应的标量门控，过 sigmoid 压到 $(0,1)$之间

衰减掩码矩阵 $D_{nm}$：同时干了两件事$n \lt m$时为 $0$，充当因果掩码；$n \ge m$时等于 $\prod_{i=m+1}^{n} \gamma_i$，表示从第 $m$个 token 走到第 $n$个 token，中间经历的所有遗忘门的连乘积。

$(QK^\top \odot D)V$：把标准注意力的 $\text{softmax}$扔掉了，直接用 $D$做加权。

循环形态（Recurrent Representation）—— 适合推理

把上面的并行公式展开写成递推形式，就变成了 RNN 风格

$$
S_n = \gamma_n S_{n-1} + K_n^\top V_n
$$

$$
\text{gRet}(X_n) = Q_n S_n
$$

这就是 Self-Decoder 显存只需要 $O(1)$ 的根本原因

模型不再保存历史所有 token 的 $K, V$列表，而是只维护一个固定大小的状态矩阵

$$
S_n \in \mathbb{R}^{d_k \times d_v}
$$

每来一个新 token $n$：先把旧记忆 $S_{n-1}$乘上当前遗忘门 $\gamma_n$，再加上新信息 $K_n^\top V_n$，最后用 $Q_n$乘以 $S_n$取出结果。无论上下文是 4K 还是 1M，这个矩阵 $S_n$的大小纹丝不动。

分块循环形态（Chunkwise Recurrent Representation）—— 适合长序列训练与长 Prefill

并行形态虽然能吃满 GPU 算力，但计算量是 $O(N^2)$；循环形态虽然计算量是 $O(N)$，但必须一个字一个字串行算，GPU 利用率极低。

分块循环把两者揉在了一起：把长度为 $N$ 的序列切成若干个长度为 $B$ 的小块（Chunk）：

- 块内（Intra-chunk）：用并行形态，直接矩阵乘法拉满 GPU Tensor Core。
- 块间（Inter-chunk）：只把上一块末尾攒下来的状态矩阵

$$
R_{i-1}
$$

传给下一块，用循环形态做状态交接。

这样一来，训练和超长 Prefill 时，既拿到了线性复杂度 $O(N)$，又保留了极高的硬件并行效率。

### 方案2-Sliding-Window Attention

[通过 Mistral 7B 了解SWA](/ai-fundamentals/mistral-sliding-window-attention/)

| 对比维度 | Gated Retention (gRet) | Sliding-Window Attention (SWA) |
| --- | --- | --- |
| 底层机制 | 无 softmax 的线性注意力 + 动态遗忘门 | 标准 softmax 注意力 + 固定窗口掩码 C |
| 推理缓存形态 | 固定大小的递归状态矩阵 S_n | 长度为 C的局部 KV 窗口 |
| Self-Decoder 视野 | 理论上能保留衰减后的全局历史压缩信息 | 严格局限于窗口 C |
| 工程与生态 | 需写专用分块循环算子 | 直接复用成熟的 FlashAttention，上手最简单 |
| 论文中的地位 | 主力方案（YOCO 默认采用，3B/1M 实验均基于此） | 备选/对照方案（验证 YOCO 架构本身对ESA 的通用性） |

## YOCO 的核心贡献总结

### 贡献一：把 KV Cache 的共享从“层内”扩展到“层间”

GQA、MQA 主要减少同一层不同注意力头之间的 KV 重复。

YOCO 则让后半段的多个网络层共享同一份全局 KV。

两者解决的是不同维度的冗余，而且可以组合使用——论文中的 YOCO 就同时采用了 GQA。

### 贡献二：利用新的计算依赖，实现无损的 Prefill 早退

全局 KV 在 Self-Decoder 末尾就准备好了，后半段不再逐层构建自己的历史缓存。

因此，Prompt 中不需要产生输出的位置，不必跑完整个网络。

这不仅节省显存，也显著缩短长 Prompt 的处理时间。

### 贡献三：给出可扩展的实现与长上下文验证

论文还提供了：

- Gated Retention 这一 Self-Decoder 方案；
- 滑动窗口注意力这一替代方案；
- 面向长序列训练的 Chunk Parallelism；
- 从 160M 到 13B 的缩放实验；
- 最长 1M token 的长上下文实验。

所以 YOCO 不只是一个“共享缓存”的点子，而是一套经过训练和系统实验验证的架构方案。

## 实验效果

论文在 H100 80GB GPU 上，将使用 Gated Retention 的 YOCO 与采用 GQA、Flash-Decoding 和 kernel fusion 的 Transformer 进行了比较。

几个代表性结果是：

- 显存：3B 模型、1M token 上下文时，YOCO 的整体推理显存为 12.4 GB，Transformer 约为其 9.4 倍。
- Prefill：512K token 输入时，Transformer 约需 180 秒，YOCO 少于 6 秒。
- 吞吐量：512K token 查询下，Transformer 为 4.5 token/s，YOCO 为 43.1 token/s，约为 9.6 倍。
- 长文检索：YOCO-3B-1M 在论文的 1M token 大海捞针测试中取得了接近完美的准确率。

![YOCO 的实验效果](yoco-experiments.png)

## PD分离与YOCO

最后，我想讲讲PD分离与YOCO。把 YOCO 放进 PD 分离的推理架构里看，会发现它俩简直是天作之合。

我们可以从 4 个系统工程维度，把 YOCO 对 PD 分离的影响拆透

### （1）P → D 跨机传输量暴降 $L$ 倍 {#1p--d-跨机传输量暴降-l-倍}

传统 Transformer：传输量是 $O(LND)$

YOCO：P 节点只需要传两样东西给 D 节点：

一份全局 KV Cache（$\hat{K}, \hat{V}$）：大小 $O(ND)$

Self-Decoder 的最终状态（gRet 的递归状态矩阵 $S_n$或 SWA 的最后 $C$个 token 窗口）：大小 $O(CLD)$，在长上下文下微乎其微。

P → D 的网络传输量直接砍掉约 $L$ 倍（80 层模型就是省了接近 80 倍带宽）。长上下文场景下，KV 迁移几乎变成瞬移，甚至对集群网络带宽的苛刻要求都会大幅降低

### （2）解锁非对称权重部署，P 节点只需加载半个模型

传统 PD 分离里，P 节点和 D 节点都必须加载完整的 $L$ 层模型权重。但在 YOCO 里，我们可以把首字生成的切分点往前移一步

P 节点（Prefill 池）：只加载前 $L/2$层的 Self-Decoder 权重（外加生成 $\hat{K}, \hat{V}$的 $W_K, W_V$）。
收到长度为 $N$的 Prompt 后，P 节点把所有 $N$个 token 跑完 Self-Decoder，得到全局 $(\hat{K}, \hat{V})$、Self-Decoder 末尾状态，以及最后一个 token 的中间特征 $X^{L/2}_N$

然后打包发给 D 节点。

D 节点（Decode 池）：加载完整的 $L$层权重（Self-Decoder + Cross-Decoder）。
收到 P 节点发来的数据包后，D 节点直接把 $X^{L/2}_N$送进 Cross-Decoder 跑一遍，吐出第一个回复词 $x_{N+1}$；之后每生成一个新词，都在 D 节点完整走一遍 Self-Decoder（更新状态、往全局 KV 里追加 1 个 token）和 Cross-Decoder。

P 节点显存占用直接减半（模型权重砍半 + 不存全层 KV），原本需要 8 卡 TP（张量并行）才能放下的 70B/65B 模型，在 P 节点上 4 卡就能跑，直接减少跨卡 All-Reduce 通信开销。

### （3）P/D 机器配比重构 + Prefix Caching 成本骤降

P 集群规模大幅缩水：因为 P 节点只跑一半层数，且复杂度从 $O(LN^2D)$降到线性 $O(LND)$，处理长文本 Prompt 的速度提速几十倍。整个在线推理集群里，原本为了扛住长文 TTFT 而堆出来的大量 P 节点可以大幅裁减，把算力预算更多倾斜给 D 节点。

### （4）D 节点上的新挑战

在 PD 分离的 D 节点上，YOCO 有两个非常现实的工程痛点：

- Decode 阶段是典型的 Memory-Bandwidth Bound 在 D 节点生成 1 个新 token 时，后 $L/2$层的 Cross-Decoder 每一层依然要把那份全局 KV Cache 从 HBM 里完整读一遍
- D 节点的推理引擎改造更复杂（双轨状态管理） 标准 Transformer 只需要一套 PagedAttention 来管所有层的 KV Block。 YOCO 的 D 节点必须同时维护两套生命周期完全不同的状态池：一套用 PagedAttention 管随长度增长的全局 $(\hat{K}, \hat{V})$，另一套管 Self-Decoder 的固定大小状态（gRet 的递归矩阵 $S_n$或 SWA 的环形缓冲）。在做连续批处理（Continuous Batching）、请求抢占（Preemption）或 Prefix Cache 复用时，不仅要复用全局 KV，还必须精确对齐并保存前缀边界处的 Self-Decoder 状态，工程实现复杂度高于纯 Transformer。
