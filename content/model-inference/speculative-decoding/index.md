---
title: "从零理解 Speculative Decoding：原理、拒绝采样与技术演进"
date: 2026-08-31
lastmod: 2026-12-24T02:08:05+08:00
draft: false
description: "草稿被拒绝后，为什么直接让大模型重采会把 40% 变成 52%？从两个 token 的例子推导残差分布，再看 vLLM 的实现和加速条件。"
summary: "投机解码时，目标模型选 A 的概率是 40%。让小模型先猜，被拒绝时再问大模型，A 却占到了 52%。多出的 12 个百分点从哪来？"
tags: ["模型推理", "LLM Inference", "Speculative Decoding", "投机解码", "拒绝采样"]
categories: ["模型推理"]
math: true
ShowToc: true
TocOpen: true
---

假设词表里只有 A 和 B。小模型很喜欢 A，十次里大约猜七次。大模型只想给 A 留四成概率。

我们可以拒绝一部分 A，把七成降到四成。接下来有个很容易写错的步骤。**既然已经拒绝了小模型的猜测，重新问一次大模型，总该是对的吧？**

按这个办法，A 最后会占到 **52%**。我们把每一份概率都算出来，看看多出的 12 个百分点是哪一步加上去的。

## 为什么大模型每生成一个词都要等一次？ {#问题背景-模型decode为什么慢}

输入“中国的首都是”，假设模型先输出“北京”，再输出句号。第二步要用到“北京”这个结果。普通自回归解码每推进一个 token，都得等上一步选出具体的 token。

### 小批量解码时，时间花在哪？ {#自回归式推理与memory-bound的关系}

![GPU 从显存读取权重、激活和 KV Cache](memory-bound.png)

如果一个批次里只有一个请求，模型每层的权重读进来，只用来算这一个位置。对于大到放不进片上缓存的模型，反复搬运权重就可能占掉很多时间。上下文变长后，读取 [KV Cache](/ai-fundamentals/multi-head-latent-attention/) 的代价也会增加。

一次读进来的权重，能不能顺手算几个位置？麻烦在于，后面几个位置的输入还没生成。

## 先写一段草稿，再一次验证 {#speculative-decoding-核心理念}

[Leviathan 等人在 ICML 2023 发表的论文](https://proceedings.mlr.press/v202/leviathan23a.html)给出了一个做法。让便宜的草稿模型（Draft）连续猜几个 token，再把这段猜测交给目标模型（Target）做一次并行验证。

![草稿模型依次生成 Several、famous、songs、are，目标模型并行计算各个前缀之后的分布](draft-and-verification.jpg)

借用图里的句子。草稿写下 `Several famous songs are`。此时每个位置所需的前缀都齐了，目标模型可以在一次前向中算出多个条件分布。第一个位置只看起始符，第四个位置能看到 `Several famous songs`。因果掩码保证它看不到要验证的 `are`。

**模型可以并行算分布，我们仍要按顺序决定保留哪段前缀。**

- 如果前三个词都通过，第四个词被拒绝，我们保留 `Several famous songs`，再补一个词。后面依赖 `are` 算出来的分布就不能接着用了。
- 如果四个词全通过，还可以利用完整草稿之后的分布，多采一个词。图中给出的例子是 `composed`。

这两种情况都能让序列再往前走一步，采样时用的分布却不同。下面只讨论随机采样，先忽略结束符和长度上限。

![原论文的多轮解码示例，绿色表示接受的草稿，红色表示舍弃的部分，蓝色表示另行采样的词](speculative-sampling-example.png)

## 拒绝以后，应该从哪里采样？ {#关于拒绝采样}

### 先分清两个概率 {#如何判断草稿模型的token是否应该被目标模型接受}

固定同一个前缀，用 $p$ 表示目标分布，用 $q$ 表示实际生成草稿的分布。两者都定义在同一套 token 上。若采样时调整了温度或截断了候选集合，就要用调整后的概率。

草稿已经提出 $x$，我们以如下概率接受它。

$$
\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
$$

这里的 $\alpha(x)$ 是**已经拿到这个提议后**的接受概率。要算一次尝试中“提出 $x$ 且接受了它”的概率，还得乘上草稿提出它的概率 $q(x)$。如果 $q(x)=0$，这个提议根本不会出现，也就不需要做除法。

### 回到 A 和 B {#拒绝采样示例}

固定前缀，想象我们把同一个位置独立试验一百次。表里是理论期望，实际采样次数会波动。

| 事件 | A | B |
| --- | ---: | ---: |
| 草稿提出 | 70 | 30 |
| 目标需要 | 40 | 60 |
| 直接接受 | 40 | 30 |
| 还需补足 | 0 | 30 |

#### 直接接受的 70 次 {#接受draft-token的场景}

草稿提出 A 时，接受概率是 $40/70=4/7$。七十次里平均留下四十次。草稿提出 B 时，$60/30=2$，接受概率最多是 1，所以三十次全都留下。

到这一步，A 的四十次已经够了。B 还缺三十次。

#### 被拒绝的 30 次 {#拒绝draft-token的场景}

三十次拒绝，正好对应 B 缺的三十次。**这个例子里，每次拒绝后都应该补 B。** 词表再大一些，可能有好几个 token 没分够。把每个 token 还缺的部分列出来，再按比例分配，这就是残差采样。

#### 为什么重新问大模型会得到 52%？ {#反例-发生拒绝时直接用目标模型概率分布采样}

保持刚才的接受规则，只把补采步骤换成从 $p$ 重采。三十次机会里，大模型又会给 A 分到 $30\times 0.4=12$ 次，给 B 分到十八次。

$$
\begin{aligned}
P(A)&=0.40+0.12=0.52\\
P(B)&=0.30+0.18=0.48
\end{aligned}
$$

把草稿提出 A 的概率再调低到 20% 试试。这次缺的是 A。按原分布重采只能把 A 补到 28%，方向反了，问题还在。

{{< worked-example "sampling" >}}

#### 推广到整个词表 {#拒绝采样概率合理性证明}

对任意一个 token $x$，直接接受的概率记为 $a(x)$，目标还缺的概率记为 $r(x)$。只要 $q(x)>0$，就能把 $a(x)$ 写成草稿提出概率乘以条件接受概率。

$$
a(x)=q(x)\,\alpha(x)
$$

代入接受规则，得到下面两个式子。它们在 $q(x)=0$ 时也成立。

$$
\begin{aligned}
a(x)&=\min(p(x),q(x))\\
r(x)&=p(x)-a(x)
\end{aligned}
$$

所有直接接受的概率相加，得到总接受率 $\beta$。把缺口相加，恰好等于总拒绝率。

$$
\begin{aligned}
\beta&=\sum_x a(x)\\
\sum_x r(x)&=1-\beta
\end{aligned}
$$

只要 $\beta<1$，把每个缺口除以总拒绝率，就得到拒绝后的条件分布。

$$
p_{\mathrm{residual}}(x)=\frac{r(x)}{1-\beta}
$$

乘回发生拒绝的概率 $1-\beta$，第二条路径恰好贡献 $r(x)$。记最后输出的 token 为 $Y$，把两条路径相加。

$$
\begin{aligned}
P(Y=x)&=a(x)+r(x)\\
&=p(x)
\end{aligned}
$$

如果 $\beta=1$，每个提议都会通过，根本不需要归一化残差。所有草稿都通过后，**下一个位置**还没做过接受判断，可以直接从那个位置的目标分布采样。

每次都在已经确认的前缀下得到正确的条件分布，依次相乘，整段序列的分布也就保持不变。两次随机运行仍可能生成不同的句子。完整推导见[原论文附录 A.1](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf#page=11)。

#### 在 vLLM 里找到这两条路径 {#vllm中拒绝采样源码}

看源码时可以从一次[采样调用](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/vllm/v1/sample/rejection_sampler.py#L135-L184)读起。这里固定在 vLLM 的 `53f6dd5` 版本，方便和截图对照。

![vLLM 将草稿概率、目标 logits 和 bonus_token_ids 传入 rejection_sample](rejection-sampling-call.png)

注意 `bonus_token_ids`。它留给草稿全通过的请求。若某个位置被拒绝，[验证内核](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/vllm/v1/sample/rejection_sampler.py#L816-L845)会在那个位置使用 `recovered_token_ids`。

![vLLM 对目标概率和草稿概率的差取正部，为拒绝位置准备补采结果](residual-code.png)

[计算补采权重的代码](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/vllm/v1/sample/rejection_sampler.py#L915-L942)里能看到 `max(p - q, 0)`，正好等于上面的 $r(x)$。内核可以提前算好补采候选，最终只有发生拒绝的位置会用到它。

在 Python 里，我们可以把一次验证写得更直接。这里假设两个输入都已归一化且 token 编号对齐，`choices` 接受未归一化的非负权重。

```python
from random import Random


def one_token(p, q, rng, *, naive=False):
    ids = range(len(p))
    x = rng.choices(ids, weights=q)[0]
    if rng.random() < min(1, p[x] / q[x]):
        return x

    residual = [max(a - b, 0) for a, b in zip(p, q)]
    return rng.choices(ids, weights=p if naive else residual)[0]


p, q = (0.4, 0.6), (0.7, 0.3)
n = 100_000
for naive in (False, True):
    rng = Random(42)
    count = sum(one_token(p, q, rng, naive=naive) == 0 for _ in range(n))
    print("重采" if naive else "补残差", f"{count / n:.2%}")
```

这段代码每次都从同一个前缀重新开始，统计 A 的出现频率。两行结果应当分别接近 40% 和 52%。这里检验的是分布，和实际服务的吞吐量无关。

## 用 vLLM 启动一个草稿模型 {#基于vllm使用投机解码}

例如，让 Qwen3-0.6B 给 Qwen3-8B 写草稿。下面的命令沿用 [vLLM 的 Draft Model 配置](https://docs.vllm.ai/en/stable/features/speculative_decoding/draft_model/)，每轮最多猜五个 token。运行前先核对所安装版本支持的参数、模型组合和显存余量。

```bash
vllm serve Qwen/Qwen3-8B \
  --tensor-parallel-size 1 \
  --speculative-config '{
    "method": "draft_model",
    "model": "Qwen/Qwen3-0.6B",
    "num_speculative_tokens": 5
  }'
```

## 接受三个词，能快几倍？ {#如何衡量投机推理解码效果}

先把口径定清楚。下面把一轮中连续接受的**草稿**数量记为 $K$。只看没有触发停止条件的完整轮次，每轮输出 $K+1$ 个 token，最后一个来自补采或全通过后的额外采样。有的监控口径会把这一个也计入平均长度，做对比前要先对齐。

假设普通解码每个 token 花 10 ms，开投机解码后平均接受 3 个草稿。普通解码输出 4 个 token 要 40 ms。草稿、验证和其他开销加起来如果是 25 ms，估算加速比就是 $40/25=1.6$。如果是 45 ms，同样的接受长度反而会拖慢解码。

这组数是算例。实测时，可以先固定硬件、请求集、采样参数和并发度，去掉 `--speculative-config` 跑一遍基线，再逐步增加草稿长度。记录每轮接受的草稿数、解码阶段每个输出 token 的用时和总吞吐量。高并发时，还要留意草稿占用的显存会不会挤掉本来能同时服务的请求。

下面四列从左到右是自回归解码、SDAR、EAGLE-3 和 DFlash，输入是同一道数学题。可以留意每轮写出多少内容，以及各列什么时候完成。画面中标注的 token/s 来自这段演示。输出长度可能不同，单看谁先写完，无法得出同一负载下的端到端加速比。

{{< video src="speculative-decoding-demo.mp4" label="同一道数学题的四种解码过程" link="打开原视频（MP4，26 秒）" >}}

## 如果要自己训练草稿模型 {#草稿模型训练框架介绍}

上面的例子直接复用了一个小模型。如果要给指定的目标模型训练草稿，可以从 [vLLM Speculators](https://docs.vllm.ai/projects/speculators/en/latest/) 和 [SpecForge](https://sgl-project.github.io/SpecForge/) 的训练文档入手。先确认训练得到的模型能被部署端加载，再决定要投入多少训练算力。

## 草稿还可以从哪里来？ {#投机解码技术关键sota算法}

回到前面的 25 ms。想让每轮写下更多词，可以提高草稿质量，也可以缩短写草稿的时间。下面三篇笔记分别沿着一条思路往下看。

- [Multi-token Prediction](/model-inference/multi-token-prediction/) 讨论怎样利用已有隐藏状态预测后续位置。
- [Token Recycling](/papers/token-recycling/) 介绍怎样把上一轮验证时算过的候选词重新组织成草稿树。
- [DFlash 与 EAGLE-3](/model-inference/dflash-vs-eagle3/) 比较串行和并行生成草稿的代价。

选哪种草稿都可以先问两个问题。验证后，留给每个 token 的概率对不对？算上写草稿和验证的时间，平均交付一个 token 到底花了多久？
