---
title: "一文了解 Multi-token Prediction"
date: 2026-10-19
lastmod: 2026-12-24T02:48:35+08:00
draft: false
description: "从 Medusa 的 8 个树节点和 6 条候选路径出发，对照 Meta 的并行预测头与 DeepSeek-V3 的串行 MTP，区分训练目标、草稿长度和每轮实际产出。"
summary: "MTP 一次预测四个 token，一轮就能写下四个吗？先读懂 Medusa 的树形注意力掩码，再看 Meta 与 DeepSeek-V3 怎样让模型多猜一步。"
tags: ["模型推理", "MTP", "Multi-token Prediction", "投机解码", "Medusa", "DeepSeek-V3"]
categories: ["模型推理"]
math: true
imageLoading: eager
ShowToc: true
TocOpen: true
---

一个模型能一次预测四个 token。原来要跑四次的主模型，现在能不能只跑一次？

先把这四个预测头都用在训练上。等到部署时，去掉其中三个，模型仍然可以正常生成，只是每轮照旧写下一个 token。即使把四个头都保留下来，也可能猜到第二个词就得停。

这里有三个不同的数。**训练时算几个位置的损失，推理时额外猜几步，验证后实际写下几个 token？** 先看看这几个数是怎样分开的。

## Medusa 怎样一次猜出几种续写？ {#medusa}

给模型一段前缀。最后一个位置的隐藏向量经过原来的 LM Head，得到词表上的一组分数，再经过 Softmax，便得到下一个 token 的概率。

[Medusa](https://arxiv.org/html/2401.10774v3#S2.SS1.SSS1) 把这份隐藏向量也交给几个额外的头。原来的头预测下一个 token，第一个 Medusa 头预测再下一个，第二个头再向后看一位。它们可以同时计算，因为读到的是同一份前缀表示。

![原模型的 LM Head 和三个 Medusa 头共享最后一层隐状态。各自的候选词组合成多条续写，验证后保留 It is difficult。](medusa-architecture.png)

图里原来的头给出了 `It`、`I`、`As` 等候选。另一个头觉得后面很可能出现 `is`。两个头各自猜完，**第二个头还不知道第一个位置会选 `It` 还是 `I`**。于是 `It is` 和 `I is` 都可能进候选集合。后者听上去别扭，正好说明为什么还需要验证。

### 八个节点，为什么只有六条路径？ {#树形注意力机制}

只看下面这棵树。第一层留下 `It` 和 `I`，第二层在每个分支下各放 `is`、撇号和 `the` 三个候选。省略两条分支共有的前缀。

![左侧候选树里 It 和 I 各有三个子节点。右侧掩码中，每个节点只看自己和同一路径上的祖先，不能看相邻分支。](medusa-tree-attention-mask.png)

若要列出所有长度为二的续写，第一步有两种选择，第二步各有三种，共 $2 \times 3 = 6$ 条。若要把树展平送进模型，第一层的两个节点也得放进去，共 $2 + 2 \times 3 = 8$ 个位置。**矩阵有八行，一行对应一个节点。**

看[普通的因果掩码](/ai-fundamentals/self-attention/)时，排在前面的 token 通常都能看见。树展平以后，这条规则就不够用了。第 3 行和第 6 行虽然都是 `is`，前缀却不同。

- 第 3 行接在 `It` 后面，只能看到第 1 列和第 3 列。
- 第 6 行接在 `I` 后面，只能看到第 2 列和第 6 列。第 3 行虽然排在它之前，却属于另一条分支。

{{< worked-example "tree" >}}

用一张父节点表就能还原整张掩码。这里用 0 表示已缓存的共同前缀，表里的编号与图一致。

```python
parent = [0, 0, 0, 1, 1, 1, 2, 2, 2]

def visible(i):
    path = []
    while i:
        path.append(i)
        i = parent[i]
    return path[::-1]

rows = [visible(i) for i in range(1, len(parent))]
assert rows[2] == [1, 3]
assert rows[5] == [2, 6]
leaves = set(range(1, len(parent))) - set(parent)
print(len(rows), len(leaves))  # 8 6
```

再看一个容易忽略的细节。上面两个 `is` 的位置编号在矩阵里相差三行，但它们都接在前缀之后的第二个位置。计算位置编码时，两者的逻辑位置相同。树形验证要同时处理可见范围和位置编号，见 [Medusa 的树形注意力](https://arxiv.org/html/2401.10774v3#S2.SS1.SSS2)。

### 训练哪个头，怎样接受候选？ {#训练方式}

[Medusa-1](https://arxiv.org/html/2401.10774v3#S2.SS2) 冻结原模型，只训练额外的头。Medusa-2 则把主干也纳入微调。两者都能用上面的树来验证候选。至于接受哪段续写，论文另给了两种选择。

![Medusa 论文区分了两种验证规则。拒绝采样保持原分布，典型接受则用阈值筛选候选。](medusa-rejection-sampling.png)

一种沿用[投机解码的拒绝采样](/model-inference/speculative-decoding/#拒绝采样示例)，用接受概率和拒绝后的补采维持目标分布。另一种称为 [Typical Acceptance](https://arxiv.org/html/2401.10774v3#S2.SS3.SSS1)，根据目标模型的概率和阈值挑选合理的续写。后一种允许输出分布发生变化。若服务要求采样分布保持一致，选验收规则时就得把这个条件写清楚。

## Meta 的 MTP 在训练时多学了什么？ {#meta-multi-token-prediction}

[Meta 的论文](https://arxiv.org/html/2404.19737v1#S2)把多位置预测放到了预训练中。拿训练序列里的一个位置来说，前缀到这里为止，后面依次是 A、B、C、D。

![共享主干接四个预测头。同一个输入位置分别监督往后第一、第二、第三和第四个 token。](meta-mtp-architecture.png)

主干只算一份表示。四个独立的预测头分别学着预测 A、B、C、D，最后共用一份从隐藏空间映射到词表的矩阵。计算 B 的损失时，可以拿 B 当标签，但模型没有先收到正确答案 A。四个头各自要从同一份上下文里找线索。

为什么有人把这张图称作四位置预测，有人又写 MTP-3？把原本就有的下一个 token 算进去，一共四个目标。只数额外的目标，就是三个。读配置时先找清楚它从哪里开始计数。

![训练时，左侧的 MTP 每个位置有四个预测目标，右侧只有一个。下排展示推理时两者都只用第一个头的情况。](meta-mtp-comparison.png)

看图的下半部分。去掉多出来的三个头后，推理过程和普通模型一样。若预训练让主干学到了更好的表示，这部分收益还在。要进一步缩短解码时间，才需要让后面的头生成候选，并安排主模型验证。图示见 [Sebastian Raschka 对两种训练目标的对照](https://sebastianraschka.com/llm-architecture-gallery/mtp/)。

## DeepSeek-V3 怎样把前一个词交给下一步？ {#deepseek-v3的mtp}

再回到同一个例子。假设下一步的目标是 B，如果允许预测模块先拿到 A，会怎么样？

[DeepSeek-V3 的 MTP](https://arxiv.org/html/2412.19437v2#S2.SS2) 把这些模块串起来。主模型根据前缀预测 A。训练时，第一个 MTP 模块拿到主模型的隐藏向量和真实 A 的嵌入，分别做 RMSNorm，拼接、投影，经过一个 Transformer 块，再预测 B。更深的模块沿用相同的规则。

![DeepSeek-V3 的主模型和两个示意 MTP 模块串联。它们共享嵌入层和输出头，每一层都把预测目标再向后移一位。](deepseek-v3-mtp-architecture.png)

**训练时可以从数据里取出 A，生成时必须先得到实际的 A。** 这就是串行依赖的代价。好处是预测 B 时已知前一个词，类似于刚才先区分 `It` 和 `I`，再去猜后面的词。

![训练时，第一个 MTP 模块接收主干隐状态和真实的第二个 token，经归一化、拼接与投影后预测第三个 token。下一模块沿用同一流程。](deepseek-v3-mtp-flow.jpg)

上图画的是训练数据流。沿底部的输入往右看，每深入一层，真实 token 就向后移一位。论文结构图画了多个可串联的模块，实际的 [DeepSeek-V3 训练配置](https://arxiv.org/html/2412.19437v2#S4.SS2) 只用了一个额外预测深度，连同主模型共预测两个位置。

![DeepSeek-V3 报告在其评测中，第二个 token 的接受率为 85% 至 90%，每秒生成的 token 数达到原来的 1.8 倍。](deepseek-v3-mtp-evaluation.png)

[技术报告第 5.4.3 节](https://arxiv.org/html/2412.19437v2#S5.SS4.SSS3)给出的第二个 token 接受率为 85% 到 90%，生成速率达到基线的 1.8 倍。怎样理解这两个数？

假设每轮至少写入一个 token，额外只猜一个，忽略停止词和截断。100 轮里如果有 85 轮多写了一个，一共就写了 185 个，平均每轮 1.85 个。若每轮耗时是原来的 1.1 倍，速率比就只剩 $1.85 / 1.1 \approx 1.68$。这组耗时是假设值，说明还得测一轮花多久，才知道每秒能多写多少。

## 部署时先试哪一组参数？ {#mtp的使用}

先确认模型权重包含对应的预测模块，推理框架也认识这套结构。保留一份关闭投机的基线，然后从一个额外草稿 token 开始。以下只列出投机相关参数，分别取自两个项目的 MiMo 示例，模型和其余启动项见链接。

[vLLM 的 MiMo-7B-Base 示例](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/docs/features/speculative_decoding/mtp.md?plain=1#L60-L76)把额外预测长度写在一项配置里。

```text
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

[SGLang 的 MiMo-7B-RL 示例](https://github.com/sgl-project/sglang/blob/34a2721af9f3104a1acdb57d714d85207988ec0d/docs/docs/advanced_features/speculative_decoding.mdx?plain=1#L463-L479)用 EAGLE 的执行路径，分别指定步数、分支宽度和草稿树节点预算。

```text
--speculative-algorithm EAGLE
--speculative-num-steps 1
--speculative-eagle-topk 1
--speculative-num-draft-tokens 2
```

回到上面的树。它的深度为二，节点数却有八个。这两段参数分别对应各自的模型和版本，不能只看末尾的 1 和 2 就判断哪边多猜了一步。

对照测试时固定模型、硬件、输入输出长度分布和采样参数。先测单请求，再逐步提高并发。每轮分别记下草稿耗时、验证耗时和最终输出长度。服务端还要看相邻输出 token 的延迟和全机每秒产出的 token 数。这样才能分清是猜得准，还是算得快。

## 哪些情况下不划算？ {#mtp的缺点}

### 模型规模和任务会改变结论 {#小规模模型与传统-nlp-选择题上的性能退化}

[Meta 论文图 3](https://arxiv.org/html/2404.19737v1#S3.F3)里，小模型在代码任务上可能落后于单步基线，扩大模型后才看到优势。[同文图 5](https://arxiv.org/html/2404.19737v1#S3.F5)里的 7B 模型在六个自然语言基准上，预测两个位置时与基线接近，预测四个位置时反而下降。讨论训练收益时，任务和模型规模都要写在结果旁边。

### 多看几步合适？ {#预测步数超参数极度敏感}

同一组 7B 代码模型，在 HumanEval 和 MBPP 上，预测四个位置的结果更好，在 APPS/Intro 上则是六个位置占优。详见[论文第 3.4 节](https://arxiv.org/html/2404.19737v1#S3.SS4)。这是训练目标的消融实验，不能直接用来选服务端的草稿长度。

### 多出来的权重放在哪里？ {#存储与通信开销}

[DeepSeek-V3 公布的权重](https://github.com/deepseek-ai/DeepSeek-V3#3-model-downloads)中，主模型有 671B 参数，MTP 模块另有 14B。若嵌入层和输出头分布在不同的流水线阶段，还要考虑共享权重的放置、同步和跨设备传输。

### 并发高了，还能省时间吗？ {#高并发推理下加速收益消失}

[vLLM 的使用说明](https://docs.vllm.ai/en/latest/features/speculative_decoding/)把中低请求率、受显存带宽限制的负载列为适合尝试的场景。随着[批处理](/model-inference/length-aware-scheduling/)把计算资源用起来，多验证几个位置会占用原本可分给其他请求的算力。单个请求更快和整机吞吐更高，需要分别验证。

### 温度升高，接受率一定下降吗？ {#高采样温度草稿命中率低}

拿最简单的单步拒绝采样来说，草稿分布是 $q$，目标分布是 $p$，接受概率为

$$
P(\mathrm{accept}) = \sum_x \min(p(x), q(x)).
$$

如果两边分布完全相同，即使在很多词上都摊得很平，接受率仍然是 100%。调温度会改变概率的重合程度，方向取决于两个分布怎样一起变。换用其他验收规则时，还得按那套规则重新分析。

## 从代码里追踪一次额外预测 {#mtp现状}

### 一个模块可以多用几次 {#单模块递归复用}

在 [vLLM 的 DeepSeek MTP 实现](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/vllm/model_executor/models/deepseek_mtp.py#L197-L224)中，当前层由 `spec_step_idx % self.num_mtp_layers` 选出。只有一层时，连续三步都选第 0 层。同一份权重能复用，三次前向的时间还是要付。[配置检查](https://github.com/vllm-project/vllm/blob/53f6dd5c6f7725df4e5ac9441569860023100870/vllm/config/speculative.py#L894-L906)也提醒了多步复用的接受率风险。

### 为什么在 SGLang 里看到了 EAGLE？ {#与-eagle-算法栈彻底合流}

回看 DeepSeek-V3 的输入组合，下一步会沿用上一步的隐藏特征。[报告的公式 21 至 23](https://arxiv.org/html/2412.19437v2#S2.SS2)解释了这种依赖与 EAGLE 的联系。推理框架可以复用生成和验证草稿的执行流程。想知道模型训练时用了哪种损失，还得回到训练报告。

### 连索引也能复用 {#稀疏注意力索引复用}

![Qwen3.8-Flash-Next 的主干交替使用三层 GDN 和一层 QSA。顶端接 MTP 模块，多个投机步复用 QSA 索引。](qwen38-flash-next-architecture.png)

[Qwen3.8-Next 论文图 1](https://arxiv.org/html/2608.30320v1#S1.F1) 和[表 4](https://arxiv.org/html/2608.30320v1#S2.T4)展示了另一种节省。稀疏注意力要先找到值得读取的位置。Qwen3.8-Flash-Next 在连续的投机步之间复用 QSA 选出的索引，减少反复选取的工作。复用的是位置索引，每个新位置仍要计算自己的注意力输出。

回到开头的四个预测头。下一次看到“多预测几个 token”，先数清训练目标，再看草稿是并行算出来的，还是一步接一步生成的。最后，用实际写下的 token 数除以花掉的时间。这个数才回答了开头的速度问题。

**延伸阅读**　原文另参考了两篇中文解读，分别见[第一篇](https://zhuanlan.zhihu.com/p/15037286337)和[第二篇](https://zhuanlan.zhihu.com/p/1947349001578997723)。
