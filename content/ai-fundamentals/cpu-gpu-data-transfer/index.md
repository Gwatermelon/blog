---
title: "大模型推理的“物流学”：数据在 CPU 和 GPU 之间是怎么跑的？"
date: 2026-11-30
lastmod: 2026-11-30
draft: false
description: "从 H2D、D2H、D2D 与带宽落差出发，梳理隐式同步、DMA、锁页内存、CUDA Stream、NVLink、GPUDirect RDMA，以及 KV Cache Offloading 和 PD 分离的数据通路。"
summary: "从 H2D、D2H、D2D 与带宽落差出发，梳理隐式同步、DMA、锁页内存、CUDA Stream、NVLink、GPUDirect RDMA，以及 KV Cache Offloading 和 PD 分离的数据通路。"
tags: ["AI 基础", "模型推理", "H2D", "D2H", "GPUDirect RDMA"]
categories: ["AI 基础原理"]
ShowToc: true
TocOpen: true
---

前段时间在看模型推理代码里的 D2H 逻辑时，发现自己对底层数据搬运这块其实一知半解。
查了一圈资料并顺手理了一遍底层机制后，从这篇笔记出发，顺着单卡、多卡到多机的脉络，把推理系统里的这几条数据通路彻底梳理一遍。

## 基础版图：H2D、D2H、D2D 与带宽落差

在异构计算里，CPU 和 GPU 是物理隔离的两套系统：

- Host（主机端）：指 CPU + 系统内存（DRAM）。内存容量大（几百 GB 到数 TB），CPU 负责调度、网络收发和逻辑控制。
- Device（设备端）：指 GPU + 显存（HBM）。算力极强，但显存容量有限（几十 GB 到一百多 GB）。

如果非要打个比方，Host 就像郊区的大仓库，Device 是市区里的高速产线。数据在它们之间来回倒腾，就对应了四个基础方向：

- H2D（Host to Device）：内存 → 显存。比如加载模型权重、传入 Prompt 的 Token IDs、把卸载到内存的 KV Cache 换回显存。
- D2H（Device to Host）：显存 → 内存。比如把采样出的新 Token ID 传回 CPU 解码、把溢出的 KV Cache 卸载（Offload）到内存，或者调试时打印张量。
- D2D（Device to Device）：显存 → 显存。同卡内做 KV 块整理（如 PagedAttention），或者多卡间做张量并行（TP）的 AllReduce。
- H2H（Host to Host）：内存 → 内存。普通的 CPU 内存拷贝（memcpy），如 Tokenizer 处理或请求拼装。

| 简称 | 方向 | 物理通道 | 典型带宽量级 | 大模型推理中的典型场景 |
| --- | --- | --- | --- | --- |
| H2D | 内存 → 显存 | PCIe 总线 | ~32 GB/s (PCIe 4.0 x16)；~64 GB/s (PCIe 5.0 x16) | 启动时加载模型权重；传入用户 Prompt 的 Token IDs；将卸载到内存的 KV Cache 换回显存。 |
| D2H | 显存 → 内存 | PCIe 总线 | ~32–64 GB/s | 将每一步采样出的新 Token ID 传回 CPU 解码；把显存装不下的 KV Cache 卸载（Offload）到内存；调试时打印张量。 |
| D2D | 显存 → 显存 | 同卡：HBM 内部；跨卡：NVLink / PCIe | 同卡：2–4+ TB/s；跨卡 NVLink：400–900+ GB/s | 同卡：PagedAttention 的 KV 块整理、张量拼接；跨卡：张量并行（TP）的 AllReduce、流水线并行（PP）的激活值传递。 |
| H2H | 内存 → 内存 | 内存总线 | ~100–300 GB/s | Tokenizer 分词处理、HTTP 请求队列拼装、CPU 端后处理。 |

看一眼带宽量级就能明白推理系统最核心的物理矛盾：

- GPU 内部（同卡 D2D）：HBM 显存带宽在 2,000～4,000+ GB/s（TB 级别）。
- CPU 与 GPU 之间（H2D / D2H）：必须走 PCIe 总线，PCIe 4.0 x16 理论峰值约 32 GB/s，PCIe 5.0 约 64 GB/s，实际有效带宽通常还要再打个八折。

两边差了近两个数量级。这直接导致了推理开发里的两条常识：

1. 大张量尽量别跨 PCIe。权重、激活值、KV Cache 一旦在推理时频繁走 H2D/D2H，PCIe 带宽瞬间打满，算力再强也得干等。
2. 小张量同样能拖垮性能。很多人觉得 Decode 阶段每步只用 D2H 传回一个 4 字节的 Token ID，根本占不了多少带宽。但实际线上踩坑，把 GPU 利用率打骨折的往往就是这 4 个字节。

## 隐式同步陷阱

要理解为什么 4 个字节能拖慢整张卡，得先看 CPU 和 GPU 的协作方式：异步执行（Asynchronous Execution）。
在 PyTorch 里执行 y = torch.matmul(x, w) 时，CPU 并不会等 GPU 算完。它只是把 Kernel 扔进 GPU 的任务队列（耗时几微秒），然后立刻继续跑下一行 Python 代码，一口气把后面几十个算子全派发出去。只要队列不断流，GPU 就能一直满载。
但下面这行在 Decode 循环里非常常见的代码，会直接打断这个流水线：

```python
# 反面教材：每一步都用 .item() 检查是否生成了结束符
for step in range(max_new_tokens):
    logits = model(input_ids)
    next_token = torch.argmax(logits[:, -1, :], dim=-1) # 还在 GPU 显存里

    # 触发同步 D2H
    if next_token.item() == eos_token_id:
        break
```

`.item()`（以及 `.cpu()`、`.numpy()`、`print(tensor)`）需要把数据从显存拷回内存，交给 Python 的 `if` 做判断。因为 CPU 必须拿到确切数值才能决定要不要 `break`，整个流程被迫停摆：

1. CPU 阻塞：停止派发新算子，死等 GPU 把队列里之前积压的任务全部跑完，再等 PCIe 把这 4 个字节拷回内存。
2. GPU 饿死：等 GPU 交出数据后，它的任务队列已经空了。在 CPU 做完判断、重新派发下一步算子的间隙里，GPU 只能完全空转。

这就是推理调优里最常遇到的 隐式同步（Implicit Synchronization）。解决办法也很直接：尽量把条件判断留在 GPU 上（比如用 `torch.where`），或者攒一批步数再统一回传，不要在高频循环里做单步同步。

## 工业界如何优化 H2D / D2H

小张量可以通过减少同步来躲，但像输入数据加载、或者显存不够时做 KV Cache Offload，大体积的 H2D/D2H 是避不开的。既然 PCIe 物理上限改不了，工程上主要靠下面三个机制把带宽跑满、把耗时藏起来。

### DMA（Direct Memory Access）

DMA可以理解为雇佣专职物流车队。

早期的内存拷贝需要 CPU 亲自逐字节搬运。现代 GPU 内部都有专门的硬件单元 Copy Engine，支持 DMA（直接内存访问）。CPU 只需要发一条指令指定源地址、目标地址和大小，剩下的搬运全由 Copy Engine 独立完成，CPU 立刻被解放出来继续做调度。

### Pinned Memory（锁页内存）

有了 DMA 还不一定能跑满速。操作系统默认分配的是 Pageable Memory（可分页内存），系统随时可能挪动它的物理地址，甚至换出到硬盘（Swap）。因为物理地址不固定，GPU 的 DMA 无法直接读取。
如果你对普通内存发起 H2D/D2H，CUDA 驱动只能在底层多倒腾一道：先让 CPU 把数据拷到一块临时的固定缓冲区，再让 DMA 搬进显存，不仅带宽腰斩，还白占 CPU。
解决办法是显式申请 Pinned Memory（锁页内存），把这块区域锁死在物理内存中不许移动，让 DMA 直接读写。在 PyTorch 里对应 `pin_memory=True`。
工程坑提醒：锁页内存不能无脑开。它占的是不可换出的物理内存，如果分配过大，会直接导致宿主机内存耗尽触发 OOM。

### CUDA Stream + Async Copy

前两步把搬运速度拉满了，但如果还是“算完一层 → 搬一层 → 再算下一层”，计算单元在搬运期间依然是闲着的。

由于 GPU 内部的 Compute Engine（计算单元） 和 Copy Engine（拷贝单元） 是两套独立硬件，我们可以开两条 CUDA Stream（流）：

- Compute Stream：专门跑矩阵乘法等计算算子。
- Copy Stream：配合锁页内存调用 `cudaMemcpyAsync`（PyTorch 中为 `.to('cpu', non_blocking=True)`）。

这样在计算第 N 层时，拷贝流可以在后台同步把第 N-1 层的 KV Cache 搬走，同时把第 N+1 层需要的数据预取进来。只要计算耗时大于等于搬运耗时，PCIe 的延迟就被彻底隐藏了，这就是 Overlap（计算与通信重叠）。
*工程坑提醒：`non_blocking=True` 并不是加上就一定异步。如果 Host 端的 Tensor 没有开启 `pin_memory=True`，PyTorch 会静默退化成同步阻塞拷贝，连个警告都不会报。*

## 多卡与多机：彻底“去 Host 化”

单卡显存装不下大模型时，推理就必须扩展到多卡甚至多机集群。到了这个阶段，数据搬运的核心思路变成了想尽办法绕开 Host（CPU 和内存）。

### 机内多卡：P2P 与 NVLink

在 8 卡服务器上跑张量并行（TP），每一层算完都要做一次 AllReduce 汇总结果。如果 GPU 0 给 GPU 1 传数据还要先 D2H 到内存再 H2D 回显存，8 张卡并发通信瞬间就会把 PCIe 和内存带宽打爆。

硬件层面有两级直连方案：

- P2P（Peer-to-Peer）：如果两张卡挂在同一个 PCIe Switch 下，P2P 允许它们直接通过 PCIe 互相读写显存，彻底绕开 CPU 和系统内存。
- NVLink / NVSwitch：P2P 虽然不绕路，但带宽还是被卡在 PCIe 上限。NVIDIA 为此单独拉了高速互联通道 NVLink，把跨卡 D2D 带宽直接拉到 400～900+ GB/s；在 8 卡机器上配合 NVSwitch 芯片，任意两张卡之间都能满血直连。

在 vLLM 或 TensorRT-LLM 底层，NCCL 会自动探测拓扑优先走 NVLink。平时部署多卡服务前，建议先敲一下 `nvidia-smi topo -m`，确认 TP 组里的卡走的是 `NV#`，而不是被迫挤在跨 NUMA 节点的 `SYS` 上。

### 跨机多节点：GPUDirect RDMA

当模型大到需要跨机部署（比如大尺寸 MoE 的专家并行），或者做 PD 分离集群时，数据要跨越多台物理服务器。

走传统 TCP/IP 网络，节点 A 的 GPU 0 传数据给节点 B 的 GPU 0，要绕 5 步远路：

1. `GPU A 显存` —(D2H)→ `节点 A 内存`
2. `节点 A 内存` → `操作系统内核打包` → `节点 A 网卡`
3. `节点 A 网卡` —(网络)→ `节点 B 网卡`
4. `节点 B 网卡` → `操作系统内核解包` → `节点 B 内存`
5. `节点 B 内存` —(H2D)→ `GPU B 显存`

两头各折腾一遍 PCIe 和 CPU 协议栈，延迟完全不可接受。

现代 AI 集群的解法是 GPUDirect RDMA：

- RDMA（Remote Direct Memory Access）允许高速网卡（InfiniBand 或 RoCE）直接读写对端内存，绕过双方操作系统内核和 CPU。
- GPUDirect 更进一步，连双方的系统内存也一并绕过。

网卡通过 PCIe Switch 直接读写本机显存，传输路径被砍成一条直线：
*`GPU A 显存` → `节点 A 网卡` —(高速网络)→ `节点 B 网卡` → `GPU B 显存`*
整个过程中，两边的 CPU 只负责发极轻量的控制指令，几百 Gbps 的数据流完全不经过 Host 内存。

## 在大模型推理架构中的实际落地

把上面这些底层机制串起来，就能看懂现在推理框架里最火的两个架构设计。

1. KV Cache Offloading（显存与内存的分层缓存）

上下文拉到 128K 甚至百万 Token 后，KV Cache 极易撑爆显存。直接丢弃的话，用户多轮对话时又要重算昂贵的 Prefill。

主流引擎（如 vLLM、SGLang、Mooncake 等）的做法是做分层卸载：

- 异步卸载（D2H）：显存水位告急时，通过独立的 Copy Stream 和 DMA，把暂时不活跃对话的 KV Cache 异步卸载到 Host 锁页内存（甚至 NVMe 硬盘）。
- 逐层预取（H2D + Overlap）：命中历史前缀（Prefix Cache）时，在计算第 N 层 Attention 的同时，后台 Copy Stream 提前把第 N+1 层的 KV Cache 从内存拉回显存，用计算时间掩盖 PCIe 拷贝延迟。

2. PD 分离（Prefill-Decode Disaggregation）
传统混部模式下，一个长文本请求的 Prefill 会把同卡上其他正在 Decode 的请求卡死（TPOT 抖动）。现在高性能服务普遍把 Prefill 和 Decode 拆到不同的机器集群上：P 节点算完 Prompt 生成 KV Cache，发给 D 节点专职吐字。
但一个长请求的 KV Cache 动辄几百 MB 甚至几个 GB，必须在几十毫秒内跨机传完，否则传输耗时比直接重算还慢。这正是 GPUDirect RDMA 的主战场——P 节点算完一层就能直接通过网卡把显存里的 KV Cache 写进 D 节点的显存，彻底绕开双方 Host，让 PD 分离在工程上真正跑通。
回头来看，单卡推理遇到性能瓶颈，大部分 D2H 问题靠抓一次 nsys 找到隐式同步点、配好 `pin_memory` 和双流异步就能解决八成；真走到多机 RDMA 传输那一步，基本就是底层通信库和基础设施团队的活了。弄清楚数据在硬件里到底是怎么走的，至少下次再看到 GPU 利用率掉底时，心里能很快定位到问题出在哪一层。
