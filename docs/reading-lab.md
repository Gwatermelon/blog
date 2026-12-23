# zhangge.dev 阅读体验草稿

[试用推荐版](https://codex-reading-lab.blog-shf.pages.dev/) · [比较四种入口](https://codex-reading-lab.blog-shf.pages.dev/lab/) · [对照正式站](https://zhangge.dev/)

**先保留按时间排列的首页，把长目录收起来，再从文末接上专题。** 一篇文章读到最后，读者刚弄明白为什么缓存 K 和 V。这时给他两个具体问题，往前学 Softmax，或往后看滑动窗口，两条路都比“上一篇”更容易判断。

这个分支用同一批文章试了四种入口，还写了两篇新稿、改写了两篇旧文。推荐版把 D 的首页和 B 的专题接在一起。改动都在 `codex/reading-lab`，线上原文可随时对照。

| 原首页 | 推荐首页 | 读完 Self-Attention |
| --- | --- | --- |
| [![原首页第一屏上方是贡献日历，下方有两个文章标题](reading-lab/original.png)](https://zhangge.dev/) | [![搜索和按专题读留在顶端，第一屏可以看到四个标题](reading-lab/home.png)](https://codex-reading-lab.blog-shf.pages.dev/) | [![文末用两个问题串起滑动窗口和 Softmax](reading-lab/continue.png)](https://codex-reading-lab.blog-shf.pages.dev/ai-fundamentals/self-attention/#continue-reading) |

## 三分钟试读

1. 用手机打开[《量化基本概念》原版](https://zhangge.dev/model-inference/model-quantization-fundamentals/)、[轻改版](https://codex-reading-lab.blog-shf.pages.dev/model-inference/model-quantization-fundamentals/)和[新阅读页](https://codex-reading-lab.blog-shf.pages.dev/lab/read/model-inference/model-quantization-fundamentals/)。先看正文开头，再用同一份 59 项目录跳到中间一节。
2. 展开[归档里的 KV Cache 专题](https://codex-reading-lab.blog-shf.pages.dev/posts/#topic-cache)，从第一篇跳到[文末的两个问题](https://codex-reading-lab.blog-shf.pages.dev/ai-fundamentals/self-attention/#continue-reading)。如果想记住读到哪篇，再试[带进度的路线](https://codex-reading-lab.blog-shf.pages.dev/lab/paths/#cache)。
3. 在[轻改搜索](https://codex-reading-lab.blog-shf.pages.dev/search/?q=MLA)和[文章索引](https://codex-reading-lab.blog-shf.pages.dev/lab/catalog/?q=MLA)里搜 `MLA`，再试 `EP`、`MTP` 和 `投机 解码`。对照首条结果、命中依据以及输入拼错时的处理。

## 四个入口，分别适合谁

| 入口 | 适合的读者 | 试一下 | 后续维护 |
| --- | --- | --- | --- |
| [D · 轻改首页](https://codex-reading-lab.blog-shf.pages.dev/) | 想看最近更新的老读者 | 手机直接搜文章，窄屏日历放到列表后，宽屏仍在右侧 | 沿用 PaperMod 和现有栏目。加专题时与 B 共用数据 |
| [B · 专题路线](https://codex-reading-lab.blog-shf.pages.dev/lab/paths/) | 想弄懂一个具体问题的人 | 按 Self-Attention、SWA、MLA、YOCO 的顺序，分别看缓存什么、留多长、能否压缩、能否跨层共享 | 新文章要选位置，并为这一步写一个问题 |
| [A · 最新手记](https://codex-reading-lab.blog-shf.pages.dev/lab/journal/) | 第一次来的读者 | 把上下文从 4K 切到 128K，比较 MHA 与 MLA 的单层缓存，再进原文 | 适合偶尔做精选。换主文时也要更新例子和假设 |
| [C · 文章索引](https://codex-reading-lab.blog-shf.pages.dev/lab/catalog/?q=RoPE) | 记得一个术语、想找回出处的人 | 试栏目、时长、命中句和分享筛选条件。输入第一个词后才请求全文 | 依赖标题、标签和摘要的质量，也要维护检索用例 |

A、B、C 共用一套阅读页，同一份 Markdown 生成两种版式。阅读进度、字号和收藏保存在当前浏览器。换设备、清除站点数据或切换预览域名都会影响可用记录。轻量专题和文末推荐直接生成 HTML，关掉脚本也能读。

## 为什么先做轻改

原版共有 34 篇技术文章、107 个标签，其中 82 个标签只对应一篇文章。只统计正文内的跨文章链接，4 篇引用过别篇，22 篇既没有引向其他文章，也没有被其他文章引用。导航和标签页不在这个统计里。九条专题共 36 步，覆盖 34 篇文章。两篇出现在不同路线里，文末各自保留两种读法。

| 同机测量 | 原版 | 轻改版 |
| --- | ---: | ---: |
| 390 × 844 首页，第一条标题距顶部 | 433 px | 143 px |
| 390 × 844 首页，完整可见标题 | 2 个 | 4 个 |
| 1280 × 844 首页，第一条标题距顶部 | 415 px | 167 px |
| 1440 × 844 首页，第一条标题距顶部 | 91 px | 167 px |
| 390 × 844 正文起点中位数 | 1,136.5 px | 402 px |
| 同一手机视口，正文从首屏以下开始 | 28 篇 | 0 篇 |
| 同一手机视口，整页横向溢出 | 2 篇 | 0 篇 |
| 同一手机视口，《量化基本概念》正文起点 | 2,372 px | 367 px |

1440 像素宽时，原版已经有足够空间放侧栏。新版为标题、专题和订阅多用了 76 像素，两版仍能看到四个完整标题。若大屏读者更在意首条位置，下一步可以把这些入口移回导航栏。

原版搜 `MLA` 时，第一条已经正确，列表却有 35 条。调低模糊匹配阈值并提高标题和摘要的权重后只返回 1 条，搜 `Tranformer` 仍能找到 Transformer。对 `EP` 一类极短缩写，轻改搜索仍会匹配英文单词内部。C 版按词边界过滤，能区分 `EP` 和 `DeepSeek`，代价是拼写错误通常需要点一次建议词。结果条数不能直接代表相关性。

<details>
<summary>测量口径与复现方式</summary>

基准为 [d2d8f56](https://github.com/Gwatermelon/blog/commit/d2d8f5618fa2dd6bac8c26cd495501d7520de5d4)，Hugo 0.163.3、PaperMod 154d006、中文环境、同一份贡献日历快照。原版的外部 MathJax 请求用同版本的本地文件响应。表格取 Chromium，轻改列取保留原文的独立轻改版。加专题后首页首条位置相同。新阅读页使用分支的两篇改稿。

逐篇比较原版、轻改、新阅读页，共 34 篇 × 8 个宽度 × 3 种版式 × 3 个浏览器内核。宽度取 320、360、390、414、768、1024、1280、1440，高度固定 844 CSS 像素，浏览器为 Chromium、Firefox 和 WebKit。首屏界线取正文容器上边缘 ≥ 844 像素，整页溢出取文档比视口宽 1 像素以上。局部横滑的公式和表格单独检查。

打开目标页面，设定视口，等待字体和公式完成后，可在浏览器控制台复核单页位置。

```js
await document.fonts.ready
await window.MathJax?.startup?.promise
const topOf = node => node ? node.getBoundingClientRect().top + window.scrollY : null
console.table({
  firstTitle: topOf(document.querySelector('.post-entry h2')),
  article: topOf(document.querySelector('.post-content')),
  overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth
})
```

这些数据描述本地版面和检索行为。尚未测量真实读者的停留时间、回访率、搜索排名或线上访问延迟。

</details>

## 四份内容试稿

新稿从原有选题里挑了两个容易被一句话带过的问题。先让读者手算一次，再把例子推广到一般情形，交代边界，最后用标准库 Python 复算。两篇标为 `draft: true`。源码在公开分支可读，默认构建不会把它们加入页面、搜索或订阅。

| 稿件 | 读完应该能回答什么 | 怎么判断写清楚了 |
| --- | --- | --- |
| 新稿 [FlashAttention 与 Online Softmax](../content/model-inference/flash-attention-online-softmax/index.md) | 后一块出现更大的分数，前一块的结果还能用吗？ | 对着四个位置，能说明为什么分子和分母要一起缩放，并区分减少中间矩阵读写和减少算术量 |
| 新稿 [Switch Transformer 的专家容量](../content/ai-fundamentals/switch-transformer-capacity/index.md) | 四个专家各分到四个 token，为什么仍有空位和溢出？ | 用十六个 token 复算两组的限额，定位四个闲置位与四个溢出，再切换到全局分配 |
| 改稿 [投机解码](https://codex-reading-lab.blog-shf.pages.dev/lab/read/model-inference/speculative-decoding/#拒绝采样示例) · [原文](https://zhangge.dev/model-inference/speculative-decoding/) · [源稿](../content/model-inference/speculative-decoding/index.md) | 为什么拒绝后直接重采会把 40% 变成 52%？ | 拖动草稿概率，解释两条结果为何不同，再对照 vLLM 的接受与补采路径 |
| 改稿 [Multi-token Prediction](https://codex-reading-lab.blog-shf.pages.dev/lab/read/model-inference/multi-token-prediction/#树形注意力机制) · [原文](https://zhangge.dev/model-inference/multi-token-prediction/) · [源稿](../content/model-inference/multi-token-prediction/index.md) | 预测几个位置和最终写下几个 token 有什么关系？ | 点第 3 和第 6 行的 `is`，说明两个节点各能读哪些列，再区分训练、起草和验证 |

两篇旧文沿用原来的标题、日期和地址，分别保留 15 和 16 个原章节锚点。改写会出现在这个分支的默认预览里。算法例子做了数值复算，未在 GPU 上运行模型或测吞吐。文中的显存与读写量取决于给出的参数、数据类型和计算假设。

## 容易漏掉的几处

- **订阅与翻页。** [文章归档的 RSS](https://codex-reading-lab.blog-shf.pages.dev/posts/index.xml) 原来能打开却没有文章，现按归档顺序输出 34 篇。[全站 RSS](https://codex-reading-lab.blog-shf.pages.dev/index.xml) 仍有 36 项。14 个分页改用各自的规范地址和分享地址，135 个列表中的 315 个文章位置保持原顺序。可对照[归档第二页](https://codex-reading-lab.blog-shf.pages.dev/posts/page/2/)、[Google 的分页建议](https://developers.google.com/search/docs/specialty/ecommerce/pagination-and-incremental-page-loading)和 [Hugo 分页器说明](https://gohugo.io/methods/page/paginator/)。
- **长文与导出。** 《MLA》原先导出到编号公式时中断。修复导出后，排版检查又发现部分表格里的公式消失。修正列宽和合并单元格后，34 篇的 2,202 个正文公式、46 张插图和 65 张表在导出文件中保留。LibreOffice 排版得到 442 页，未在 Microsoft Word 里逐页复核。文档内的站内链接指向正式域名。
- **分享与回访。** [分享卡片](../static/images/cards/site-card.png) 换成正式域名，旧图片地址保留。区分标签和同名文章的标题，给[失效地址](https://codex-reading-lab.blog-shf.pages.dev/notes/404-preview-check/)加搜索和最近更新。搜索页、Todo 与实验输出均不进入站点地图。搜索结果和第三方平台卡片的刷新时间没有实测。
- **图片与视频。** 给 MTP 原图补上替代文本。投机解码改稿里的演示保留一次，用原视频帧预留位置，播放前无需取回 MP4。正文和关于页的 87 条外链对应 76 个去掉片段标识的目标，其中 65 个通过 HTTP 检查。另有 10 个地址返回 403、1 个返回 521，暂时保留原文引用。

## 怎样决定哪些值得保留

优先试轻改和专题。挑几位没看过站点的人，每次只给一个问题，交替先看原版或分支版，记录他们第一次点了哪里、有没有走回头路、最后能不能说清答案。下面是建议的观察标准。

| 任务 | 观察什么 | 何时再改 |
| --- | --- | --- |
| “我只记得 MLA 这个缩写。” | 从首页到正确文章的点击次数和首次误点 | 搜索入口没被看到，就先调导航。结果难选，再引入 C 的命中句 |
| “K 和 V 都缓存了，长上下文怎样限制缓存长度？” | 读完 Self-Attention 后，能否直接找到 SWA 并说明原因 | 如果读者仍回到首页翻页，换文末的问题表述或位置 |
| “我刚才在看量化的某一节。” | 能否在手机找到小节，刷新后能否继续阅读 | 如果恢复阅读位置比栏目浏览更常用，单独试新阅读页 |

## 采用和维护

分支保存了全部实验，适合审阅。若先保留轻改加专题，正式改动只需要常规站点修复、专题数据和页面入口。其余入口与文章可分别讨论。两份配套独立补丁均以 `d2d8f56` 为基准，单独提供，任选一份。组合版已包含纯轻改，不要叠加，也不用应用在本分支。

| 要改什么 | 从哪里开始 |
| --- | --- |
| 给已有专题加文章 | 编辑 [data/reading.yaml](../data/reading.yaml)，填写页面路径和本步问题。[构建时的检查](../layouts/partials/reading-routes.html)会拦截不存在的文章、草稿、同一路线重复引用或缺失问题 |
| 调整归档或文末推荐 | [归档专题](../layouts/partials/topic-index.html)、[文末续读](../layouts/partials/topic-continue.html)、[专题样式](../assets/css/extended/topics.css) |
| 维护常规阅读页 | [长文样式](../assets/css/extended/reading.css)、[目录](../layouts/partials/toc.html)、[搜索](../assets/js/fastsearch.js)、[Word 导出](../assets/js/article-docx-download.js) |
| 改实验入口或检索 | [实验模板](../layouts/partials/lab/)、[实验脚本](../assets/js/lab/)、[相关性用例](../tests/unit/lab-search.test.mjs) |
| 升级 PaperMod | 复查[分页元数据](../layouts/partials/listing-head.html)、[文章归档](../layouts/posts/list.html)与主题的分页口径，确保页号、标题、规范地址和原文章顺序一致 |

### 本地核验

使用仓库指定的 Hugo 版本与现有 PaperMod 子模块。此轮在 Hugo 0.163.3 和 0.147.7 上检查了两套构建。日常构建以仓库的 [版本文件](../.hugo-version) 为准。

```bash
npm ci
npm run build
npm run test:unit
npx playwright install chromium
npm run test:e2e
```

如需重绘分享卡片，运行 `npm run render:card`。看两篇新稿时运行 `hugo server -D`，再访问以下地址。正常构建保持隐藏。

- [FlashAttention 本地试读](http://localhost:1313/model-inference/flash-attention-online-softmax/)
- [Switch Transformer 本地试读](http://localhost:1313/ai-fundamentals/switch-transformer-capacity/)
