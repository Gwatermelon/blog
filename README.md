# Ge Zhang · 技术笔记

这是一个基于 [Hugo](https://gohugo.io/) 和 PaperMod 主题构建的个人技术博客，主要记录张革在 AI 基础、大模型推理、程序分析和工程实践方面的学习与思考。

> **阅读体验草稿** · [查看改前改后和四份文章试稿](docs/reading-lab.md) · [打开推荐版](https://codex-reading-lab.blog-shf.pages.dev/) · [比较四种入口](https://codex-reading-lab.blog-shf.pages.dev/lab/)

## 在线访问

本项目托管在 **Cloudflare Pages**，内容持续更新并发布到以下地址：

**个人域名：<https://zhangge.dev/>**

**GitHub 代码仓库：<https://github.com/Gwatermelon/blog>**

## 项目结构

```text
content/     博客文章与研究笔记
layouts/     自定义页面模板
assets/      自定义样式与脚本资源
functions/   Cloudflare Pages 请求中间件
static/      品牌图标与社交分享图片
scripts/     内容、构建产物与品牌资源校验脚本
themes/      Hugo 主题
hugo.toml    站点配置
```

## 内容写作

不熟悉 Hugo 或前端开发时，可以直接按照 [博客文章添加指南](docs/CONTENT_AUTHORING_GUIDE.md) 操作。指南提供普通文章、AI 基础原理、模型推理、论文研读、数学知识和 LeetCode 六类可复制模板。

## 部署说明

代码更新后由 Cloudflare Pages 构建并发布，线上站点以 <https://zhangge.dev/> 的内容为准。部署配置应保持：

- 构建命令：`bash scripts/build-site.sh`
- 输出目录：`public`
- Production 和 Preview 环境变量 `HUGO_VERSION`：建议与根目录 `.hugo-version` 一致
- Git 子模块：启用递归拉取

统一构建脚本会校验 Hugo 版本、文章元数据、公式配置、图片和内部链接。Linux 构建环境没有固定版本时，脚本会从 Hugo 官方 Release 下载对应版本并校验 SHA256，因此正式构建不再依赖 Cloudflare 预装版本。模板同时保持与 Cloudflare 当前默认 Hugo 的兼容性，避免平台误用默认命令时直接中断部署。任一检查失败时必须终止部署。根目录 `functions/_middleware.js` 会把 Cloudflare Pages 默认域名 `blog-shf.pages.dev` 永久跳转到 `https://zhangge.dev/`，并保留请求路径和查询参数。

`public/` 和 `.hugo_build.lock` 是本地构建产物，不纳入版本控制。

## 本地校验

```powershell
powershell -ExecutionPolicy Bypass -File scripts\validate-site.ps1
hugo --cleanDestinationDir --gc --minify --panicOnWarning
powershell -ExecutionPolicy Bypass -File scripts\validate-site.ps1 -PublicDir public
```

在 Bash 环境中可以直接运行与 CI、Cloudflare 相同的完整流程：

```bash
bash scripts/build-site.sh
```

GitHub Actions 会在提交和 Pull Request 上执行相同检查，包括文章元数据、本地图片、内部链接、品牌资源、结构化数据和关键页面功能。

代码必须通过 Pull Request 合入 `main`。CI 还会使用 Playwright 在桌面与移动视口检查首页、OBS 公式渲染和 Todo 状态持久化。每日生产验收会检查自定义域名、关键文章以及 `pages.dev` 永久跳转；该检查失败通常表示 Cloudflare 控制台配置与仓库要求发生了漂移。

本地运行浏览器测试：

```powershell
npm ci
npx playwright install chromium
npm run test:e2e
```

`test:e2e` 每次都会先执行源码校验、Hugo 构建和产物校验，再启动独立的本地服务，避免测试旧的 `public/`。Linux 使用与部署相同的 Bash 构建脚本；Windows/macOS 需要预先安装 `.hugo-version` 指定的版本，也可以通过 `HUGO_BIN` 指定 Hugo 可执行文件的完整路径。已安装固定版本时，可用 `npm run build` 单独构建。

构建前运行 `npm ci`，Hugo 会从锁定的 MathJax 3.2.2 包发布公式脚本、字体、辅助功能及 Word 转换组件，读者无需访问第三方 CDN。仅使用 Hugo 且未安装 npm 依赖的环境仍沿用原有 CDN。两种方式使用相同的入口脚本完整性校验。

文章图片会自动带上宽高，并为较大的本地 PNG/JPEG/WebP 图片生成响应式版本；Word 下载仍使用原图。下载时，MathJax 公式转换为高清 PNG 嵌入文档，保留行内公式、分式、矩阵和上下标的视觉排版，但不是可编辑的 Word 公式。公式或图片加载失败时会提示重试，避免下载内容不完整的文档。导出转换使用 MathJax 3.2.2 的运行时接口，升级 MathJax 时应同时运行导出回归测试。

首页贡献图按 GitHub 用户缓存到浏览器：一小时内直接复用；一小时至七天内先显示缓存再刷新；刷新失败时保留旧记录并标注状态。缓存损坏或浏览器禁用存储时仍可直接请求接口。

分享图的源文件是 [scripts/site-card.html](scripts/site-card.html)。修改后，在装有中文字体、已安装 Playwright Chromium 的环境运行 `npm run render:card`，检查 `static/images/cards/site-card.png` 并一并提交。日常构建直接使用仓库中的 PNG。原有 `/images/site-card.png` 继续保留，方便旧链接访问。

## 许可

网站程序代码使用 [MIT License](LICENSE)。原创文章与图片适用 [内容版权说明](CONTENT_LICENSE.md)，第三方材料仍归原权利人所有。

## 博客搭建原则
### 栽一棵树最好的时间是十年前，其次就是现在
### 内容尽力去保证一次性理解和记录完整
### 可以写的慢一些，但是信息要准确
### 最后相信世界是个草台班子，不必内耗，专注提升自己
