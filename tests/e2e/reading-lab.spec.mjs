import { expect, test } from '@playwright/test';
import { downloadDocx, inspectDocx } from '../helpers/docx.mjs';

const mla = '/ai-fundamentals/multi-head-latent-attention/';
const reader = '/lab/read';
const catalog = '/lab/catalog/';
const quantization = reader + '/model-inference/model-quantization-fundamentals/';

const fitsScreen = async page => {
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth -
    document.documentElement.clientWidth)).toBeLessThanOrEqual(1);
};

test('all three previews have reachable navigation and stay out of canonical discovery', async ({ page, request }) => {
  for (const path of ['/', '/sitemap.xml', '/index.xml', '/index.json']) {
    const response = await request.get(path);
    expect(response.ok()).toBe(true);
    expect(await response.text()).not.toContain('/lab/');
  }
  await page.goto('/lab/');
  const links = await page.locator('.open-demo').evaluateAll(els => els.map(a => a.pathname));
  expect(links).toEqual(['/lab/journal/', '/lab/paths/', catalog]);
  for (const path of [...links, reader + mla]) {
    await page.goto(path);
    await expect(page.locator('h1')).toHaveCount(1);
    await expect(page.locator('meta[name="robots"]')).toHaveAttribute('content', /noindex/);
    await expect(page.locator('link[rel="canonical"]')).toHaveAttribute('href',
      'https://zhangge.dev' + (path === reader + mla ? mla : '/'));
    await expect(page.locator('.nav-search')).toBeInViewport({ ratio: 1 });
    await fitsScreen(page);
  }
});

test('classic links stay on the review deployment without changing canonical URLs', async ({ page, baseURL }) => {
  const preview = 'https://review.pages.dev';
  await page.route(preview + '/**', async route => {
    const url = new URL(route.request().url());
    const response = await route.fetch({ url: new URL(url.pathname + url.search, baseURL).href });
    await route.fulfill({ response });
  });
  await page.goto(preview + '/');
  const first = page.locator('.home-feed .entry-link').first();
  const path = await first.evaluate(a => a.pathname);
  await expect(first).toHaveAttribute('href', preview + path);
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute('href', 'https://zhangge.dev/');
  await expect(page.locator('.github-contributions-profile')).toHaveAttribute('href', /^https:\/\/github\.com\//);
  await first.click();
  await expect(page).toHaveURL(preview + path);
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute('href', 'https://zhangge.dev' + path);
  await expect(page.locator('.post-content')).toBeVisible();
});

test('the revised articles stay easy to find by acronym and Chinese topic', async ({ page }) => {
  for (const [term, slug] of [
    ['MTP', 'multi-token-prediction'],
    ['投机解码', 'speculative-decoding'],
    ['投机 解码', 'speculative-decoding']
  ]) {
    const query = '?q=' + encodeURIComponent(term);
    const path = '/model-inference/' + slug + '/';
    await page.goto('/search/' + query);
    await expect(page.locator('#searchResults a').first()).toHaveAttribute('href', new URL(path, page.url()).href);
    await page.goto('/lab/catalog/' + query);
    await expect(page.locator('.results li:visible').first()).toHaveAttribute('data-key', path);
  }
});

test('journal updates both single-layer estimates and persists the theme', async ({ page }) => {
  await page.goto('/lab/journal/');
  await expect(page.locator('.cache-field circle')).toHaveCount(512);
  await expect(page.locator('.cache-field .latent')).toHaveCount(9);
  for (const [tokens, mhaSize, mlaSize] of [[32, '2 GiB', '36 MiB'], [4, '256 MiB', '4.5 MiB'], [128, '8 GiB', '144 MiB']]) {
    const option = page.locator('[data-tokens="' + tokens + '"]');
    await option.click();
    await expect(option).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('#mha')).toHaveText(mhaSize);
    await expect(page.locator('#mla')).toHaveText(mlaSize);
    await fitsScreen(page);
  }
  const before = await page.locator('html').getAttribute('data-theme');
  await page.click('#mode');
  await page.click('.read-link');
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', before);
  await expect(page.locator('[data-back]')).toHaveAttribute('href', '/lab/journal/');
  await expect(page.locator('.reader')).toHaveAttribute('data-article', mla);
});

test('route deep links carry the selected topic and completed steps across the reader', async ({ page }) => {
  await page.goto('/lab/paths/#speculation');
  await expect(page.locator('[data-path]:visible')).toHaveAttribute('id', 'speculation');
  const steps = page.locator('#speculation [data-step]');
  const count = await steps.count();
  const second = await steps.nth(1).locator('h4 a').getAttribute('href');
  await page.click('#speculation [data-start]');
  await expect(page.locator('[data-back]')).toHaveAttribute('href', /\/lab\/paths\/#speculation$/);
  await expect(page.locator('.continue:visible .next-reading')).toHaveAttribute('href', second);
  await page.locator('[data-finish]').click();
  await page.locator('.continue:visible .route-home').click();
  await expect(page.locator('#speculation [data-count]')).toHaveText('已读 1 / ' + count);
  expect(await page.locator('#speculation [data-start]').evaluate(a => a.pathname + a.search)).toBe(second);
  await page.reload();
  await expect(steps.first().locator('[data-finish]')).toHaveAttribute('aria-pressed', 'true');
  await steps.first().locator('[data-finish]').click();
  await expect(page.locator('#speculation progress')).toHaveJSProperty('value', 0);
});

test('an article shared between topics points to the right next question', async ({ page }) => {
  const url = reader + '/ai-fundamentals/self-attention/';
  await page.goto('/lab/paths/#transformer');
  const target = page.locator('#transformer [data-step="/ai-fundamentals/softmax-optimization/"]');
  const next = await target.locator('h4 a').getAttribute('href');
  const question = await target.locator('p').textContent();
  await page.goto(url + '?path=transformer');
  const links = page.locator('.continue:visible .next-reading');
  await expect(links).toHaveCount(1);
  await expect(links).toHaveAttribute('href', next);
  await expect(links.locator('.next-question')).toHaveText(question);
  await page.goto(url + '?path=cache');
  await expect(links).toHaveAttribute('href', /mistral-sliding-window-attention\/\?path=cache/);
  await page.goto(url);
  await expect(links).toHaveCount(2);
});

test('a tag-only match is visible in the result when full-text search is unavailable', async ({ page }) => {
  await page.route('**/index.json', route => route.abort());
  await page.goto(catalog + '?q=模型压缩');
  await expect(page.locator('.index-issue')).toBeVisible();
  const row = page.locator('.result[data-key="/model-inference/optimal-brain-surgeon/"]');
  await expect(row.locator('.hit-source mark')).toHaveText('模型压缩');
});

test('index fetches text on first use, restores query and supports keyboard navigation', async ({ page }) => {
  let requests = 0;
  page.on('request', request => { if (request.url().endsWith('/index.json')) requests++; });
  await page.goto(catalog);
  expect(requests).toBe(0);
  await page.keyboard.press('/');
  const query = page.locator('#query');
  await expect(query).toBeFocused();
  await query.fill('MLA');
  await expect(page.locator('#result-status')).toHaveText(/^\d+ 篇文章$/);
  await expect(page.locator('.result h2 a').first()).toHaveAttribute('href', reader + mla);
  await expect(page.locator('.result mark').first()).toHaveText(/mla/i);
  await expect(page).toHaveURL(/q=MLA/);
  expect(requests).toBe(1);
  await query.press('ArrowDown');
  await expect(page.locator('.result h2 a').first()).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(query).toBeFocused();
  await query.fill('RoPE');
  await expect(page.locator('.result h2').first()).toContainText('旋转位置编码');
  expect(requests).toBe(1);
  await page.reload();
  await expect(query).toHaveValue('RoPE');
  await page.locator('.result h2 a').first().click();
  await page.locator('[data-back]').click();
  await expect(query).toHaveValue('RoPE');
});

test('misspellings offer an opt-in correction within the current filters', async ({ page }) => {
  await page.goto(catalog + '?section=model-inference&q=Eagle3');
  const suggestion = page.locator('.correction button');
  await expect(page.locator('#query')).toHaveValue('Eagle3');
  await expect(suggestion).toHaveText('EAGLE-3');
  await suggestion.click();
  await expect(page.locator('#section')).toHaveValue('model-inference');
  await expect(page.locator('#query')).toHaveValue('EAGLE-3');
  await expect(page.locator('.result h2').first()).toContainText('DFlash');
  await page.locator('#query').fill('Eagle-2');
  await expect(page.locator('.result p mark').first()).toHaveText('EAGLE-2');
  await expect(suggestion).toBeHidden();
  await page.locator('#query').fill('Eagle-9');
  await expect(page.locator('.empty')).toBeVisible();
  await expect(suggestion).toBeHidden();
});

test('rapid filter changes leave a shareable URL for the last choice', async ({ page }) => {
  await page.goto(catalog);
  await page.locator('#section').evaluate(select => {
    for (let i = 0; i < 14; i++) {
      select.value = i % 2 ? 'math' : 'model-inference';
      select.dispatchEvent(new Event('change'));
    }
    select.value = 'papers';
    select.dispatchEvent(new Event('change'));
  });
  await expect(page.locator('.result').first()).toHaveAttribute('data-channel', 'papers');
  await expect(page).toHaveURL(/section=papers/);
  await page.reload();
  await expect(page.locator('#section')).toHaveValue('papers');
});

test('Enter waits for a pending body search and opens its best match', async ({ page }) => {
  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  await page.route('**/index.json', async route => { await waiting; await route.continue(); });
  await page.goto(catalog);
  await page.fill('#query', 'MLA');
  await page.press('#query', 'Enter');
  await expect(page.locator('#result-status')).toContainText('正在检索');
  release();
  await expect(page).toHaveURL(new RegExp(reader + mla + '$'));
});

test('filter state survives reload, with local favorites and a safe empty state', async ({ page }) => {
  await page.goto(catalog + '?section=ai-fundamentals&duration=medium&sort=shortest');
  const rows = page.locator('.result');
  const minutes = await rows.evaluateAll(items => items.map(el => Number(el.dataset.minutes)));
  expect(minutes.length).toBeGreaterThan(0);
  expect(minutes).toEqual([...minutes].sort((a, b) => a - b));
  expect(minutes.every(m => m > 5 && m <= 10)).toBe(true);
  await rows.first().locator('[data-save]').click();
  await page.click('#only-saved');
  await expect(rows).toHaveCount(1);
  await page.reload();
  await expect(rows).toHaveCount(1);
  await expect(page.locator('#only-saved')).toHaveAttribute('aria-pressed', 'true');
  await rows.first().locator('[data-save]').click();
  await expect(page.locator('.empty')).toContainText('收藏夹还是空的');
  await page.click('#reset');
  await page.fill('#query', '<b>not-an-article</b>');
  await expect(page.locator('.empty')).toContainText('没找到匹配的文章');
  await page.locator('.empty').getByRole('button', { name: 'KV Cache' }).click();
  await expect(page.locator('.empty')).toBeHidden();
  await fitsScreen(page);
});

test('a failed full-text request leaves metadata search and a working retry', async ({ page }) => {
  await page.route('**/index.json', route => route.abort(), { times: 1 });
  await page.goto(catalog + '?q=MLA');
  await expect(page.locator('.index-issue')).toBeVisible();
  await expect(page.locator('.result h2 a').first()).toHaveAttribute('href', reader + mla);
  await page.click('.index-issue button');
  await expect(page.locator('.index-issue')).toBeHidden();
  await expect(page.locator('#result-status')).not.toContainText('正在检索');
  await expect(page.locator('.index-issue')).toBeHidden();
});

test('a long outline fits alongside the article or collapses above it, with a saved return point', async ({ page }) => {
  await page.goto(quantization);
  await page.evaluate(() => window.MathJax.startup.promise);
  const toc = page.locator('.toc');
  const wide = await page.evaluate(() => matchMedia('(min-width: 1080px)').matches);
  await expect(toc).toHaveJSProperty('open', wide);
  await expect(page.locator('.post-content')).toBeInViewport();
  await page.click('.reader [data-save]');
  await page.click('[data-size="1"]');
  const size = await page.locator('.post-content').evaluate(e => getComputedStyle(e).fontSize);
  if (!wide) await toc.locator('summary').click();
  const section = toc.locator('a').nth(9);
  const id = await section.evaluate(a => decodeURIComponent(a.hash.slice(1)));
  await section.click();
  await expect(toc).toHaveJSProperty('open', wide);
  await expect.poll(() => page.evaluate(id => document.getElementById(id).getBoundingClientRect().top, id)).toBeGreaterThan(wide ? 0 : 48);
  await expect(section).toHaveAttribute('aria-current', 'location');
  await page.goto(catalog);
  await page.goto(quantization);
  await expect(page.locator('.post-content')).toHaveCSS('font-size', size);
  await expect(page.locator('.resume')).toBeVisible();
  expect(await page.locator('.resume').evaluate(a => decodeURIComponent(a.hash.slice(1)))).toBe(id);
  await fitsScreen(page);
});

test('math in the mobile section name and the saved return link keeps its typeset form', async ({ page }) => {
  const url = reader + '/ai-fundamentals/self-attention/';
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(url);
  await page.click('.reader [data-save]');
  await page.click('.toc summary');
  await page.locator('.toc a[data-title*="sqrt"]').click();
  const label = page.locator('[data-current-heading]');
  await expect(label.locator('mjx-msqrt')).toBeVisible();
  await expect(label).not.toContainText('$');
  await expect(label.locator('[tabindex]')).toHaveCount(0);
  await page.goto(catalog);
  await page.goto(url);
  const resume = page.locator('.resume');
  await expect(resume.locator('mjx-msqrt')).toBeVisible();
  await expect(resume).not.toContainText('$');
  await expect(resume.locator('[tabindex]')).toHaveCount(0);
});

test('article illustrations can be enlarged with the keyboard and dismissed without losing focus', async ({ page }) => {
  await page.goto(reader + mla);
  const source = page.locator('.post-content img').first();
  await source.focus();
  await source.press('Enter');
  const dialog = page.getByRole('dialog');
  await expect(dialog).toBeVisible();
  expect(await dialog.locator('img').getAttribute('src')).toBe(await source.evaluate(img => img.src));
  await dialog.locator('[data-zoom]').click();
  await expect(dialog.locator('.image-pane')).toHaveClass(/natural/);
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(source).toBeFocused();
});

test('browse the MTP figures with their captions, keeping arrow keys for panning when zoomed', async ({ page }) => {
  await page.goto(reader + '/model-inference/multi-token-prediction/');
  const images = page.locator('.post-content img');
  const source = images.first();
  await source.focus();
  await source.press('Space');
  const dialog = page.getByRole('dialog');
  const count = dialog.locator('[data-counter]');
  await expect(count).toHaveText('1 / 9');
  await page.keyboard.press('ArrowLeft');
  await expect(count).toHaveText('9 / 9');
  await expect(dialog.locator('.image-caption')).toHaveText(await images.last().getAttribute('alt'));
  await dialog.getByRole('button', { name: '下一张插图' }).click();
  await expect(count).toHaveText('1 / 9');
  await dialog.locator('[data-zoom]').click();
  await expect(dialog.locator('.image-pane')).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(count).toHaveText('1 / 9');
  await dialog.locator('[data-zoom]').click();
  await page.keyboard.press('ArrowRight');
  await expect(count).toHaveText('2 / 9');
  await expect(dialog.locator('img')).toHaveAttribute('alt', /候选树/);
  await expect(dialog.locator('.image-caption')).toHaveText(await images.nth(1).getAttribute('alt'));
  expect(await dialog.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  await page.keyboard.press('Escape');
  await expect(source).toBeFocused();
});

test('Word from a preview keeps the canonical URL and excludes code controls', async ({ page }) => {
  const path = '/model-inference/model-parallelism-deployment/';
  await page.goto(reader + path + '?path=serving');
  await expect(page.locator('.copy-source').first()).toBeAttached();
  const { document, files } = await downloadDocx(page);
  expect(document).toContain('https://zhangge.dev' + path);
  expect(document).not.toContain('/lab/read/');
  expect(document).not.toContain('复制代码');
  const { drawings } = await inspectDocx(page, files);
  expect(drawings.filter(image => image.name.startsWith('公式：'))).toHaveLength(3);
});

test('downloaded references use the published article and original video URLs in both views', async ({ page }) => {
  for (const prefix of ['', '/lab/read']) {
    await page.goto(prefix + '/model-inference/speculative-decoding/');
    const { files } = await downloadDocx(page);
    const links = files.get('word/_rels/document.xml.rels').toString();
    expect(links).toContain('https://zhangge.dev/model-inference/multi-token-prediction/');
    expect(links).toContain('https://zhangge.dev/model-inference/speculative-decoding/speculative-decoding-demo.mp4');
    expect(links).not.toMatch(/127\.0\.0\.1|\.pages\.dev|\/lab\/read\//);
  }
});

test('templates expose the article list, route links and text without JavaScript', async ({ browser, baseURL }) => {
  const page = await browser.newPage({ javaScriptEnabled: false, baseURL });
  try {
    await page.goto('/lab/paths/');
    await expect(page.locator('[data-path]:visible')).toHaveCount(await page.locator('[data-route]').count());
    await expect(page.locator('#pruning [data-step]')).toHaveCount(4);
    await page.goto(reader + '/ai-fundamentals/self-attention/?path=transformer');
    await expect(page.locator('.continue:visible .next-reading')).toHaveCount(2);
    await page.goto(catalog);
    await expect(page.locator('.result').first()).toBeVisible();
    await expect(page.locator('#query')).toBeHidden();
    await page.goto(reader + mla);
    await expect(page.locator('h1')).toHaveText('Multi-Head Latent Attention');
    await expect(page.locator('.post-content')).toBeVisible();
    await expect(page.locator('[data-docx-download]')).toBeHidden();
  } finally {
    await page.close();
  }
});
