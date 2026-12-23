import { test, expect } from '@playwright/test';

test('page two identifies itself, keeps the base feed and excludes utility pages from the sitemap', async ({ page }) => {
  await page.goto('/posts/');
  const result = await page.evaluate(async () => {
    const load = async (url, type) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error('Unavailable ' + url);
      return new DOMParser().parseFromString(await response.text(), type);
    };
    const map = await load('/sitemap.xml', 'application/xml');
    const paths = [...map.querySelectorAll('url > loc')].map(el => new URL(el.textContent).pathname);
    const lists = [];
    for (const path of ['/', '/posts/', '/model-inference/', '/categories/模型推理/', '/tags/模型推理/']) {
      const base = await load(path, 'text/html');
      const url = path + 'page/2/';
      const next = await load(url, 'text/html');
      const feed = doc => doc.querySelector('link[type="application/rss+xml"]').getAttribute('href');
      const articles = doc => [...doc.querySelectorAll('.entry-link')].map(a => a.getAttribute('href'));
      lists.push({
        url, first: articles(base), second: articles(next),
        canonical: decodeURI(next.querySelector('link[rel="canonical"]').href),
        share: decodeURI(next.querySelector('[property="og:url"]').content),
        title: next.title, firstFeed: feed(base), secondFeed: feed(next)
      });
    }
    return { paths, lists };
  });
  expect(result.paths).toContain('/posts/');
  expect(result.paths).not.toContain('/todo/');
  expect(result.paths).not.toContain('/search/');
  for (const list of result.lists) {
    expect(list.canonical).toBe('https://zhangge.dev' + list.url);
    expect(list.share).toBe(list.canonical);
    expect(list.title).toContain('第 2 页');
    expect(list.firstFeed).toBe(list.secondFeed);
    expect(list.second.length).toBeGreaterThan(0);
    expect(list.second.some(url => list.first.includes(url))).toBe(false);
  }
});

test('the YOCO article and its tag have distinct titles and useful summaries', async ({ page }) => {
  await page.goto('/papers/yoco/');
  const title = await page.title();
  await page.goto('/tags/yoco/');
  expect(await page.title()).not.toBe(title);
  await expect(page).toHaveTitle(/^标签 · YOCO /);
  const summary = await page.locator('meta[name="description"]').getAttribute('content');
  expect(summary).toContain('标签「YOCO」');
  await expect(page.locator('[property="og:description"]')).toHaveAttribute('content', summary);
  await expect(page.locator('[name="twitter:description"]')).toHaveAttribute('content', summary);
});

test('the archive feed follows all archive pages while the root feed keeps site updates', async ({ page }) => {
  await page.goto('/posts/');
  await expect(page.locator('.archive-heading a[type="application/rss+xml"]')).toHaveAttribute('href', '/posts/index.xml');
  const report = await page.evaluate(async () => {
    const load = async (path, type) => {
      const response = await fetch(path);
      if (!response.ok) throw new Error('Unavailable ' + path);
      return new DOMParser().parseFromString(await response.text(), type);
    };
    const pages = new Set(['/posts/']);
    for (const link of document.querySelectorAll('.pagination-numbered a')) pages.add(link.pathname);
    const articles = [];
    for (const path of pages) {
      const doc = path === '/posts/' ? document : await load(path, 'text/html');
      for (const entry of doc.querySelectorAll('.article-feed-entry a.entry-link')) {
        articles.push(new URL(entry.getAttribute('href'), location.href).pathname);
      }
    }
    const feed = async path => {
      const xml = await load(path, 'application/xml');
      const node = selector => xml.querySelector(selector).textContent;
      return {
        site: node('channel > link'),
        image: node('image > link'),
        items: [...xml.querySelectorAll('item > link')].map(link => new URL(link.textContent).pathname)
      };
    };
    return { articles, archive: await feed('/posts/index.xml'), site: await feed('/index.xml') };
  });
  expect(report.articles.length).toBeGreaterThan(0);
  expect(report.archive.items).toEqual(report.articles);
  expect(report.site.items).toEqual(expect.arrayContaining([...report.articles, '/about/', '/todo/']));
  for (const feed of [report.site, report.archive]) {
    expect(feed.image).toBe(feed.site);
    expect(new Set(feed.items).size).toBe(feed.items.length);
  }
});
