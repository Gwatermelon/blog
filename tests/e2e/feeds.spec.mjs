import { test, expect } from '@playwright/test';

test('the archive feed follows all archive pages while the root feed keeps site updates', async ({ page }) => {
  await page.goto('/posts/');
  await expect(page.locator('.archive-heading a')).toHaveAttribute('href', '/posts/index.xml');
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
