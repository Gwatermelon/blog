import { test, expect } from '@playwright/test';

test('the compact archive links to a topic and both continuations of a shared article', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  await page.goto('/');
  const shortcut = page.locator('.feed-heading .topics-link');
  await expect(shortcut).toBeInViewport({ ratio: 1 });
  await shortcut.click();
  await expect(page).toHaveURL(/\/posts\/#topics$/);
  await expect(page.locator('#topics-heading')).toBeInViewport();
  const cache = page.locator('#topic-cache');
  await cache.locator('summary').click();
  await expect(page).toHaveURL(/#topic-cache$/);
  await page.reload();
  await expect(cache).toHaveJSProperty('open', true);
  await cache.locator('li a').first().click();
  await expect(page).toHaveURL(/\/ai-fundamentals\/self-attention\/$/);
  const trails = page.getByRole('navigation', { name: '按专题继续阅读' });
  await expect(trails.locator('.trail-next')).toHaveCount(2);
  await expect(trails.locator('.trail-next').nth(1)).toHaveAttribute('href', '/ai-fundamentals/softmax-optimization/');
  await trails.locator('.trail-next').first().click();
  await expect(page).toHaveURL(/\/mistral-sliding-window-attention\/$/);
  await trails.locator('.trail-topic').click();
  await expect(cache).toHaveJSProperty('open', true);
  await expect(cache.locator('summary')).toBeInViewport();
  await cache.locator('summary').click();
  await expect(page).toHaveURL(/#topics$/);
});

test('every topic has stable article URLs, a next step and a way back', async ({ page }) => {
  await page.goto('/posts/');
  const result = await page.evaluate(async () => {
    const lists = [...document.querySelectorAll('#topics details')];
    const tracks = lists.map(item => [...item.querySelectorAll('li a')].map(a => a.pathname));
    const errors = [];
    const pages = new Set(tracks.flat());
    const content = new Map();
    await Promise.all([...pages].map(async path => {
      const response = await fetch(path);
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      if (!response.ok || !doc.querySelector('.post-content')) errors.push(path);
      content.set(path, doc);
    }));
    for (const [i, steps] of tracks.entries()) {
      for (const [j, path] of steps.entries()) {
        const links = [...content.get(path).querySelectorAll('.trail-topic')];
        const target = links.find(a => a.hash === '#' + lists[i].id);
        const next = target?.parentElement.querySelector('.trail-next');
        if (!target || target.pathname !== '/posts/' || !next || next.pathname !== steps[(j + 1) % steps.length]) {
          errors.push([path, lists[i].id]);
        }
      }
    }
    return { errors, count: lists.length, total: tracks.flat().length, articles: pages.size };
  });
  expect(result.errors).toEqual([]);
  expect(result.count).toBeGreaterThanOrEqual(9);
  expect(result.total).toBeGreaterThanOrEqual(36);
  expect(result.articles).toBeGreaterThanOrEqual(34);
});

test('the compact topics stay usable when scripting is off', async ({ browser, baseURL }) => {
  const page = await browser.newPage({ baseURL, javaScriptEnabled: false, viewport: { width: 320, height: 720 } });
  try {
    await page.goto('/posts/page/2/');
    await page.locator('.topics-link').click();
    const path = page.locator('#topic-pruning');
    await path.locator('summary').press('Enter');
    await expect(path.locator('li')).toHaveCount(4);
    await path.locator('li a').last().click();
    const recap = page.locator('.trail-next');
    await expect(recap).toContainText('回看第一篇');
    await expect(recap).toHaveAttribute('href', '/math/taylor-series/');
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
  } finally {
    await page.close();
  }
});
