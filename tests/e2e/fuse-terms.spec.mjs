import { test, expect } from '@playwright/test';

test('classic search keeps the intended acronym and tolerates a missing letter in a longer word', async ({ page }) => {
  const pages = [
    { title: 'Multi-Head Latent Attention', content: 'MLA', permalink: '/one/' },
    { title: 'MHA', content: 'attention', permalink: '/two/' },
    { title: 'Transformer', content: 'architecture', permalink: '/three/' }
  ];
  await page.route('**/index.json', route => route.fulfill({ json: pages }));
  const loaded = page.waitForResponse('**/index.json');
  await page.goto('/search/');
  await loaded;
  const results = page.locator('#searchResults li');
  await page.fill('#searchInput', 'MLA');
  await expect(results).toHaveText(['Multi-Head Latent Attention']);
  await page.fill('#searchInput', 'Tranformer');
  await expect(results).toHaveText(['Transformer']);
});

test('classic search uses the latest input when the index arrives late', async ({ page }) => {
  let release;
  const wait = new Promise(resolve => { release = resolve; });
  await page.route('**/index.json', async route => { await wait; await route.continue(); });
  await page.goto('/search/?q=RoPE');
  const field = page.locator('#searchInput');
  await expect(field).toHaveValue('RoPE');
  await field.fill('MLA');
  await expect(page).toHaveURL(/q=MLA/);
  await expect(page.locator('#search-status')).toContainText('正在加载');
  release();
  const first = page.locator('#searchResults a').first();
  await expect(first).toHaveAccessibleName('Multi-Head Latent Attention');
  await field.press('ArrowDown');
  await expect(first).toBeFocused();
  await first.press('ArrowUp');
  await expect(field).toBeFocused();
  await field.press('Escape');
  await expect(field).toHaveValue('');
  await expect(page.locator('#searchResults li')).toHaveCount(0);
});

test('index failure can be retried without losing the query or confusing it with no matches', async ({ page, baseURL }) => {
  let fail = true;
  await page.route('**/index.json', route => fail ? route.fulfill({ status: 503, body: 'Unavailable' }) : route.continue());
  await page.goto('/search/?q=MLA');
  const status = page.locator('#search-status');
  await expect(status).toContainText('无法加载');
  fail = false;
  await page.click('#search-retry');
  await expect(page.locator('#searchInput')).toHaveValue('MLA');
  await expect(page.locator('#searchResults li').first()).toHaveText('Multi-Head Latent Attention');
  await page.fill('#searchInput', 'absent-keyword-273');
  await expect(status).toContainText('没有找到结果');
  await expect(page.locator('#search-retry')).toBeHidden();
  await page.fill('#searchInput', 'MLA');
  await page.press('#searchInput', 'Enter');
  await expect(page).toHaveURL(new URL('/ai-fundamentals/multi-head-latent-attention/', baseURL).href);
});
