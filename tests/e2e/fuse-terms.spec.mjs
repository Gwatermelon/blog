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
