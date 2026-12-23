import { test, expect } from '@playwright/test';

test('classic home keeps search, articles and all categories in reach on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.locator('h1')).toHaveText('最新文章');
  await expect(page.locator('.compact-search')).toBeInViewport({ ratio: 1 });
  await expect(page.locator('.home-feed .post-entry h2').first()).toBeInViewport({ ratio: 1 });
  const order = await page.evaluate(() => {
    const top = selector => document.querySelector(selector).getBoundingClientRect().top;
    return top('.post-entry') < top('.github-contributions');
  });
  expect(order).toBe(true);
  const menu = page.locator('.compact-nav summary');
  await menu.click();
  await expect(page.locator('.compact-nav li a')).toHaveCount(await page.locator('#menu li a').count() - 1);
  await expect(page.locator('.compact-nav a[href="/about/"]')).toBeInViewport();
  await page.keyboard.press('Escape');
  await expect(page.locator('.compact-nav details')).toHaveJSProperty('open', false);
  await expect(menu).toBeFocused();
  await page.locator('.compact-search').click();
  await expect(page).toHaveURL(/\/search\/$/);
});

test('classic outline starts compact before typesetting and opens as a desktop sidebar', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/model-inference/model-quantization-fundamentals/');
  const toc = page.locator('.post-single > .toc');
  await expect(toc).toHaveJSProperty('open', false);
  await expect(page.locator('.post-content')).toBeInViewport();
  await toc.locator('summary').click();
  await expect(toc.locator('a').first()).toBeVisible();
  expect(await toc.locator('a').count()).toBeGreaterThan(40);
  await toc.locator('summary').click();
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(toc).toHaveJSProperty('open', true);
  await expect(toc).toHaveCSS('position', 'fixed');
  await expect(toc.locator('[aria-current="location"]')).toHaveCount(1);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(toc).toHaveJSProperty('open', false);
});

test('the return-to-top link stays out of the article column on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/model-inference/model-quantization-fundamentals/');
  await page.evaluate(() => scrollTo(0, 1980));
  const link = page.getByRole('link', { name: '返回顶部' });
  await expect(link).toBeVisible();
  for (const width of [320, 390, 768]) {
    await page.setViewportSize({ width, height: 844 });
    const text = await page.locator('.post-content').boundingBox();
    const button = await link.boundingBox();
    expect(text.width).toBeGreaterThanOrEqual(Math.min(332, width - 58));
    expect(button.width).toBeGreaterThanOrEqual(24);
    expect(button.x).toBeGreaterThanOrEqual(text.x + text.width);
    expect(button.x + button.width).toBeLessThanOrEqual(width);
  }
  await link.click();
  await expect.poll(() => page.evaluate(() => scrollY)).toBe(0);
});
