import { expect, test } from '@playwright/test';

const article = '/model-inference/speculative-decoding/';

test('rejection sampling preserves the target across draft distributions and at the endpoints', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  for (const prefix of ['', '/lab/read']) {
    await page.goto(prefix + article);
    await page.evaluate(() => window.MathJax.startup.promise);
    const figure = page.locator('[data-example="sampling"]');
    const slider = figure.getByRole('slider');
    const corrected = figure.locator('[data-corrected] b');
    const naive = figure.locator('[data-naive] b');
    await expect(naive).toHaveText('52%');
    await expect(corrected).toHaveText('40%');
    await figure.getByRole('button', { name: '20%' }).click();
    await expect(naive).toHaveText('28%');
    await figure.getByRole('button', { name: '40%' }).click();
    await expect(naive).toHaveText('40%');
    await expect(figure.locator('[data-note]')).toContainText('无需补采');
    for (const [key, value] of [['Home', '0%'], ['End', '100%']]) {
      await slider.press(key);
      await expect(slider).toHaveAttribute('aria-valuetext', value);
      await expect(corrected).toHaveText('40%');
    }
    const widths = await page.locator('.post-content :is(table, figure, mjx-container[display])')
      .evaluateAll(nodes => nodes.map(el => el.scrollWidth - el.clientWidth));
    expect(Math.max(...widths)).toBeLessThanOrEqual(1);
    await expect(page.locator('.post-content video')).toHaveCount(1);
    await expect(page.locator('#拒绝采样概率合理性证明')).toHaveCount(1);
    await expect(page.locator('#投机解码技术关键sota算法 ~ ul a')).toHaveCount(3);
  }
});
