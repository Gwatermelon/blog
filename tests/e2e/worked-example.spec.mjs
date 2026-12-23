import { expect, test } from '@playwright/test';

const article = '/model-inference/speculative-decoding/';

test('Medusa separates the two is nodes in both reading layouts', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  for (const prefix of ['', '/lab/read']) {
    await page.goto(prefix + '/model-inference/multi-token-prediction/#树形注意力机制');
    const mask = page.locator('[data-example="tree"]');
    const rows = mask.getByRole('button');
    await expect(rows).toHaveCount(8);
    await expect(rows.nth(2)).toHaveAccessibleName('3 is，可见列 1、3');
    await expect(rows.nth(3)).toHaveAccessibleName("4 '（撇号），可见列 1、4");
    await expect(rows.nth(5)).toHaveAccessibleName('6 is，可见列 2、6');
    await expect(mask.locator('[data-path-label]')).toHaveText('前缀 → 1 It → 3 is');
    await rows.nth(5).click();
    await expect(rows.nth(5)).toHaveAttribute('aria-pressed', 'true');
    await expect(rows.nth(2)).toHaveAttribute('aria-pressed', 'false');
    await expect(mask.locator('[data-path-label]')).toHaveText('前缀 → 2 I → 6 is');
    await expect(mask.locator('[data-note]')).toContainText('第 6 行只读第 2、6 列');
    await rows.first().press('Enter');
    await expect(mask.locator('[data-path-label]')).toHaveText('前缀 → 1 It');
    await expect(mask.locator('button[aria-pressed=true] i.in-path')).toHaveCount(1);
    expect(await mask.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  }
});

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
