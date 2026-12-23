import { expect, test } from '@playwright/test';

test('article outlines match their target headings before MathJax runs', async ({ page }) => {
  await page.goto('/');
  const report = await page.evaluate(async () => {
    const records = await (await fetch('/index.json')).json();
    const text = node => node?.textContent.replace(/\s+/g, ' ').trim();
    const errors = [];
    let count = 0;
    for (const record of records) {
      const path = new URL(record.permalink, location.href).pathname;
      const html = await (await fetch(path)).text();
      const doc = new DOMParser().parseFromString(html, 'text/html');
      doc.querySelectorAll('.post-content .anchor').forEach(a => a.remove());
      for (const link of doc.querySelectorAll('.toc a[href^="#"]')) {
        const id = decodeURIComponent(link.getAttribute('href').slice(1));
        const heading = doc.getElementById(id);
        if (!heading || text(link) !== text(heading)) errors.push([path, id, text(link), text(heading)]);
        count++;
      }
    }
    return { count, errors };
  });
  expect(report.count).toBeGreaterThan(0);
  expect(report.errors).toEqual([]);
});

test('inline math survives Markdown emphasis and smart punctuation', async ({ page }) => {
  const cases = [
    ['/papers/yoco/', ['X^{L/2}_N', 'x_{N+1}']],
    ['/papers/yarn/', ["[x'_0,x'_1,x'_2,\\ldots,x'_{15}]", '14.3\\%']],
    ['/ai-fundamentals/tokenizer-algorithms/', ['P(x) = \\prod_{i=1}^{n} P(x_i)']]
  ];
  for (const [path, expected] of cases) {
    await page.goto(path);
    const formulas = await page.locator('.post-content').evaluate(async content => {
      await window.MathJax.startup.promise;
      return window.MathJax.startup.document.getMathItemsWithin(content).map(item => item.math.trim());
    });
    expect(formulas, path).toEqual(expect.arrayContaining(expected));
    await expect(page.locator('.post-content mjx-merror')).toHaveCount(0);
  }
  await page.goto('/papers/yoco/');
  await expect(page.locator('h3[id="1p--d-跨机传输量暴降-l-倍"]')).toHaveCount(1);
});

test('wide numbered and inline equations scroll locally on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 720 });
  for (const slug of ['multi-head-latent-attention', 'softmax-optimization']) {
    await page.goto('/ai-fundamentals/' + slug + '/');
    const result = await page.evaluate(async () => {
      await window.MathJax.startup.promise;
      await document.fonts.ready;
      const math = [...document.querySelectorAll('.post-content mjx-container')];
      const wide = math.filter(el => el.scrollWidth > el.clientWidth + 2);
      return {
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        canScroll: wide.some(el => {
          el.scrollLeft = el.scrollWidth;
          return el.scrollLeft > 0;
        })
      };
    });
    expect(result.overflow, slug).toBeLessThanOrEqual(1);
    expect(result.canScroll, slug).toBe(true);
    const shortMath = page.locator('.post-content mjx-container:not([display])');
    const falseScrollers = await shortMath.evaluateAll(items =>
      items.filter(el => el.clientWidth && el.querySelector('mjx-math')?.scrollWidth <= el.clientWidth &&
        el.scrollWidth > el.clientWidth + 2).length);
    expect(falseScrollers, slug).toBe(0);
  }
});

test('the overflow cue follows the visible portion of a wide formula', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 720 });
  await page.goto('/ai-fundamentals/multi-head-latent-attention/');
  const equation = page.locator('mjx-container[display][data-overflow]').first();
  await expect(equation).toHaveAttribute('data-overflow', 'right');
  await equation.evaluate(el => { el.scrollLeft = el.scrollWidth; });
  await expect(equation).toHaveAttribute('data-overflow', 'left');
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(page.locator('.post-content mjx-container[data-overflow]')).toHaveCount(0);
});
