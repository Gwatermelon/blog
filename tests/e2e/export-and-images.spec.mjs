import fs from 'node:fs';
import { expect, test } from '@playwright/test';
import { downloadDocx, inspectDocx } from '../helpers/docx.mjs';

test('Word preserves every formula and original image in the speculative decoding article', async ({ page }, testInfo) => {
  test.setTimeout(60_000);
  await page.goto('/model-inference/speculative-decoding/');
  await page.waitForFunction(() => Boolean(window.MathJax?.startup?.promise));
  await page.evaluate(() => window.MathJax.startup.promise);
  const expected = await page.locator('.post-content').evaluate(content => ({
    formulas: content.querySelectorAll('mjx-container').length,
    images: [...content.querySelectorAll('img')].map(img => ({ name: img.alt, width: Number(img.getAttribute('width')), height: Number(img.getAttribute('height')) }))
  }));
  expect(expected.formulas).toBeGreaterThan(30);
  const { files } = await downloadDocx(page);
  const { drawings } = await inspectDocx(page, files);
  expect(drawings.filter(image => image.name.startsWith('公式：'))).toHaveLength(expected.formulas);
  expect(drawings).toHaveLength(expected.formulas + expected.images.length);
  for (const drawing of drawings) {
    expect(files.has(drawing.target)).toBe(true);
    expect(drawing.width).toBeGreaterThan(0);
    expect(drawing.height).toBeGreaterThan(0);
  }
  const formulas = drawings.filter(image => image.name.startsWith('公式：'));
  const pixels = await page.evaluate(async images => {
    const results = [];
    for (const bytes of images) {
      const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: 'image/png' }));
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
      results.push(rgba.filter((value, index) => index % 4 === 3 && value > 0).length);
      bitmap.close();
    }
    return results;
  }, formulas.map(image => [...files.get(image.target)]));
  expect(pixels.every(count => count > 0)).toBe(true);
  // Keep representative generated formula images available for visual QA.
  const sample = formulas.find(image => image.name.includes('p_{\\mathrm{residual}}'));
  expect(sample).toBeTruthy();
  fs.writeFileSync(testInfo.outputPath('formula-residual.png'), files.get(sample.target));
  for (const image of expected.images) {
    const drawing = drawings.find(drawing => drawing.name === image.name);
    expect(drawing.width / drawing.height).toBeCloseTo(image.width / image.height, 3);
  }
  expect(await page.locator('.post-content mjx-container[jax="CHTML"]').count()).toBe(expected.formulas);
});

for (const slug of ['optimal-brain-surgeon', 'awq-activation-aware-weight-quantization']) {
  test(`Word preserves all formulas in ${slug}`, async ({ page }) => {
    await page.goto(`/model-inference/${slug}/`);
    await page.evaluate(() => window.MathJax.startup.promise);
    const count = await page.locator('.post-content mjx-container').count();
    expect(count).toBeGreaterThan(30);
    const { files } = await downloadDocx(page);
    const { drawings } = await inspectDocx(page, files);
    expect(drawings.filter(image => image.name.startsWith('公式：'))).toHaveLength(count);
  });
}

test('Word keeps inline, table and display formulas and restarts independent lists', async ({ page }) => {
  await page.goto('/model-inference/optimal-brain-surgeon/');
  await page.evaluate(async () => {
    await window.MathJax.startup.promise;
    const content = document.querySelector('.post-content');
    window.MathJax.typesetClear([content]);
    content.innerHTML = '<p>Before $x^2$ after</p><div>$$\\frac{a}{b}$$</div><table><tr><td>$\\sqrt{x}$</td></tr></table><ol><li>First</li><li>Second<ul><li>Nested</li></ul></li></ol><ol start="3"><li>Third</li></ol>';
    await window.MathJax.typesetPromise([content]);
  });
  const { files, document } = await downloadDocx(page);
  const structure = await inspectDocx(page, files);
  expect(structure.drawings).toHaveLength(3);
  expect(structure.tables).toBe(1);
  expect(structure.listIds[0]).toBe(structure.listIds[1]);
  expect(new Set(structure.listIds).size).toBe(3);
  expect(files.get('word/numbering.xml').toString()).toContain('<w:startOverride w:val="3"/>');
  expect(document).toMatch(/Before [\s\S]*<w:drawing>[\s\S]* after/);
  expect(document).toMatch(/<w:tbl>[\s\S]*<w:drawing>/);
});

test('Word reserves space for formulas in mHC and keeps its row and column spans', async ({ page }) => {
  await page.goto('/ai-fundamentals/manifold-constrained-hyper-connections/');
  await page.evaluate(() => window.MathJax.startup.promise);
  const original = await page.locator('.post-content table mjx-container').count();
  expect(original).toBe(32);
  const { document } = await downloadDocx(page);
  expect(document).toContain('<w:pStyle w:val="Heading2"/><w:keepNext/><w:keepLines/>');
  const tables = await page.evaluate(text => {
    const doc = new DOMParser().parseFromString(text, 'application/xml');
    const all = (parent, name) => [...parent.getElementsByTagName('w:' + name)];
    const attr = (parent, name) => Number(all(parent, name)[0].getAttribute('w:w'));
    return all(doc, 'tbl').map(table => {
      const grid = all(table, 'gridCol').map(col => Number(col.getAttribute('w:w')));
      const widths = all(table, 'tr').map(row =>
        all(row, 'tc').reduce((sum, cell) => sum + attr(cell, 'tcW'), 0));
      const cells = all(table, 'tc');
      return {
        grid, widths, total: attr(table, 'tblW'),
        vertical: all(table, 'vMerge').map(m => m.getAttribute('w:val')),
        spans: all(table, 'gridSpan').map(span => span.getAttribute('w:val')),
        drawings: all(table, 'drawing').length,
        fits: cells.every(cell => [...cell.getElementsByTagName('wp:extent')]
          .every(extent => Number(extent.getAttribute('cx')) <= (attr(cell, 'tcW') - 180) * 635))
      };
    });
  }, document);
  expect(tables.map(t => t.grid.length)).toEqual([4, 6]);
  expect(tables[0].vertical).toEqual(['restart', 'continue', 'restart', ...Array(5).fill('continue')]);
  expect(tables[1].spans).toEqual(['3']);
  expect(tables.reduce((n, t) => n + t.drawings, 0)).toBe(original);
  for (const table of tables) {
    expect(table.total).toBe(10080);
    expect(table.grid.reduce((a, b) => a + b)).toBe(table.total);
    expect(table.widths.every(w => w === table.total)).toBe(true);
    expect(table.fits).toBe(true);
  }
});

test('the demo keeps its aspect ratio, defers the MP4 and supports seeking', async ({ page }) => {
  const requests = [];
  page.on('request', request => {
    if (new URL(request.url()).pathname.endsWith('.mp4')) requests.push(request.url());
  });
  await page.goto('/model-inference/speculative-decoding/');
  const video = page.locator('.post-content video').first();
  await video.scrollIntoViewIfNeeded();
  await expect(video).toHaveAttribute('preload', 'none');
  const info = await video.evaluate(async el => {
    const frame = new Image();
    frame.src = el.poster;
    await frame.decode();
    return {
      natural: [frame.naturalWidth, frame.naturalHeight],
      size: [el.width, el.height],
      src: el.querySelector('source').src
    };
  });
  expect(info.size).toEqual(info.natural);
  expect(requests).toEqual([]);
  const head = await page.request.head(info.src);
  expect(head.headers()['content-type']).toBe('video/mp4');
  const size = Number(head.headers()['content-length']);
  expect(size).toBeGreaterThan(8);
  const first = await page.request.get(info.src, { headers: { Range: 'bytes=0-7' } });
  expect(first.status()).toBe(206);
  expect(first.headers()['content-range']).toBe('bytes 0-7/' + size);
  expect((await first.body()).subarray(4).toString()).toBe('ftyp');
  const last = await page.request.get(info.src, { headers: { Range: 'bytes=-5' } });
  expect((await last.body()).length).toBe(5);
  const invalid = await page.request.get(info.src, { headers: { Range: 'bytes=' + size + '-' } });
  expect(invalid.status()).toBe(416);
});

test('article images reserve space and offer working responsive variants', async ({ page }) => {
  await page.goto('/model-inference/speculative-decoding/');
  const images = await page.locator('.post-content img').evaluateAll(images => images.map(image => ({
    width: Number(image.getAttribute('width')), height: Number(image.getAttribute('height')), srcset: image.srcset,
    renderedWidth: image.getBoundingClientRect().width, renderedHeight: image.getBoundingClientRect().height
  })));
  expect(images).toHaveLength(5);
  for (const image of images) {
    expect(image.width).toBeGreaterThan(0);
    expect(image.height).toBeGreaterThan(0);
    expect(image.renderedWidth / image.renderedHeight).toBeCloseTo(image.width / image.height, 2);
    for (const candidate of image.srcset.split(',').filter(Boolean)) {
      const response = await page.request.get(candidate.trim().split(/\s+/)[0]);
      expect(response.ok()).toBe(true);
    }
  }
  expect(images.some(image => image.srcset.includes('480w'))).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1)).toBe(true);
});

test('Multi-token Prediction images load without waiting for scrolling', async ({ page }) => {
  await page.goto('/model-inference/multi-token-prediction/');
  const images = page.locator('.post-content img');
  await expect(images).toHaveCount(9);
  await expect.poll(async () => images.evaluateAll(items => items.every(image => image.complete && image.naturalWidth > 0))).toBe(true);
  const states = await images.evaluateAll(items => items.map(image => ({
    alt: image.alt.trim(),
    loading: image.loading,
    currentSrc: image.currentSrc,
    naturalWidth: image.naturalWidth
  })));
  expect(states.every(image => image.alt && !/\.(?:png|jpe?g|webp)$/i.test(image.alt))).toBe(true);
  expect(new Set(states.map(image => image.alt)).size).toBe(states.length);
  expect(states.every(image => image.loading === 'eager')).toBe(true);
  expect(states.every(image => image.currentSrc.length > 0 && image.naturalWidth > 0)).toBe(true);
});

test('Virtual Width Network images load without waiting for scrolling', async ({ page }) => {
  await page.goto('/ai-fundamentals/virtual-width-network/');
  const images = page.locator('.post-content img');
  await expect(images).toHaveCount(2);
  await expect.poll(async () => images.evaluateAll(items => items.every(image => image.complete && image.naturalWidth > 0))).toBe(true);
  const states = await images.evaluateAll(items => items.map(image => ({
    loading: image.loading,
    currentSrc: image.currentSrc,
    naturalWidth: image.naturalWidth
  })));
  expect(states.every(image => image.loading === 'eager')).toBe(true);
  expect(states.every(image => image.currentSrc.length > 0 && image.naturalWidth > 0)).toBe(true);
});

test('Word reports unavailable math instead of silently exporting incomplete content', async ({ page }) => {
  await page.route('**/mathjax@3.2.2/**', route => route.abort());
  await page.goto('/model-inference/optimal-brain-surgeon/');
  await page.locator('[data-docx-download]').click();
  await expect(page.locator('[data-docx-download-status]')).toContainText('公式尚未加载完成');
  await expect(page.locator('[data-docx-download]')).toBeEnabled();
});

test('Word preserves the numbered MLA equations without changing the on-page labels', async ({ page }) => {
  await page.goto('/ai-fundamentals/multi-head-latent-attention/');
  await page.evaluate(() => window.MathJax.startup.promise);
  const formulas = page.locator('.post-content mjx-container[jax="CHTML"]');
  const count = await formulas.count();
  const labels = page.locator('.post-content [id^="mjx-eqn:"]');
  const before = await labels.evaluateAll(list => list.map(el => el.id));
  expect(before).toHaveLength(9);
  const { files } = await downloadDocx(page);
  const { drawings } = await inspectDocx(page, files);
  expect(drawings.filter(d => d.name.startsWith('公式：'))).toHaveLength(count);
  const tagged = drawings.filter(d => d.name.includes('\\tag{'));
  expect(tagged.map(d => d.name.match(/\\tag\{(\d+)\}/)[1])).toEqual(['9', '10', '11', '14', '15', '16', '17', '18', '19']);
  for (const d of tagged) {
    const png = files.get(d.target);
    expect(png.toString('ascii', 1, 4)).toBe('PNG');
    expect(png.readUInt32BE(16)).toBeGreaterThan(100);
    expect(png.readUInt32BE(20)).toBeGreaterThan(10);
  }
  await expect(formulas).toHaveCount(count);
  expect(await labels.evaluateAll(list => list.map(el => el.id))).toEqual(before);
});

test('Word reports a failed original image, then retries with every illustration in reading order', async ({ page }) => {
  await page.goto('/model-inference/multi-token-prediction/');
  const expected = await page.locator('.post-content img').evaluateAll(imgs => imgs.map(img => img.alt));
  const button = page.locator('[data-docx-download]');
  let downloads = 0;
  page.on('download', () => downloads++);
  await page.route('**/medusa-tree-attention-mask.png', route => route.fulfill({ status: 503 }), { times: 1 });
  await button.click();
  await expect(page.locator('[data-docx-download-status]')).toContainText('HTTP 503');
  await expect(button).toBeEnabled();
  expect(downloads).toBe(0);
  const { files } = await downloadDocx(page);
  const { drawings } = await inspectDocx(page, files);
  expect(drawings.filter(d => !d.name.startsWith('公式：')).map(d => d.name)).toEqual(expected);
  expect(downloads).toBe(1);
});
