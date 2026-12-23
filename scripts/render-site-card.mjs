// Run only when deliberately refreshing the checked-in card. The blog build
// itself needs neither Chromium nor a system font with CJK coverage.
import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const directory = new URL('../static/images/cards/', import.meta.url);
const output = fileURLToPath(new URL('site-card.png', directory));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, locale: 'zh-CN' });
  await page.goto(new URL('./site-card.html', import.meta.url).href);
  await page.evaluate(() => document.fonts.ready);
  const card = page.locator('main');
  await mkdir(directory, { recursive: true });
  await card.screenshot({ path: output });
  console.log(output);
} finally {
  await browser.close();
}
