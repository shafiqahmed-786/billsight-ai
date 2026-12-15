// Browser smoke test (optional). Needs: npm i playwright && npx playwright install chromium
// Run with the app already started:  python app.py   then   node tests/ui/ui_smoke.js
// Uses the 5000-series port below; change BASE if you run the app elsewhere.
const BASE = process.env.BASE_URL || 'http://127.0.0.1:5000/';
require('fs').mkdirSync('tests/ui/out', { recursive: true });
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
  const errors = [];
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.goto(BASE);
  await page.waitForFunction(() => document.querySelectorAll('#sampleSelect option').length > 5);
  await page.screenshot({ path: 'tests/ui/out/shot1_empty.png' });
  console.log('chips:', await page.$$eval('#engineChips .chip', els => els.map(e => e.textContent)));

  // photo with a deliberate wrong total tax
  await page.selectOption('#sampleSelect', 'img16_modern_photo_wrong_total_tax.jpg');
  await page.click('#sampleBtn');
  await page.waitForSelector('#result:not([hidden])', { timeout: 90000 });
  console.log('verdict:', (await page.textContent('#verdict')).replace(/\s+/g, ' ').slice(0, 220));
  await page.screenshot({ path: 'tests/ui/out/shot2_overview.png' });
  await page.click('.tab:has-text("Line items")'); await page.screenshot({ path: 'tests/ui/out/shot3_items.png' });
  await page.click('.tab:has-text("Taxes")'); await page.waitForTimeout(300); await page.screenshot({ path: 'tests/ui/out/shot4_totals.png' });
  await page.click('.tab:has-text("Checks")'); await page.screenshot({ path: 'tests/ui/out/shot5_checks.png', fullPage: true });

  // edit: change grand total and confirm validation updates
  await page.click('.tab:has-text("Taxes")');
  const before = await page.textContent('#verdict .stamp');
  const gt = await page.inputValue('#f-grand_total');
  await page.fill('#f-taxes\\.total_tax', '7225.20');  // the one wrong figure on this invoice
  await page.waitForTimeout(1500);
  console.log('stamp before:', before.replace(/\s+/g, ' '), '| after:', (await page.textContent('#verdict .stamp')).replace(/\s+/g, ' '), '| edited badge:', (await page.textContent('#verdict')).includes('edited by you'));
  await page.screenshot({ path: 'tests/ui/out/shot6_after_edit.png' });

  // downloads
  for (const [id, ext] of [['#exportJson', 'json'], ['#exportCsv', 'csv'], ['#exportXlsx', 'xlsx']]) {
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click(id)]);
    console.log('download', ext, '->', dl.suggestedFilename());
  }
  // multi-page pdf
  await page.click('#resetBtn');
  await page.selectOption('#sampleSelect', 'inv06_modern_digital_multipage.pdf'); await page.click('#sampleBtn');
  await page.waitForSelector('#result:not([hidden])', { timeout: 30000 });
  console.log('pages label:', await page.textContent('#pageLabel'));
  await page.click('#nextPage'); console.log('after next:', await page.textContent('#pageLabel'));
  await page.screenshot({ path: 'tests/ui/out/shot7_multipage.png' });
  // error path: upload invalid file via input
  await page.click('#resetBtn');
  await page.setInputFiles('#fileInput', { name: 'bad.pdf', mimeType: 'application/pdf', buffer: Buffer.from('not really a pdf') });
  await page.waitForSelector('#errorBox:not([hidden])'); console.log('error shown:', await page.textContent('#errorText'));
  // narrow viewport
  await page.setViewportSize({ width: 600, height: 900 }); await page.click('#errorReset'); await page.screenshot({ path: 'tests/ui/out/shot8_mobile.png', fullPage: true });
  console.log('JS errors:', errors);
  await browser.close();
})().catch(e => { console.error('TEST FAILED', e); process.exit(1); });
