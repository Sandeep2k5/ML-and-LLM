/* Screenshot steps of a lesson so you can look at them.
 *
 *   node tools/shot.mjs 02-llm/05-self-attention 1 5 12
 *   node tools/shot.mjs 02-llm/05-self-attention all
 *   node tools/shot.mjs 02-llm/05-self-attention 1 9 --dark
 *   node tools/shot.mjs 02-llm/05-self-attention 3 --stage   # stage only, 1000x600
 *
 * Files land in .shots/ (gitignored). Open them with the Read tool.
 */
import path from 'node:path';
import { loadPlaywright, launch, normalizeDir, lessonUrl, slug, ensureDir, ROOT, C } from './lib.mjs';

const argv = process.argv.slice(2);
const dark = argv.includes('--dark');
const stageOnly = argv.includes('--stage');
const rest = argv.filter((a) => !a.startsWith('--'));
if (!rest.length) {
  console.error('usage: node tools/shot.mjs <lessonDir> [step...|all] [--dark] [--stage]');
  process.exit(2);
}
const rel = normalizeDir(rest[0]);
let steps = rest.slice(1);

const pw = loadPlaywright();
const browser = await launch(pw);
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 1,
  colorScheme: dark ? 'dark' : 'light',
  reducedMotion: 'reduce'
});
const page = await context.newPage();
page.on('pageerror', (e) => console.log(C.red('  page error: ') + e.message));

await page.goto(lessonUrl(rel), { waitUntil: 'load' });
const total = await page.evaluate(() => {
  const m = (document.querySelector('#lv-count') || {}).textContent || '';
  return +(m.match(/\/\s*(\d+)/) || [0, 0])[1];
});
if (!steps.length) steps = ['1'];
if (steps.length === 1 && steps[0] === 'all') {
  steps = Array.from({ length: total }, (_, i) => String(i + 1));
}

const outDir = ensureDir(path.join(ROOT, '.shots'));
console.log(`${C.bold(rel)} — ${total} steps, shooting ${steps.join(', ')}${dark ? ' (dark)' : ''}`);

for (const s of steps) {
  const n = parseInt(s, 10);
  if (!(n >= 1 && n <= total)) { console.log(C.yellow(`  skip step ${s} (lesson has ${total})`)); continue; }
  await page.evaluate((i) => { location.hash = '#' + i; }, n);
  await page.waitForTimeout(650);
  const name = `${slug(rel)}-step${String(n).padStart(2, '0')}${dark ? '-dark' : ''}.png`;
  const file = path.join(outDir, name);
  if (stageOnly) {
    await page.$eval('.lv-stage-wrap', (el) => {
      el.style.width = '1000px'; el.style.height = '600px';
      el.style.maxWidth = 'none'; el.style.aspectRatio = 'auto';
      const st = el.querySelector('.lv-stage');
      st.style.transform = 'scale(1)'; st.style.left = '0px'; st.style.top = '0px';
    });
    await page.waitForTimeout(120);
    await page.locator('.lv-stage-wrap').screenshot({ path: file });
  } else {
    await page.screenshot({ path: file });
  }
  const title = await page.$eval('.lv-step-title', (el) => el.textContent).catch(() => '');
  console.log(`  ${C.green('saved')} .shots/${name}  ${C.dim(title)}`);
}

await browser.close();
