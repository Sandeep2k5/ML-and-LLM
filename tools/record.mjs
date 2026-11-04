/* Record an autoplay run of a lesson to a video file.
 *
 *   node tools/record.mjs 02-llm/05-self-attention
 *   node tools/record.mjs 02-llm/05-self-attention --speed 2 --dark
 *
 * Writes videos/<section>__<lesson>.webm (gitignored). Narration is not
 * captured — the video is the animation only.
 */
import path from 'node:path';
import fs from 'node:fs';
import { loadPlaywright, launch, normalizeDir, lessonUrl, slug, ensureDir, ROOT, C } from './lib.mjs';

const argv = process.argv.slice(2);
const dark = argv.includes('--dark');
const si = argv.indexOf('--speed');
const speed = si >= 0 ? argv[si + 1] : '1';
const rest = argv.filter((a, i) => !a.startsWith('--') && !(si >= 0 && i === si + 1));
if (!rest.length) {
  console.error('usage: node tools/record.mjs <lessonDir> [--speed 0.5|1|2] [--dark]');
  process.exit(2);
}
const rel = normalizeDir(rest[0]);
const outDir = ensureDir(path.join(ROOT, 'videos'));
const tmpDir = ensureDir(path.join(outDir, '.tmp'));

const pw = loadPlaywright();
const browser = await launch(pw);
const context = await browser.newContext({
  viewport: { width: 1280, height: 720 },
  colorScheme: dark ? 'dark' : 'light',
  recordVideo: { dir: tmpDir, size: { width: 1280, height: 720 } }
});
const page = await context.newPage();
page.on('pageerror', (e) => console.log(C.red('  page error: ') + e.message));

await page.goto(lessonUrl(rel), { waitUntil: 'load' });
const total = await page.evaluate(() => +((document.querySelector('#lv-count') || {}).textContent || '').replace(/.*\/\s*/, ''));
console.log(`${C.bold(rel)} — recording ${total} steps at ${speed}x${dark ? ' (dark)' : ''}`);

await page.selectOption('#lv-speed', speed);
await page.evaluate(() => { location.hash = '#1'; });
await page.waitForTimeout(400);
await page.click('#lv-play');

const limitMs = total * 22000 / parseFloat(speed) + 30000;
try {
  await page.waitForFunction(
    (n) => /Step\s+(\d+)\s*\/\s*\1/.test((document.querySelector('#lv-count') || {}).textContent || '') &&
           +(((document.querySelector('#lv-count') || {}).textContent || '').match(/Step\s+(\d+)/) || [0, 0])[1] === n,
    total,
    { timeout: limitMs, polling: 1000 }
  );
  await page.waitForTimeout(3500);
} catch {
  console.log(C.yellow('  autoplay did not reach the last step before the time limit — saving what was recorded'));
}

const video = page.video();
await context.close();
const src = video && (await video.path());
const dest = path.join(outDir, `${slug(rel)}${dark ? '-dark' : ''}.webm`);
if (src && fs.existsSync(src)) {
  fs.renameSync(src, dest);
  const mb = (fs.statSync(dest).size / 1e6).toFixed(1);
  console.log(`  ${C.green('saved')} videos/${path.basename(dest)} (${mb} MB)`);
} else {
  console.log(C.red('  no video was produced'));
}
try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch {}
await browser.close();
