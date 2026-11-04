/* Validate lessons.
 *
 *   node tools/check.mjs                      # every lesson that exists
 *   node tools/check.mjs 02-llm/05-self-attention
 *   node tools/check.mjs 02-llm/05-self-attention 03-rag/01-why-rag
 *   node tools/check.mjs --strict             # treat warnings as failures
 *
 * Each page is loaded with ?validate, which renders every step at scale 1 and
 * reports duplicate keys, broken arrow targets, overflowing text, elements off
 * the stage and overlapping elements. Exits non-zero when anything fails.
 */
import { loadPlaywright, launch, existingLessons, normalizeDir, lessonUrl, C } from './lib.mjs';

const argv = process.argv.slice(2);
const strict = argv.includes('--strict');
const quiet = argv.includes('--quiet');
const dirs = argv.filter((a) => !a.startsWith('--'));
const lessons = dirs.length ? dirs.map(normalizeDir) : existingLessons();

if (!lessons.length) {
  console.log('No lesson pages found yet.');
  process.exit(0);
}

const pw = loadPlaywright();
const browser = await launch(pw);
const CONCURRENCY = Math.min(4, lessons.length);

async function checkOne(context, rel) {
  const page = await context.newPage();
  const consoleErrors = [];
  page.on('pageerror', (e) => consoleErrors.push(`uncaught: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(`console: ${m.text()}`);
  });
  let report = '';
  try {
    await page.goto(lessonUrl(rel, '?validate'), { waitUntil: 'load', timeout: 45000 });
    await page.waitForFunction(() => /^VALIDATE/.test(document.title), null, { timeout: 45000 });
    report = await page.$eval('#lv-validate', (el) => el.textContent).catch(() => '');
  } catch (e) {
    report = `RESULT FAIL steps=0 errors=1 warnings=0\nERROR: page did not finish validating: ${e.message}`;
  }
  await page.close();

  const head = (report.split('\n')[0] || '').trim();
  const m = head.match(/^RESULT (OK|FAIL) steps=(\d+) errors=(\d+) warnings=(\d+)/);
  const res = {
    rel,
    ok: !!m && m[1] === 'OK' && consoleErrors.length === 0,
    steps: m ? +m[2] : 0,
    errors: m ? +m[3] : 1,
    warnings: m ? +m[4] : 0,
    lines: report.split('\n').slice(1).filter((l) => /^(ERROR|WARN):/.test(l)),
    consoleErrors
  };
  if (!m) res.lines.unshift(`ERROR: no validation report produced. Raw output: ${report.slice(0, 300)}`);
  return res;
}

const results = [];
const queue = lessons.slice();
const contexts = [];
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    const context = await browser.newContext({ viewport: { width: 1280, height: 760 } });
    contexts.push(context);
    for (;;) {
      const rel = queue.shift();
      if (!rel) break;
      const r = await checkOne(context, rel);
      results.push(r);
      const tag = r.errors
        ? C.red('FAIL')
        : r.warnings
          ? C.yellow('WARN')
          : C.green(' OK ');
      process.stdout.write(
        `${tag} ${r.rel.padEnd(40)} ${String(r.steps).padStart(3)} steps` +
        `  ${r.errors} err  ${r.warnings} warn\n`
      );
    }
  })
);
for (const c of contexts) await c.close();
await browser.close();

results.sort((a, b) => a.rel.localeCompare(b.rel));

let totalErr = 0, totalWarn = 0;
for (const r of results) {
  totalErr += r.errors + r.consoleErrors.length;
  totalWarn += r.warnings;
  const show = quiet ? r.lines.filter((l) => l.startsWith('ERROR')) : r.lines;
  if (show.length || r.consoleErrors.length) {
    console.log(`\n${C.bold(r.rel)}`);
    for (const e of r.consoleErrors) console.log(`  ${C.red('ERROR:')} ${e}`);
    for (const l of show) {
      const isErr = l.startsWith('ERROR');
      console.log(`  ${isErr ? C.red('ERROR:') : C.yellow('WARN: ')} ${l.replace(/^(ERROR|WARN):\s*/, '')}`);
    }
  }
}

const steps = results.reduce((a, r) => a + r.steps, 0);
console.log(
  `\n${C.bold('Total')}  ${results.length} lessons, ${steps} steps, ` +
  `${totalErr ? C.red(totalErr + ' errors') : C.green('0 errors')}, ` +
  `${totalWarn ? C.yellow(totalWarn + ' warnings') : C.green('0 warnings')}`
);

if (totalErr || (strict && totalWarn)) process.exit(1);
