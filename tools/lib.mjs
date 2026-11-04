/* Shared helpers for the dev tools. Node only — never loaded by the site. */
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import fs from 'node:fs';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/* Playwright may live in ./node_modules or in a global tools directory, and a
   bare `import` only finds the former — createRequire finds both. */
export function loadPlaywright() {
  const require = createRequire(path.join(ROOT, 'tools', '_resolve.cjs'));
  try {
    return require('playwright');
  } catch {
    try {
      return require('playwright-core');
    } catch {
      console.error(
        'Could not load Playwright.\n' +
        'Install it once with:\n' +
        '  npm install\n' +
        '  npx playwright install --with-deps chromium\n'
      );
      process.exit(2);
    }
  }
}

/* Launch chromium, preferring a browser that is already on this machine. */
export async function launch(pw, opts = {}) {
  const args = ['--no-sandbox', '--disable-dev-shm-usage', '--font-render-hinting=none'];
  const tries = [{ args, ...opts }];
  const local = process.env.CHROMIUM_PATH || '/opt/pw-browsers/chromium';
  if (fs.existsSync(local)) tries.push({ args, executablePath: local, ...opts });
  let lastErr;
  for (const o of tries) {
    try { return await pw.chromium.launch(o); } catch (e) { lastErr = e; }
  }
  console.error('Could not launch Chromium.\nRun: npx playwright install --with-deps chromium');
  console.error(String(lastErr && lastErr.message));
  process.exit(2);
}

/* Read the lesson folders straight out of assets/js/course.js. */
export function courseLessons() {
  const src = fs.readFileSync(path.join(ROOT, 'assets/js/course.js'), 'utf8');
  const out = [];
  let section = null;
  // sections and lessons both use `dir:` — a section's is followed by `title:` on
  // the same line only for lessons, so track nesting by the `lessons:` marker.
  const lines = src.split('\n');
  let inLessons = false;
  for (const line of lines) {
    const dirMatch = line.match(/\bdir:\s*'([^']+)'/);
    if (/\blessons:\s*\[/.test(line)) { inLessons = true; continue; }
    if (/^\s*\],\s*$/.test(line) && inLessons) { inLessons = false; continue; }
    if (!dirMatch) continue;
    if (inLessons) {
      if (section) out.push({ section, dir: dirMatch[1], rel: `${section}/${dirMatch[1]}` });
    } else {
      section = dirMatch[1];
    }
  }
  return out;
}

/* Every lesson folder that actually exists on disk, plus the example lesson. */
export function existingLessons() {
  const list = courseLessons()
    .filter((l) => fs.existsSync(path.join(ROOT, l.rel, 'index.html')))
    .map((l) => l.rel);
  if (fs.existsSync(path.join(ROOT, 'docs/example-lesson/index.html'))) {
    list.push('docs/example-lesson');
  }
  return list;
}

/* Accept "01-llm/02-tokenization", "./01-llm/02-tokenization/", or an index.html path. */
export function normalizeDir(arg) {
  let rel = arg.replace(/\\/g, '/').replace(/\/index\.html?$/, '').replace(/\/+$/, '');
  rel = path.relative(ROOT, path.resolve(ROOT, rel)).replace(/\\/g, '/');
  return rel;
}

export function lessonUrl(rel, query = '', hash = '') {
  const p = path.join(ROOT, rel, 'index.html');
  if (!fs.existsSync(p)) {
    console.error(`No lesson page at ${rel}/index.html`);
    process.exit(2);
  }
  return pathToFileURL(p).href + query + hash;
}

export function slug(rel) {
  return rel.replace(/[\/\\]/g, '__');
}

export function ensureDir(p) {
  fs.mkdirSync(p, { recursive: true });
  return p;
}

export const C = {
  red: (s) => `\x1b[31m${s}\x1b[0m`,
  green: (s) => `\x1b[32m${s}\x1b[0m`,
  yellow: (s) => `\x1b[33m${s}\x1b[0m`,
  dim: (s) => `\x1b[2m${s}\x1b[0m`,
  bold: (s) => `\x1b[1m${s}\x1b[0m`
};
