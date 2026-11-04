/* 03-rag / 02 — Loading & Chunking Documents
   handbook.pdf page 2 goes from PDF drawing instructions, to messy extracted text,
   to clean text with metadata, and is then cut into chunks four ways: fixed-size,
   fixed-size with overlap, recursive, and structure/semantic-aware.
   Every chunk boundary on the stage is computed here by the real algorithm. */

(function () {
  'use strict';

  var S = LV.S;

  /* ======================= the text ======================= */
  var RAW = [
    'Acme Corp Employee Handbook                     Page 2 of 3',
    '2. Time Off',
    '2.1 Vacation',
    'New employees receive 20 days of paid vacation per year, accru-',
    'ed monthly. Unused days carry over, up to a maximum of 5',
    'days.',
    '2.2 Sick leave',
    'Employees get 10 days of paid sick leave per year. A doctor\'s',
    'note is needed after 3 days in a row.',
    '2.3 Public holidays',
    'The office is closed on 11 public holidays each year.',
    'Confidential - internal use only                              2'
  ].join('\n');

  var T = '2. Time Off\n\n2.1 Vacation\nNew employees receive 20 days of paid vacation per year, accrued monthly. Unused days carry over, up to a maximum of 5 days.\n\n2.2 Sick leave\nEmployees get 10 days of paid sick leave per year. A doctor\'s note is needed after 3 days in a row.\n\n2.3 Public holidays\nThe office is closed on 11 public holidays each year.';
  var L = T.length;   /* 341 */

  /* ======================= the splitters ======================= */
  function fixedSplit(text, size, overlap) {
    var out = [], st = 0;
    while (st < text.length) {
      out.push([st, Math.min(text.length, st + size)]);
      if (st + size >= text.length) break;
      st += size - overlap;
    }
    return out;
  }
  function countChunks(len, size, overlap) {
    return len <= size ? 1 : Math.ceil((len - overlap) / (size - overlap));
  }

  var SEPS = [
    { name: '"\\n\\n"', desc: 'paragraph', re: /\n\n/, join: '\n\n' },
    { name: '"\\n"', desc: 'line', re: /\n/, join: '\n' },
    { name: '". "', desc: 'sentence', re: /(?<=\.) /, join: ' ' },
    { name: '" "', desc: 'word', re: / /, join: ' ' }
  ];
  /* recursive character splitting; returns [{text, level}] where level is the
     separator that produced the piece (0 = paragraph ...). */
  function recSplit(text, size, level) {
    level = level || 0;
    if (text.length <= size) return [{ text: text, level: level }];
    var i = level;
    while (i < SEPS.length && !SEPS[i].re.test(text)) i++;
    if (i >= SEPS.length) {
      var hard = [];
      for (var k = 0; k < text.length; k += size) hard.push({ text: text.slice(k, k + size), level: 4 });
      return hard;
    }
    var sep = SEPS[i], parts = text.split(sep.re), out = [], cur = null;
    parts.forEach(function (p) {
      if (p.length > size) {
        if (cur != null) { out.push({ text: cur, level: i }); cur = null; }
        out = out.concat(recSplit(p, size, i + 1));
      } else if (cur == null) cur = p;
      else if ((cur + sep.join + p).length <= size) cur = cur + sep.join + p;
      else { out.push({ text: cur, level: i }); cur = p; }
    });
    if (cur != null) out.push({ text: cur, level: i });
    return out;
  }
  var PARAS = T.split('\n\n');                 /* 4 paragraphs */
  var REC150 = recSplit(T, 150);               /* 3 chunks */
  var REC120 = recSplit(T, 120);               /* 6 chunks */

  /* ---- fixed-size results used in chapters 3-4 ---- */
  var F80 = fixedSplit(T, 80, 0);              /* 5 chunks */
  var F80o = fixedSplit(T, 80, 20);            /* 6 chunks */
  function sl(r) { return T.slice(r[0], r[1]); }
  /* find the fixed chunks that cut a word in half */
  function isWordChar(ch) { return /[A-Za-z0-9']/.test(ch || ''); }
  function cutsWord(r) { return r[1] < L && isWordChar(T[r[1] - 1]) && isWordChar(T[r[1]]); }
  var MIDWORD = F80.filter(cutsWord).map(function (r) {
    var a = r[1]; var s = a, e = a;
    while (s > 0 && isWordChar(T[s - 1])) s--;
    while (e < L && isWordChar(T[e])) e++;
    return T.slice(s, a) + '|' + T.slice(a, e);
  });

  /* ---- markdown for structure-aware splitting ---- */
  var MD = '# IT Policy\n\n## Laptops\nEvery employee is issued a laptop on their first day.\nLaptops must use full-disk encryption.\n\n## Passwords\nPasswords must be at least 12 characters.\nNever share your password.\n\n## Remote access\nUse the company VPN when working outside the office.';
  function mdSplit(md) {
    var out = [], h1 = '', h2 = '', buf = [];
    function flush() { if (buf.join('').trim()) out.push({ h1: h1, h2: h2, text: buf.join(' ').trim() }); buf = []; }
    md.split('\n').forEach(function (line) {
      var m;
      if ((m = /^# (.*)/.exec(line))) { flush(); h1 = m[1]; h2 = ''; }
      else if ((m = /^## (.*)/.exec(line))) { flush(); h2 = m[1]; }
      else if (line.trim()) buf.push(line.trim());
    });
    flush();
    return out;
  }
  var MDCH = mdSplit(MD);

  /* ---- semantic chunking: invented 3-d sentence embeddings, real cosine ---- */
  var SENTS = [
    { t: 'New employees receive 20 days of paid vacation per year, accrued monthly.', v: [0.9, 0.1, 0.1] },
    { t: 'Unused days carry over, up to a maximum of 5 days.', v: [0.8, 0.05, 0.35] },
    { t: 'Employees get 10 days of paid sick leave per year.', v: [0.45, 0.85, 0.1] },
    { t: 'A doctor\'s note is needed after 3 days in a row.', v: [0.15, 0.95, 0.25] },
    { t: 'The office is closed on 11 public holidays each year.', v: [0.55, 0.05, 0.8] },
    { t: 'Staff may work remotely up to 2 days per week with manager approval.', v: [0.05, 0.1, 0.95] }
  ];
  function cos(a, b) {
    var d = 0, x = 0, y = 0;
    for (var i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; }
    return d / Math.sqrt(x * y);
  }
  var NSIM = [];
  for (var si = 0; si < SENTS.length - 1; si++) NSIM.push(cos(SENTS[si].v, SENTS[si + 1].v));
  var THRESH = 0.6;
  var SEMGROUPS = [[0]];
  NSIM.forEach(function (s, i) { if (s < THRESH) SEMGROUPS.push([i + 1]); else SEMGROUPS[SEMGROUPS.length - 1].push(i + 1); });

  /* ======================= drawing helpers ======================= */
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function wrapLines(text, w) {
    return text.split('\n').map(function (line) {
      var out = [], cur = '';
      line.split(' ').forEach(function (word) {
        if (cur && (cur + ' ' + word).length > w) { out.push(cur); cur = word; } else cur = cur ? cur + ' ' + word : word;
      });
      out.push(cur);
      return out.join('\n');
    }).join('\n');
  }
  function show(s) { return s.replace(/\n/g, '↵'); }
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 22, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y) {
    return S.text({ key: 'n', x: 500, y: y || 520, anchor: 'top', w: 880, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* the page-2 text with chunk ranges painted on it */
  function textPanel(ranges, opts) {
    opts = opts || {};
    var cov = [], idx = [], i, j, starts = {};
    for (i = 0; i < L; i++) { cov.push(0); idx.push(-1); }
    (ranges || []).forEach(function (r, k) {
      if (k) starts[r[0]] = 1;
      for (j = r[0]; j < r[1]; j++) { cov[j]++; if (idx[j] < 0) idx[j] = k; }
    });
    function style(c) {
      if (!ranges) return '';
      if (cov[c] >= 2) return 'background:rgb(var(--t-orange-rgb) / 0.32);border-bottom:2px solid var(--t-orange)';
      if (cov[c] === 1) return 'background:rgb(var(--t-teal-rgb) / ' + (idx[c] % 2 ? '0.40' : '0.17') + ')';
      return '';
    }
    var h = '', run = '', runSt = null;
    function flushRun() { if (run) h += runSt ? '<span style="' + runSt + '">' + run + '</span>' : run; run = ''; }
    for (i = 0; i < L; i++) {
      if (starts[i]) { flushRun(); h += '<span style="color:var(--t-red);font-weight:700;margin:0 1px">│</span>'; }
      var st = style(i);
      if (st !== runSt) { flushRun(); runSt = st; }
      run += T[i] === '\n' ? '<span style="color:var(--muted)">↵</span>\n' : esc(T[i]);
    }
    flushRun();
    return S.html({
      key: 'txt', x: 50, y: opts.y || 66, w: 900, h: opts.h || 252,
      html: '<div style="font-size:12px;font-weight:700;letter-spacing:.06em;color:var(--t-teal);margin-bottom:6px">' +
        esc(opts.head || ('HANDBOOK.PDF · PAGE 2 · CLEAN TEXT · ' + L + ' CHARACTERS')) + '</div>' +
        '<div style="font-family:var(--mono);font-size:13px;line-height:1.55;white-space:pre-wrap;color:var(--fg)">' + h + '</div>'
    });
  }
  /* chunk cards under the text panel */
  function cards(texts, o) {
    o = o || {};
    var cols = o.cols || 3, w = o.w || 290, h = o.h || 84, gx = o.gx || 305, gy = o.gy || 108, x0 = o.x || 50, y0 = o.y || 336;
    return texts.map(function (t, i) {
      var bad = o.bad && o.bad.indexOf(i) >= 0, good = o.good && o.good.indexOf(i) >= 0;
      return S.box({
        key: 'cc' + i, x: x0 + (i % cols) * gx, y: y0 + Math.floor(i / cols) * gy, w: w, h: h,
        tone: bad ? 'red' : (good ? 'green' : (o.tone || 'teal')), mono: true, size: o.size || 12, text: show(t),
        label: (o.labels ? o.labels[i] : 'chunk ' + (i + 1)) + ' · ' + t.length + ' chars',
        dim: o.dim && o.dim.indexOf(i) >= 0, glow: good
      });
    });
  }

  LV.create({
    glossary: {
      'loader': 'Code that opens a file (PDF, Word, HTML, Markdown…) and returns its plain text, usually with metadata such as the page number.',
      'chunk': 'A short passage cut from a longer document so it can be embedded, searched and pasted into a prompt on its own.',
      'chunking': 'Splitting cleaned document text into chunks. Also called text splitting.',
      'metadata': 'Facts about a chunk rather than its text: source file, page, section heading, date, access level. Stored next to the chunk and used for citations and filters.',
      'chunk size': 'The maximum length of one chunk, measured in characters or in tokens.',
      'chunk overlap': 'How many characters (or tokens) neighbouring chunks share, so a sentence cut at a boundary still appears whole in one of them.',
      'separator': 'A string the splitter is allowed to cut at, such as a blank line, a newline, ". " or a space.',
      'recursive splitting': 'Try to split on the biggest natural boundary (paragraphs); only pieces that are still too long are split again on the next, smaller boundary (lines, then sentences, then words).',
      'semantic chunking': 'Splitting where the meaning changes: embed each sentence and cut wherever two neighbouring sentences are not similar.',
      'ocr': 'Optical character recognition: turning an image of text (a scan or photo) into actual characters.',
      'embedding': 'A list of numbers that represents the meaning of a piece of text. One chunk → one embedding vector.',
      'token': 'The unit an LLM reads. For English, one token is roughly 4 characters, or ¾ of a word.'
    },

    steps: [
      /* ======================= 1. Loading ======================= */
      {
        chapter: 'Loading',
        title: 'Two files go in, text comes out',
        text: '<p>Lesson 1 drew the RAG pipeline. This lesson opens its first two boxes: <b>Load</b> and <b>Chunk</b>.</p>' +
          '<p>Our corpus is the same as before: <span class="c-teal">handbook.pdf</span> (3 pages) and <span class="c-teal">it-policy.md</span>. A <span class="term">loader</span> opens each file and returns <b>plain text</b> plus <span class="term">metadata</span> — where each piece of text came from.</p>' +
          '<p>It sounds trivial. For Markdown it nearly is. For PDF it is the step where most RAG quality is quietly lost.</p>',
        scene: function () {
          return [
            title('Load: files → clean text + metadata'),
            S.doc({ key: 'hb', x: 70, y: 150, w: 130, h: 150, icon: '📄', title: 'handbook.pdf', lines: 6, tone: 'teal', sub: '3 pages' }),
            S.doc({ key: 'itp', x: 70, y: 345, w: 130, h: 120, icon: '📝', title: 'it-policy.md', lines: 4, tone: 'teal', sub: 'Markdown' }),
            S.box({ key: 'loader', x: 420, y: 300, anchor: 'center', w: 170, h: 90, tone: 'yellow', bold: true, size: 17, text: 'loader', sub: 'pypdf, markdown parser…' }),
            S.arrow({ key: 'a1', from: 'hb@right', to: 'loader', tone: 'teal', flow: true }),
            S.arrow({ key: 'a2', from: 'itp@right', to: 'loader', tone: 'teal', flow: true }),
            S.box({ key: 'out', x: 610, y: 225, w: 330, h: 150, tone: 'teal', mono: true, size: 12.5, style: 'text-align:left', text: 'text: "2. Time Off\\n\\n2.1 Vacation\\nNew employees receive 20 days…"\nsource: "handbook.pdf"\npage: 2', label: 'one document record per page' }),
            S.arrow({ key: 'a3', from: 'loader', to: 'out', tone: 'teal', flow: true, width: 2.5 }),
            note('After loading, nothing downstream ever looks at the original file again — so whatever the loader gets wrong stays wrong.', 510)
          ];
        }
      },
      {
        chapter: 'Loading',
        title: 'A PDF is drawing instructions, not text',
        text: '<p>Why is PDF hard? Because a PDF does not store paragraphs. It stores <b>instructions for drawing glyphs at positions on a page</b> — "use font F1 at 11 pt, move to (72, 700), draw these characters".</p>' +
          '<p>There is no "paragraph", no "heading", often not even a space between words — just fragments placed close together. The loader has to <i>guess</i> the reading order and where lines and paragraphs end, by looking at coordinates.</p>' +
          '<div class="note">This is why two PDF libraries can give different text for the same file. Try a couple on your own documents before choosing one.</div>',
        scene: function () {
          return [
            title('Inside handbook.pdf, page 2'),
            S.doc({ key: 'hb', x: 60, y: 120, w: 150, h: 180, icon: '📄', title: 'handbook.pdf', lines: 8, tone: 'teal', sub: 'what you see' }),
            S.code({
              key: 'pdfops', x: 270, y: 80, w: 680, h: 300, title: 'page 2 content stream (simplified)', plain: true, hl: [3, 4, 6],
              code: 'BT /F2 14 Tf 72 720 Td (2. Time Off) Tj ET\nBT /F2 12 Tf 72 694 Td (2.1 Vacation) Tj ET\nBT /F1 11 Tf 72 676 Td (New employees receive 20 days of paid) Tj ET\nBT /F1 11 Tf 268 676 Td ( vacation per year, accru-) Tj ET\nBT /F1 11 Tf 72 662 Td (ed monthly. Unused days carry over, up to) Tj ET\nBT /F1 9 Tf 72 40 Td (Confidential - internal use only) Tj ET\nBT /F1 9 Tf 520 40 Td (2) Tj ET'
            }),
            S.arrow({ key: 'a1', from: 'hb@right', to: 'pdfops@left', tone: 'muted', dashed: true }),
            note('Each line draws one fragment at an (x, y) position. Line 3 and 4 are the same visual line, drawn in two pieces. Line 6 is the footer — to the PDF it is just more text.', 420)
          ];
        }
      },
      {
        chapter: 'Loading',
        title: 'What the loader actually returns',
        text: '<p>Run a standard PDF loader (here, <code>pypdf</code>) on page 2 and this is the raw text. Spot the problems:</p>' +
          '<ul><li><span class="c-red">Line 1 and 12</span> — a running header and footer, repeated on every page. Left in, "Confidential - internal use only" gets glued into chunks and pollutes every search.</li>' +
          '<li><span class="c-red">Lines 4–5</span> — "accru-" / "ed": a word hyphenated across a line break. A search for "accrued" may miss it.</li>' +
          '<li>Every visual line ends in a newline, so paragraph breaks are indistinguishable from line wraps.</li></ul>',
        code: 'from pypdf import PdfReader\n\nreader = PdfReader("handbook.pdf")\npages = [p.extract_text() for p in reader.pages]   # one string per page\nprint(pages[1])',
        codeTitle: 'loading a PDF with pypdf',
        scene: function () {
          return [
            title('Raw extracted text — page 2', 'red'),
            S.code({ key: 'raw', x: 60, y: 76, w: 880, h: 330, title: 'pypdf → pages[1]', plain: true, hl: [1, 4, 5, 12], code: RAW }),
            note('Highlighted lines are the problems. None of them is visible when you look at the PDF, which is why they are so often missed.', 430)
          ];
        }
      },
      {
        chapter: 'Loading',
        title: 'Cleaning: from raw to usable text',
        text: '<p>A few mechanical cleaning rules turn the raw text into what a human would call "the text of page 2":</p>' +
          '<ol><li><b>Drop</b> lines that repeat on every page (header, footer, page number).</li>' +
          '<li><b>Re-join</b> hyphenated words: <code>accru-\\ned</code> → <code>accrued</code>.</li>' +
          '<li><b>Unwrap</b> lines inside a paragraph into one line.</li>' +
          '<li><b>Mark</b> headings and paragraph breaks with a blank line (<code>\\n\\n</code>).</li></ol>' +
          '<p>The clean page is <b>' + L + ' characters</b>. Notice that the structure survived: headings on their own lines, a blank line between sections. The chunkers later in this lesson rely on exactly that.</p>',
        scene: function () {
          return [
            title('Raw text → clean text'),
            S.code({ key: 'raw', x: 30, y: 76, w: 410, h: 330, title: 'raw', plain: true, hl: [1, 4, 5, 12], code: RAW.replace(/ {5,}/g, '  '), dim: true }),
            S.arrow({ key: 'a-clean', from: 'raw@right', to: 'clean@left', tone: 'green', width: 2.5, label: 'clean' }),
            S.code({ key: 'clean', x: 540, y: 76, w: 430, h: 330, title: 'clean (' + L + ' chars)', plain: true, hl: [4, 5, 6], code: wrapLines(T, 44) }),
            note('The clean listing is wrapped for display only; each paragraph is really one line of text.', 430)
          ];
        }
      },
      {
        chapter: 'Loading',
        title: 'Keep the metadata',
        text: '<p>The loader output is not just a string. Each page becomes a <b>document record</b>: text plus <span class="term">metadata</span>.</p>' +
          '<ul><li><code>source</code> and <code>page</code> → the citation "[handbook.pdf, p.2]" you saw in lesson 1.</li>' +
          '<li><code>section</code> → shown to the reader, and useful context for search.</li>' +
          '<li><code>updated</code> → re-index only what changed; prefer newer versions.</li>' +
          '<li><code>access</code> → filter out what this user may not see.</li></ul>' +
          '<p>Every chunk cut from this page will inherit this metadata. Throw it away here and you can never get it back.</p>',
        scene: function () {
          return [
            title('A document record = text + metadata'),
            S.code({
              key: 'rec', x: 120, y: 80, w: 760, h: 290, title: 'document record (page 2)', lang: 'json', hl: [3, 4, 5, 6, 7],
              code: '{\n  "text": "2. Time Off\\n\\n2.1 Vacation\\nNew employees receive 20 days…",\n  "source": "handbook.pdf",\n  "page": 2,\n  "section": "2. Time Off",\n  "updated": "2026-03-01",\n  "access": "all-employees"\n}'
            }),
            note('Metadata is cheap to keep and impossible to reconstruct later. Keep everything the loader can tell you.', 410)
          ];
        }
      },
      {
        chapter: 'Loading',
        title: 'Not every file is a clean PDF',
        text: '<p>Real corpora mix formats, and each needs its own loader:</p>' +
          '<ul><li><span class="c-teal">Markdown / HTML</span> — easy. The structure (<code>#</code> headings, <code>&lt;h2&gt;</code>, lists) is explicit, so keep it.</li>' +
          '<li><span class="c-orange">Scanned PDF</span> — the "text" is a photo. You need <span class="term">OCR</span> first, which adds its own errors (<code>2O days</code> with a letter O).</li>' +
          '<li><span class="c-orange">Tables</span> — extracted row by row they become word soup. Better: convert each row to a sentence, or keep the table as Markdown.</li></ul>' +
          '<div class="note scale">Production pipelines often use layout-aware parsers or a vision model to read PDFs, specifically to recover headings, reading order and tables. It is slower and costs more, and on messy documents it is usually worth it.</div>',
        scene: function () {
          return [
            title('Every format needs its own loader'),
            S.doc({ key: 'itp', x: 90, y: 110, w: 220, h: 200, icon: '📝', title: 'it-policy.md', lines: ['# IT Policy', '## Laptops', 'Every employee is…', '## Passwords', 'Passwords must…'], lineSize: 12, tone: 'teal', sub: 'structure is explicit — easy' }),
            S.doc({ key: 'scan', x: 390, y: 110, w: 220, h: 200, icon: '📷', title: 'scanned-memo.pdf', lines: ['New employees receive', '2O days of paid vaca-', 'tion per ycar…'], lineSize: 12, tone: 'orange', sub: 'image only — needs OCR' }),
            S.doc({ key: 'tbl', x: 690, y: 110, w: 220, h: 200, icon: '▦', title: 'leave-table.pdf', lines: ['Type  Days  Notes', 'Vacation 20 accrued', 'Sick 10 note after 3'], lineSize: 12, tone: 'orange', sub: 'table — rows become soup' }),
            S.box({ key: 'fix1', x: 200, y: 370, anchor: 'top', w: 240, h: 60, tone: 'green', size: 13, text: 'keep headings as\nstructure + metadata' }),
            S.box({ key: 'fix2', x: 500, y: 370, anchor: 'top', w: 240, h: 60, tone: 'green', size: 13, text: 'OCR, then check\nthe numbers' }),
            S.box({ key: 'fix3', x: 800, y: 370, anchor: 'top', w: 240, h: 60, tone: 'green', size: 13, text: '"Vacation: 20 days,\naccrued monthly."' }),
            S.arrow({ key: 'f1', from: 'itp.sub', to: 'fix1', tone: 'green' }),
            S.arrow({ key: 'f2', from: 'scan.sub', to: 'fix2', tone: 'green' }),
            S.arrow({ key: 'f3', from: 'tbl.sub', to: 'fix3', tone: 'green' }),
            note('Garbage in, garbage retrieved: no clever retrieval later can recover text the loader mangled.', 470)
          ];
        }
      },

      /* ======================= 2. Why chunk ======================= */
      {
        chapter: 'Why chunk?',
        title: 'Why not embed each whole document?',
        text: '<p>Next the text gets an <span class="term">embedding</span> — one vector per piece (lesson 3). The obvious idea is one vector per document. It works badly.</p>' +
          '<p>One vector for the whole 3-page handbook has to summarise vacation, sick leave, holidays, remote work and expenses <i>at once</i>. It ends up as a blurry average of all of them, and a question about vacation is only a little closer to it than a question about expenses.</p>' +
          '<div class="note analogy">Asking "which book mentions vacation?" gets you the whole handbook. Asking "which paragraph?" gets you the answer. Retrieval wants paragraph-sized pieces.</div>',
        scene: function () {
          var topics = ['vacation', 'sick leave', 'holidays', 'remote work', 'expenses', 'laptops'];
          var out = [title('One vector for everything = a blurry average')];
          out.push(S.doc({ key: 'hb', x: 70, y: 130, w: 150, h: 200, icon: '📄', title: 'handbook.pdf', lines: 10, tone: 'teal', sub: 'all 3 pages' }));
          topics.forEach(function (t, i) {
            out.push(S.token({ key: 'tp' + i, x: 300, y: 120 + i * 40, text: t, tone: i === 0 ? 'orange' : 'teal', size: 13 }));
            out.push(S.arrow({ key: 'tpa' + i, from: 'tp' + i + '@right', to: 'vec@left', tone: 'muted', width: 1.2 }));
          });
          out.push(S.vector({ key: 'vec', x: 600, y: 230, anchor: 'center', values: [0.41, 0.38, 0.44], cell: 56, cellH: 40, tone: 'purple', digits: 2, label: 'one embedding (3-d toy)', showShape: '1 × 3' }));
          out.push(S.box({ key: 'blur', x: 760, y: 200, w: 190, h: 64, tone: 'red', size: 13, text: 'about everything,\nso about nothing' }));
          out.push(note('Six topics squeezed into three numbers: the vector cannot point strongly at any one of them.', 450));
          return out;
        }
      },
      {
        chapter: 'Why chunk?',
        title: 'And the prompt pays for every word',
        text: '<p>Second reason: whatever is retrieved gets pasted into the prompt. If the retrieval unit is a whole document, a <span class="c-accent">question</span> about vacation drags all three pages — and the IT policy — into the prompt.</p>' +
          '<p>That costs tokens on every question, slows the answer, and hides the one sentence that matters among hundreds that do not. With <span class="term">chunk</span>s, the prompt carries the passage that answers the question and almost nothing else.</p>',
        scene: function () {
          return [
            title('Retrieval unit = what lands in the prompt'),
            S.region({ key: 'rA', x: 40, y: 90, w: 430, h: 330, title: 'retrieve whole documents', tone: 'red' }),
            S.doc({ key: 'p1', x: 70, y: 135, w: 110, h: 140, icon: '📄', title: 'page 1', lines: 7, tone: 'muted' }),
            S.doc({ key: 'p2', x: 195, y: 135, w: 110, h: 140, icon: '📄', title: 'page 2', lines: 7, tone: 'teal' }),
            S.doc({ key: 'p3', x: 320, y: 135, w: 110, h: 140, icon: '📄', title: 'page 3', lines: 7, tone: 'muted' }),
            S.box({ key: 'costA', x: 255, y: 330, anchor: 'top', w: 340, h: 50, tone: 'red', size: 14, text: '~1,500 tokens, 1 useful sentence' }),
            S.region({ key: 'rB', x: 530, y: 90, w: 430, h: 330, title: 'retrieve chunks', tone: 'green' }),
            S.box({ key: 'cB', x: 745, y: 200, anchor: 'center', w: 360, h: 72, tone: 'teal', size: 13.5, text: 'New employees receive 20 days of paid vacation per year, accrued monthly.' }),
            S.box({ key: 'costB', x: 745, y: 330, anchor: 'top', w: 340, h: 50, tone: 'green', size: 14, text: '~20 tokens, 1 useful sentence' }),
            note('Smaller retrieval units = cheaper, faster, more focused prompts.', 450)
          ];
        }
      },
      {
        chapter: 'Why chunk?',
        title: 'But too small loses the meaning',
        text: '<p>So: smaller is better? Only up to a point. Cut too small and a chunk stops making sense on its own:</p>' +
          '<ul><li><code>"Unused days carry over, up to a maximum of 5 days."</code> — days of <i>what</i>? Vacation or sick leave? The chunk does not say.</li>' +
          '<li><code>"2.1 Vacation"</code> — a heading with no content.</li></ul>' +
          '<p>Both would be retrieved by the wrong questions, or by none. A good chunk answers one question <b>without needing its neighbours</b>.</p>' +
          '<div class="note warn">A frequent beginner mistake is to split on every sentence "for precision". Pronouns and references (<i>it</i>, <i>these days</i>, <i>the above</i>) then point at text in another chunk, and the meaning is gone.</div>',
        scene: function () {
          return [
            title('Too small: a chunk that cannot stand alone', 'red'),
            S.box({ key: 'ok', x: 500, y: 140, anchor: 'center', w: 700, h: 74, tone: 'green', size: 14, mono: true, text: '"2.1 Vacation ↵ New employees receive 20 days of paid vacation\nper year, accrued monthly. Unused days carry over, up to 5 days."', label: 'stands alone ✓' }),
            S.box({ key: 'bad1', x: 290, y: 300, anchor: 'center', w: 400, h: 70, tone: 'red', size: 14, mono: true, text: '"Unused days carry over, up\nto a maximum of 5 days."', label: 'days of what? ✗' }),
            S.box({ key: 'bad2', x: 760, y: 300, anchor: 'center', w: 300, h: 70, tone: 'red', size: 14, mono: true, text: '"2.1 Vacation"', label: 'heading, no content ✗' }),
            note('The test for any chunk: could a person answer a question from this text alone, without seeing what came before?', 420)
          ];
        }
      },
      {
        chapter: 'Why chunk?',
        title: 'The chunk-size trade-off',
        text: '<p>Put the two failures on one axis. <span class="term">chunk size</span> is a dial between them:</p>' +
          '<ul><li><span class="c-red">Too small</span> — precise but context-free; answers get split across chunks.</li>' +
          '<li><span class="c-red">Too large</span> — self-contained but blurry vectors and expensive prompts.</li>' +
          '<li><span class="c-green">In between</span> — roughly a paragraph, one idea per chunk.</li></ul>' +
          '<div class="note scale">Typical production settings are 200–800 tokens per chunk (roughly 800–3,000 characters) with 10–20% overlap. Our toy chunks are much smaller so that you can read every character on the stage.</div>' +
          '<p>The rest of the lesson is about <b>where</b> to cut, which matters as much as how big.</p>',
        scene: function () {
          return [
            title('Chunk size: a dial with two bad ends'),
            S.arrow({ key: 'axis', points: [[80, 260], [920, 260]], both: true, tone: 'muted', width: 2.5 }),
            S.text({ key: 'ax-l', x: 80, y: 280, text: 'one sentence', size: 13.5, tone: 'muted' }),
            S.text({ key: 'ax-r', x: 920, y: 280, anchor: 'tr', text: 'whole document', size: 13.5, tone: 'muted' }),
            S.box({ key: 'z1', x: 200, y: 160, anchor: 'center', w: 220, h: 80, tone: 'red', size: 13.5, text: 'too small\nloses context,\nanswers split up' }),
            S.box({ key: 'z2', x: 500, y: 160, anchor: 'center', w: 220, h: 80, tone: 'green', size: 13.5, bold: true, text: 'about a paragraph\none idea per chunk' }),
            S.box({ key: 'z3', x: 800, y: 160, anchor: 'center', w: 220, h: 80, tone: 'red', size: 13.5, text: 'too large\nblurry vectors,\ncostly prompts' }),
            S.token({ key: 'typ', x: 500, y: 330, anchor: 'top', text: 'typical: 200–800 tokens, 10–20% overlap', tone: 'purple', size: 14 }),
            note('There is no universally right size. It depends on your documents and your questions, so test a few settings on real questions (lesson 7).', 420)
          ];
        }
      },

      /* ======================= 3. Fixed-size ======================= */
      {
        chapter: 'Fixed-size',
        title: 'Characters, tokens, and our text',
        text: '<p>Here is the clean text of page 2 again, <b>' + L + ' characters</b> long. <code>↵</code> marks a newline, so you can see the structure the cleaner preserved.</p>' +
          '<p>Chunk size can be measured in characters or in <span class="term">token</span>s. Tokens are what the model and the prompt budget care about; characters are simpler to compute. For English text one token is about 4 characters, so this page is roughly <b>' + Math.round(L / 4) + ' tokens</b>.</p>' +
          '<p>To keep every boundary readable we use characters throughout this lesson.</p>',
        scene: function () {
          return [
            title('The text we are going to cut'),
            textPanel(null),
            S.box({ key: 'stat1', x: 210, y: 360, anchor: 'top', w: 260, h: 60, tone: 'teal', size: 15, bold: true, text: L + ' characters' }),
            S.box({ key: 'stat2', x: 500, y: 360, anchor: 'top', w: 260, h: 60, tone: 'purple', size: 15, bold: true, text: '≈ ' + Math.round(L / 4) + ' tokens' }),
            S.box({ key: 'stat3', x: 790, y: 360, anchor: 'top', w: 260, h: 60, tone: 'neutral', size: 15, bold: true, text: PARAS.length + ' paragraphs' }),
            note('In code: len(text) counts characters; a tokenizer (LLM section, lesson 2) counts tokens.', 460)
          ];
        }
      },
      {
        chapter: 'Fixed-size',
        title: 'Cut every 80 characters',
        text: '<p>The simplest <span class="term">chunking</span> rule: start at character 0 and cut every <span class="term">chunk size</span> = <b>80</b> characters, no matter what is there.</p>' +
          '<p>The text is painted in alternating shades, one per chunk, with a red <span class="c-red">│</span> at every cut. ' + L + ' characters / 80 → <b>' + F80.length + ' chunks</b> (the last one is short: ' + (sl(F80[F80.length - 1])).length + ' characters).</p>' +
          '<p>It is fast, predictable, and every chunk is the same size. Now look closely at where the cuts landed.</p>',
        scene: function () {
          return [title('Fixed-size: chunk_size = 80, overlap = 0'), textPanel(F80)].concat(cards(F80.map(sl)));
        }
      },
      {
        chapter: 'Fixed-size',
        title: 'Problem 1: cuts land mid-word',
        text: '<p>The cutter counts characters; it does not know what a word is. Of the ' + (F80.length - 1) + ' cuts, <b>' + MIDWORD.length + '</b> split a word in half: <code>' + MIDWORD.join('</code>, <code>') + '</code>.</p>' +
          '<p>The red cards are the chunks that end in half a word (the next chunk starts with the other half). A half-word like <code>"yea"</code> or <code>"r,"</code> is noise to the embedding model, and a split word cannot be found by a keyword search either.</p>',
        scene: function () {
          var bad = [];
          F80.forEach(function (r, i) { if (cutsWord(r)) bad.push(i); });
          return [title('Fixed-size cuts ignore words', 'red'), textPanel(F80)].concat(cards(F80.map(sl), { bad: bad }));
        }
      },
      {
        chapter: 'Fixed-size',
        title: 'Problem 2: topics get mixed and orphaned',
        text: '<p>Worse is chunk 2: <code>"' + esc(show(sl(F80[1]))) + '"</code>.</p>' +
          '<ul><li>It starts with the tail of the vacation sentence but <b>never says "vacation"</b>. A question like <i>"Do unused vacation days carry over?"</i> may not retrieve it.</li>' +
          '<li>It ends with <code>2.2 Sick</code> — the start of a different section.</li></ul>' +
          '<p>Chunk 1 holds "20 days of paid vacation per yea…", so our running question still works — by luck. Move the cut 30 characters earlier and "20" and "vacation" would land in different chunks.</p>',
        scene: function () {
          return [title('A chunk that is about two things, and names neither', 'red'), textPanel(F80)].concat(cards(F80.map(sl), { bad: [1], dim: [2, 3, 4] }));
        }
      },
      {
        chapter: 'Fixed-size',
        title: 'Fixed-size splitting in code',
        text: '<p>The whole algorithm is a loop with a step. With <code>overlap = 0</code> the step equals the size, which is what you just saw.</p>' +
          '<p>The <code>overlap</code> parameter is already in the signature. The next chapter switches it on.</p>' +
          '<div class="note">Fixed-size splitting is still a reasonable baseline for text with no structure at all (chat logs, transcripts). It is rarely the best choice for documents that have headings and paragraphs.</div>',
        scene: function () {
          return [
            title('def fixed_split(text, size, overlap)'),
            S.code({
              key: 'fcode', x: 120, y: 80, w: 760, h: 300, title: 'fixed_split.py', lang: 'py', hl: [3, 4, 7],
              code: 'def fixed_split(text, size=80, overlap=0):\n    chunks, start = [], 0\n    while start < len(text):\n        chunks.append(text[start:start + size])\n        if start + size >= len(text):\n            break\n        start += size - overlap          # the step\n    return chunks\n\nchunks = fixed_split(page2_text)      # -> ' + F80.length + ' chunks'
            }),
            note('Line 7 is the only thing overlap changes: the window advances by size − overlap instead of size.', 410)
          ];
        }
      },

      /* ======================= 4. Overlap ======================= */
      {
        chapter: 'Overlap',
        title: 'Overlap: let neighbouring chunks share text',
        text: '<p>Set <span class="term">chunk overlap</span> = <b>20</b>. Each window is still 80 characters, but it now starts 80 − 20 = <b>60</b> characters after the previous one, so the last 20 characters of each chunk are repeated at the start of the next.</p>' +
          '<p>The <span class="c-orange">orange</span> stretches of text belong to <b>two</b> chunks at once. The text now produces <b>' + F80o.length + '</b> chunks instead of ' + F80.length + '.</p>',
        scene: function () {
          return [title('chunk_size = 80, chunk_overlap = 20'), textPanel(F80o)].concat(cards(F80o.map(sl)));
        }
      },
      {
        chapter: 'Overlap',
        title: 'What overlap buys you',
        text: '<p>Compare chunk 2 before and after. Without overlap it began <code>"r, accrued monthly…"</code>. With overlap it begins <code>"' + esc(show(sl(F80o[1]).slice(0, 34))) + '…"</code>.</p>' +
          '<p>The sentence <i>"…paid vacation per year, accrued monthly. Unused days carry over…"</i> now appears with the word <b>vacation</b> in the same chunk as the carry-over rule. A boundary can still fall mid-sentence, but the text near it shows up whole in one of the two neighbours.</p>' +
          '<div class="note key">Overlap is insurance against bad cut positions. It does not make cuts smarter — it makes them less costly.</div>',
        scene: function () {
          return [title('The carry-over rule now sits next to "vacation"', 'green'), textPanel(F80o)].concat(cards(F80o.map(sl), { good: [1], dim: [3, 4, 5] }));
        }
      },
      {
        chapter: 'Overlap',
        title: 'What overlap costs',
        text: '<p>Insurance is not free. With size <i>s</i> and overlap <i>o</i>, a text of length <i>L</i> needs</p>' +
          '<div class="formula">chunks = ⌈ (L − o) / (s − o) ⌉</div>' +
          '<p>For our ' + L + ' characters and s = 80: overlap 0 → <b>' + countChunks(L, 80, 0) + '</b>, overlap 20 → <b>' + countChunks(L, 80, 20) + '</b>, overlap 40 → <b>' + countChunks(L, 80, 40) + '</b>. Every extra chunk is an extra embedding to compute and store, and overlapping chunks often get retrieved <i>together</i>, so the prompt carries the shared text twice.</p>' +
          '<p>That is why overlap is usually kept to 10–20% of the chunk size.</p>',
        scene: function () {
          var ov = [0, 10, 20, 30, 40, 50, 60];
          var vals = ov.map(function (o) { return countChunks(L, 80, o); });
          return [
            title('More overlap → more chunks'),
            S.bars({ key: 'ovb', x: 150, y: 110, w: 700, h: 280, values: vals, labels: ov.map(function (o) { return 'overlap ' + o; }), max: Math.max.apply(null, vals) + 1, tone: 'teal', hl: 2, digits: 0, label: 'number of chunks for ' + L + ' chars, chunk_size = 80' }),
            note('At overlap 40 half of every chunk is a copy of its neighbour; at overlap 60 the ' + L + ' characters are stored as ' + fixedSplit(T, 80, 60).reduce(function (a, r) { return a + r[1] - r[0]; }, 0) + ' — about ' + (fixedSplit(T, 80, 60).reduce(function (a, r) { return a + r[1] - r[0]; }, 0) / L).toFixed(1) + ' times over.', 470)
          ];
        }
      },
      {
        chapter: 'Overlap',
        title: 'Try it: size and overlap',
        text: '<p>Drag the two sliders and watch the cuts move across the real text. The count and the duplicated-text figure are computed from the same function as before.</p>' +
          '<ul><li>Make the size small (40) and see how many words get cut.</li>' +
          '<li>Make it 150 and notice that the cuts still ignore the section headings — fixed-size never looks at structure.</li>' +
          '<li>Push overlap up and watch the orange grow.</li></ul>' +
          '<p>Overlap is capped below half the size, as most splitters require.</p>',
        scene: function (S2, ctx) {
          var size = ctx.state.cs == null ? 80 : ctx.state.cs;
          var ov = ctx.state.co == null ? 20 : ctx.state.co;
          if (ov > Math.floor(size / 2) - 5) ov = Math.max(0, Math.floor(size / 2) - 5);
          var rs = fixedSplit(T, size, ov);
          var stored = rs.reduce(function (a, r) { return a + r[1] - r[0]; }, 0);
          var cutw = rs.filter(cutsWord).length;
          return [
            title('Fixed-size chunking, live'),
            textPanel(rs, { head: 'SIZE ' + size + ' · OVERLAP ' + ov + ' → ' + rs.length + ' CHUNKS', h: 262 }),
            S.html({
              key: 'ui', x: 50, y: 340, w: 430, h: 150,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:4px">chunk_size = <span id="csv">80</span> characters</div>' +
                '<input id="cs" type="range" min="40" max="160" step="10" value="80" style="width:100%">' +
                '<div style="font-size:14px;font-weight:600;margin:12px 0 4px">chunk_overlap = <span id="cov">20</span> characters</div>' +
                '<input id="co" type="range" min="0" max="60" step="5" value="20" style="width:100%">'
            }),
            S.box({ key: 'st-n', x: 540, y: 345, w: 190, h: 60, tone: 'teal', size: 15, bold: true, text: rs.length + ' chunks' }),
            S.box({ key: 'st-w', x: 760, y: 345, w: 190, h: 60, tone: cutw ? 'red' : 'green', size: 14, text: cutw + ' cut' + (cutw === 1 ? '' : 's') + ' mid-word' }),
            S.box({ key: 'st-d', x: 540, y: 430, w: 410, h: 60, tone: ov ? 'orange' : 'neutral', size: 14, text: stored + ' chars stored for ' + L + ' of text (+' + Math.round(100 * (stored - L) / L) + '% duplicated)' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var cs = el.querySelector('#cs'), co = el.querySelector('#co'), csv = el.querySelector('#csv'), cov = el.querySelector('#cov');
          if (!cs || !co) return;
          var size = ctx.state.cs == null ? 80 : ctx.state.cs;
          var ov = ctx.state.co == null ? 20 : ctx.state.co;
          if (ov > Math.floor(size / 2) - 5) ov = Math.max(0, Math.floor(size / 2) - 5);
          cs.value = String(size); co.value = String(ov);
          csv.textContent = size; cov.textContent = ov;
          function onInput() {
            ctx.state.cs = parseInt(cs.value, 10);
            var mx = Math.max(0, Math.floor(ctx.state.cs / 2) - 5);
            ctx.state.co = Math.min(parseInt(co.value, 10), mx);
            ctx.refresh();
          }
          cs.addEventListener('input', onInput);
          co.addEventListener('input', onInput);
          return function () { cs.removeEventListener('input', onInput); co.removeEventListener('input', onInput); };
        }
      },

      /* ======================= 5. Recursive ======================= */
      {
        chapter: 'Recursive',
        title: 'Cut at natural boundaries first',
        text: '<p>Fixed-size cuts wherever the counter says. A smarter idea: the author already marked where ideas end — blank lines between sections, line breaks, full stops. Cut <i>there</i>.</p>' +
          '<p><span class="term">recursive splitting</span> takes an ordered list of <span class="term">separator</span>s, biggest boundary first:</p>' +
          '<div class="formula">"\\n\\n" (paragraph) → "\\n" (line) → ". " (sentence) → " " (word)</div>' +
          '<p>It splits on the first separator. Any piece that is still longer than the chunk size gets split again with the <b>next</b> separator — and only that piece. Then small neighbouring pieces are packed back together up to the size limit.</p>',
        scene: function () {
          return [
            title('Recursive splitting: biggest boundary first'),
            S.box({ key: 'sep0', x: 120, y: 150, anchor: 'center', w: 150, h: 72, tone: 'orange', mono: true, bold: true, size: 15, text: '"\\n\\n"\nparagraph' }),
            S.box({ key: 'sep1', x: 373, y: 150, anchor: 'center', w: 150, h: 72, tone: 'neutral', mono: true, bold: true, size: 15, text: '"\\n"\nline' }),
            S.box({ key: 'sep2', x: 627, y: 150, anchor: 'center', w: 150, h: 72, tone: 'neutral', mono: true, bold: true, size: 15, text: '". "\nsentence' }),
            S.box({ key: 'sep3', x: 880, y: 150, anchor: 'center', w: 150, h: 72, tone: 'neutral', mono: true, bold: true, size: 15, text: '" "\nword' }),
            S.arrow({ key: 'sa1', from: 'sep0', to: 'sep1', tone: 'muted', label: 'too big?' }),
            S.arrow({ key: 'sa2', from: 'sep1', to: 'sep2', tone: 'muted', label: 'too big?' }),
            S.arrow({ key: 'sa3', from: 'sep2', to: 'sep3', tone: 'muted', label: 'too big?' }),
            S.box({ key: 'merge', x: 500, y: 300, anchor: 'center', w: 560, h: 70, tone: 'teal', size: 14, text: 'then: pack neighbouring small pieces together\nwhile they still fit in chunk_size' }),
            note('Result: cuts fall between sections when possible, between sentences when necessary, and between words only as a last resort.', 420)
          ];
        }
      },
      {
        chapter: 'Recursive',
        title: 'Level 1: split on blank lines',
        text: '<p>Chunk size = <b>150</b>. The text is ' + L + ' characters, too long, so split on <code>"\\n\\n"</code>. That gives <b>' + PARAS.length + ' paragraphs</b> of ' + PARAS.map(function (p) { return p.length; }).join(', ') + ' characters.</p>' +
          '<p>Every one of them fits in 150, so <b>no piece needs a second level</b>. Already the cuts sit exactly between the sections.</p>',
        scene: function () {
          var pos = 0, rs = PARAS.map(function (p) { var r = [pos, pos + p.length]; pos += p.length + 2; return r; });
          return [title('Split on "\\n\\n" → ' + PARAS.length + ' paragraphs'), textPanel(rs)].concat(cards(PARAS, { cols: 4, w: 222, gx: 228, h: 120, size: 11.5, labels: PARAS.map(function (p, i) { return 'para ' + (i + 1); }), good: [] }));
        }
      },
      {
        chapter: 'Recursive',
        title: 'Pack small pieces together',
        text: '<p>Paragraph 1 is just the heading <code>"2. Time Off"</code> (11 characters) — far too small to be a useful chunk. The splitter packs neighbours greedily: 11 + 2 (the <code>\\n\\n</code>) + 137 = <b>150</b> fits exactly, so the heading joins the vacation section. Adding sick leave would overflow, so a new chunk starts.</p>' +
          '<p>Result: <b>' + REC150.length + ' chunks</b>, one per section, each a self-contained answer. Compare with fixed-size: no cut words, no mixed topics, and the vacation chunk carries its own heading.</p>',
        scene: function () {
          var pos = 0, rs = REC150.map(function (c) { var st = T.indexOf(c.text, pos); pos = st + c.text.length; return [st, st + c.text.length]; });
          return [title('Recursive, chunk_size = 150 → ' + REC150.length + ' chunks', 'green'), textPanel(rs)].concat(cards(REC150.map(function (c) { return c.text; }), { cols: 3, w: 290, h: 120, size: 11.5, good: [0] }));
        }
      },
      {
        chapter: 'Recursive',
        title: 'Smaller size: the recursion goes deeper',
        text: '<p>Lower chunk size to <b>120</b>. The vacation paragraph (137 characters) is now too long, so <i>only that paragraph</i> is split again on <code>"\\n"</code>: into the heading (12) and the body (124). The body is still too long, so it goes one level deeper, on <code>". "</code>, into two sentences (73 and 50).</p>' +
          '<p>The other paragraphs fit and are never touched. Labels under each chunk say which separator produced it.</p>' +
          '<p>Chunk 3 is exactly the answer chunk from lesson 1: <i>"New employees receive 20 days of paid vacation per year, accrued monthly."</i></p>',
        scene: function () {
          var pos = 0, rs = REC120.map(function (c) { var st = T.indexOf(c.text, pos); pos = st + c.text.length; return [st, st + c.text.length]; });
          return [title('Recursive, chunk_size = 120 → ' + REC120.length + ' chunks'), textPanel(rs)].concat(cards(REC120.map(function (c) { return c.text; }), {
            cols: 3, w: 290, h: 72, gy: 100, size: 11.5, good: [2],
            labels: REC120.map(function (c, i) { return (i + 1) + ' · by ' + SEPS[c.level].desc; })
          }));
        }
      },
      {
        chapter: 'Recursive',
        title: 'Watch out for orphans',
        text: '<p>Look at chunks 1 and 2: <code>"2. Time Off"</code> and <code>"2.1 Vacation"</code>. When a too-big piece is split, the splitter flushes whatever came before it — so headings end up as tiny <b>orphan</b> chunks, and the body below loses its heading.</p>' +
          '<p>Chunk 4, <i>"Unused days carry over, up to a maximum of 5 days."</i>, is the "days of what?" problem from earlier.</p>' +
          '<div class="note warn">Recursive splitting is the best general-purpose default, but it is not magic. Check your chunks by eye: filter out tiny ones (or merge them forward), and consider adding the section heading to every chunk — two steps from now.</div>',
        scene: function () {
          var pos = 0, rs = REC120.map(function (c) { var st = T.indexOf(c.text, pos); pos = st + c.text.length; return [st, st + c.text.length]; });
          var orphan = []; REC120.forEach(function (c, i) { if (c.text.length < 20) orphan.push(i); });
          return [title('Tiny heading chunks and a body without its heading', 'red'), textPanel(rs)].concat(cards(REC120.map(function (c) { return c.text; }), {
            cols: 3, w: 290, h: 72, gy: 100, size: 11.5, bad: orphan.concat([3]),
            labels: REC120.map(function (c, i) { return (i + 1) + ' · by ' + SEPS[c.level].desc; })
          }));
        }
      },
      {
        chapter: 'Recursive',
        title: 'Recursive splitting in code',
        text: '<p>You rarely write this yourself. LangChain\'s <code>RecursiveCharacterTextSplitter</code> is the most widely used implementation; LlamaIndex and others have equivalents.</p>' +
          '<ul><li><code>separators</code> is the ordered list. The library default is <code>["\\n\\n", "\\n", " ", ""]</code>; we added <code>". "</code> so sentences are tried before words.</li>' +
          '<li><code>length_function</code> decides the unit. <code>len</code> means characters; pass a tokenizer\'s count to measure tokens instead.</li>' +
          '<li><code>chunk_overlap</code> works the same way as before.</li></ul>' +
          '<p>Its details differ slightly from our toy version (for example in how it re-attaches separators), so exact boundaries can differ by a character or two.</p>',
        scene: function () {
          return [
            title('RecursiveCharacterTextSplitter'),
            S.code({
              key: 'rcode', x: 90, y: 76, w: 820, h: 360, title: 'chunk.py', lang: 'py', hl: [4, 5, 6, 7, 10],
              code: 'from langchain_text_splitters import RecursiveCharacterTextSplitter\n\nsplitter = RecursiveCharacterTextSplitter(\n    separators=["\\n\\n", "\\n", ". ", " ", ""],\n    chunk_size=150,          # characters, because...\n    length_function=len,     # ...len counts characters\n    chunk_overlap=0,\n)\n\nchunks = splitter.split_text(page2_text)\nfor c in chunks:\n    print(len(c), repr(c[:40]))'
            }),
            note('Real settings would be closer to chunk_size=1000-3000 characters (or 200-800 tokens) with chunk_overlap around 10-20%.', 460)
          ];
        }
      },

      /* ======================= 6. Structure & meaning ======================= */
      {
        chapter: 'Structure & meaning',
        title: 'Use the document\'s own structure',
        text: '<p>For Markdown, HTML or any format with real headings, you can do better still: split <b>at the headings</b>, and record the headings as metadata.</p>' +
          '<p><code>it-policy.md</code> has one <code>#</code> heading and three <code>##</code> sections, so a header-aware splitter returns <b>' + MDCH.length + ' chunks</b>, each tagged with its place in the document.</p>' +
          '<p>No size was needed at all — the author already decided where each topic ends. (If a section were too long, you would run the recursive splitter inside it.)</p>',
        scene: function () {
          var out = [
            title('Header-aware splitting: it-policy.md'),
            S.code({ key: 'md', x: 30, y: 76, w: 420, h: 380, title: 'it-policy.md', plain: true, hl: [3, 7, 11], code: MD })
          ];
          MDCH.forEach(function (c, i) {
            out.push(S.box({ key: 'md' + i, x: 520, y: 92 + i * 125, w: 450, h: 88, tone: 'teal', size: 13, style: 'text-align:left',
              text: c.text, label: '{h1: "' + c.h1 + '", h2: "' + c.h2 + '"}' }));
            out.push(S.arrow({ key: 'mda' + i, from: 'md@right', to: 'md' + i + '@left', tone: 'teal', width: 1.5 }));
          });
          return out;
        }
      },
      {
        chapter: 'Structure & meaning',
        title: 'Give every chunk its heading',
        text: '<p>Remember the orphan <i>"Unused days carry over, up to a maximum of 5 days."</i>? Its heading was cut off. The fix is cheap: <b>prepend the heading path</b> to each chunk\'s text before embedding it.</p>' +
          '<p>The chunk now says what it is about, so it will be found by a question about vacation, and the LLM reading it in the prompt knows these are vacation days, not sick days.</p>' +
          '<div class="note">Some systems go further and ask an LLM to write a one-sentence context for each chunk ("This chunk is from the Acme handbook\'s time-off section and describes…"). Same idea, more expensive.</div>',
        scene: function () {
          var orphanTxt = REC120[3].text;
          return [
            title('Context in, ambiguity out'),
            S.box({ key: 'cc3', x: 60, y: 110, w: 360, h: 80, tone: 'red', mono: true, size: 13, text: orphanTxt, label: 'chunk as split' }),
            S.arrow({ key: 'ha', from: 'cc3', to: 'enr', tone: 'green', width: 2.5, label: '+ heading path' }),
            S.box({ key: 'enr', x: 560, y: 95, w: 400, h: 110, tone: 'green', mono: true, size: 13, text: 'Acme Handbook › 2. Time Off › 2.1 Vacation\n\n' + orphanTxt, label: 'chunk as embedded' }),
            S.code({ key: 'enrc', x: 180, y: 260, w: 640, h: 150, title: 'enrich.py', lang: 'py', code: 'for c in chunks:\n    path = " › ".join([c.meta["doc_title"], *c.meta["headings"]])\n    c.text_to_embed = f"{path}\\n\\n{c.text}"   # used for search\n    # c.text stays unchanged for display and citation' }),
            note('Embed the enriched text; show the original text. Both live in the same record.', 450)
          ];
        }
      },
      {
        chapter: 'Structure & meaning',
        title: 'Semantic chunking: cut where the meaning changes',
        text: '<p>Structure is not always available. <span class="term">semantic chunking</span> finds boundaries from the meaning itself:</p>' +
          '<ol><li>Split the text into sentences.</li><li>Embed each sentence.</li><li>Compute the similarity of each neighbouring pair.</li><li>Cut wherever the similarity drops below a threshold.</li></ol>' +
          '<p>The bars are the similarities between neighbours, computed as cosine similarity from tiny invented 3-d sentence embeddings (lesson 3 shows how). With threshold <b>' + THRESH + '</b>, the two dips — ' + NSIM.filter(function (s) { return s < THRESH; }).map(function (s) { return s.toFixed(3); }).join(' and ') + ' — become cuts.</p>',
        scene: function () {
          var out = [title('Similarity between neighbouring sentences')];
          SENTS.forEach(function (s, i) {
            out.push(S.box({ key: 'sn' + i, x: 40, y: 78 + i * 70, w: 430, h: 54, tone: 'teal', size: 12.5, text: s.t, label: undefined }));
          });
          out.push(S.bars({ key: 'simb', x: 540, y: 110, w: 400, h: 300, values: NSIM, labels: NSIM.map(function (_, i) { return (i + 1) + '↔' + (i + 2); }), max: 1, tone: 'teal', hl: NSIM.map(function (s, i) { return s < THRESH ? i : -1; }).filter(function (i) { return i >= 0; }), hlTone: 'red', digits: 3, label: 'cosine(sentence i, sentence i+1)' }));
          out.push(S.arrow({ key: 'thr', points: [[540, 110 + 300 * (1 - THRESH)], [940, 110 + 300 * (1 - THRESH)]], head: false, dashed: true, tone: 'red', width: 2 }));
          out.push(S.text({ key: 'thrl', x: 660, y: 104 + 300 * (1 - THRESH), anchor: 'bottom', text: 'threshold ' + THRESH, size: 12.5, tone: 'red', bold: true }));
          NSIM.forEach(function (s, i) {
            if (s < THRESH) {
              var yy = 78 + (i + 1) * 70 - 8;
              out.push(S.arrow({ key: 'cut' + i, points: [[40, yy], [470, yy]], head: false, dashed: true, tone: 'red', width: 2 }));
              out.push(S.text({ key: 'cutl' + i, x: 478, y: yy, anchor: 'left', text: '✂', size: 15, tone: 'red', bold: true }));
            }
          });
          out.push(note('High bar = the two sentences talk about the same thing. A dip (red) = the topic changed, so cut there.', 520));
          return out;
        }
      },
      {
        chapter: 'Structure & meaning',
        title: 'Semantic chunks, and their price',
        text: '<p>Cutting at the dips gives <b>' + SEMGROUPS.length + ' chunks</b>: vacation, sick leave, and the office-time rules (holidays + remote work, which the toy embeddings consider similar). No headings were needed.</p>' +
          '<p>The price: you must embed <b>every sentence</b> before you even start, and chunk sizes become uneven — a long single-topic section becomes one huge chunk unless you also cap the size.</p>' +
          '<div class="note scale">In practice, recursive splitting with sensible sizes is the default; header-aware splitting is used whenever documents have structure; semantic chunking is worth trying when documents are long, unstructured and change topic often. Measure, don\'t guess (lesson 7).</div>',
        scene: function () {
          var out = [title('Groups formed between the dips')];
          var y = 78, gi = 0;
          SEMGROUPS.forEach(function (g, k) {
            var h = g.length * 70 - 16 + 20;
            out.push(S.region({ key: 'sg' + k, x: 30, y: y - 12, w: 460, h: h + 4, title: 'chunk ' + (k + 1), tone: 'green' }));
            g.forEach(function (si2) {
              out.push(S.box({ key: 'sn' + si2, x: 45, y: 78 + si2 * 70 + k * 14, w: 430, h: 50, tone: 'teal', size: 12.5, text: SENTS[si2].t }));
            });
            y += h + 14; gi += g.length;
          });
          out.push(S.box({ key: 'cost1', x: 560, y: 150, w: 380, h: 70, tone: 'orange', size: 14, text: SENTS.length + ' sentence embeddings computed\nbefore a single chunk exists' }));
          out.push(S.box({ key: 'cost2', x: 560, y: 260, w: 380, h: 70, tone: 'orange', size: 14, text: 'uneven sizes — cap them with\na max chunk size as well' }));
          return out;
        }
      },
      {
        chapter: 'Structure & meaning',
        title: 'What leaves this stage: chunk records',
        text: '<p>Whatever splitter you choose, the output is a list of <b>chunk records</b>: the text, the text to embed (with its heading path), and all the metadata inherited from the page — plus a stable <code>id</code> so the chunk can be replaced when the file changes.</p>' +
          '<p>This list is the input to lesson 3, where each <code>text_to_embed</code> becomes one <span class="term">embedding</span> vector.</p>' +
          '<div class="note key">Retrieval can only return chunks that exist. Loading and chunking decide what those chunks are — so most "the RAG system can\'t find it" problems are fixed here, not in the model.</div>',
        scene: function () {
          return [
            title('Ready for embedding'),
            S.code({
              key: 'recs', x: 60, y: 90, w: 600, h: 280, title: 'chunks.json (first record)', lang: 'json', hl: [3, 4],
              code: '{\n  "id": "handbook.pdf#p2#c1",\n  "text": "' + REC150[0].text.replace(/\n/g, '\\n').slice(0, 44) + '…",\n  "text_to_embed": "Acme Handbook › 2. Time Off › …",\n  "source": "handbook.pdf",\n  "page": 2,\n  "section": "2.1 Vacation",\n  "updated": "2026-03-01",\n  "access": "all-employees",\n  "chars": ' + REC150[0].text.length + '\n}'
            }),
            S.box({ key: 'next', x: 840, y: 230, anchor: 'center', w: 220, h: 110, tone: 'purple', bold: true, size: 16, text: 'Embed\n(lesson 3)', sub: 'one vector per chunk' }),
            S.arrow({ key: 'na', from: 'recs@right', to: 'next@left', tone: 'purple', flow: true, width: 3 })
          ];
        }
      }
    ],

    summary: [
      'A <b>loader</b> turns each file into plain text plus <b>metadata</b> (source, page, section). PDFs store positioned glyphs, so extraction needs cleaning: drop headers/footers, re-join hyphenated words, unwrap lines, keep paragraph breaks.',
      'We chunk because one vector per document is a blurry average and whole documents waste the prompt — but chunks too small lose the context that makes them meaningful.',
      '<b>Fixed-size</b> chunking cuts every N characters: simple, but it splits words and mixes topics. <b>Overlap</b> repeats text across boundaries as insurance, at the cost of ⌈(L−o)/(s−o)⌉ chunks.',
      '<b>Recursive</b> splitting cuts at the biggest natural boundary first (paragraph → line → sentence → word) and packs small pieces together — the best general default, but watch for orphan heading chunks.',
      '<b>Header-aware</b> splitting uses the document\'s own structure; prepending the heading path to each chunk fixes context-free chunks. <b>Semantic</b> chunking cuts where neighbouring-sentence similarity dips.',
      'The output is a list of chunk records (text, text to embed, metadata, id) — the input to the embedding step.'
    ],

    quiz: [
      {
        q: 'Your RAG bot keeps quoting "Confidential - internal use only" as part of its answers. Which step most likely went wrong?',
        options: ['The embedding model', 'Cleaning after PDF loading — the repeated footer was not removed', 'The chunk overlap is too small', 'The LLM temperature'],
        answer: 1,
        why: 'Running headers and footers come out of PDF extraction as ordinary text on every page. If cleaning does not drop them, they are glued into chunks and get retrieved and quoted.'
      },
      {
        q: 'With chunk_size = 100 and chunk_overlap = 20, how many chunks does a 500-character text produce with the fixed-size splitter?',
        options: ['5', '6', '7', '8'],
        answer: 1,
        why: 'Windows start every 100 − 20 = 80 characters: 0, 80, 160, 240, 320, 400. The window at 400 reaches the end (400 + 100 = 500), so there are 6. The formula ⌈(500 − 20) / 80⌉ = ⌈6⌉ = 6 agrees.'
      },
      {
        q: 'In recursive splitting with separators ["\\n\\n", "\\n", ". ", " "], when is the ". " separator used?',
        options: ['Always, on every paragraph', 'Only on pieces that are still longer than chunk_size after splitting on "\\n\\n" and "\\n"', 'Only when the text has no blank lines', 'Never, it is a fallback for code'],
        answer: 1,
        why: 'Each separator is applied only to the pieces that are still too long after the previous one. Paragraphs that already fit are never split further.'
      },
      {
        q: 'Why prepend "Acme Handbook › 2. Time Off › 2.1 Vacation" to a chunk before embedding it?',
        options: ['To make the chunk longer, which always improves retrieval', 'So a chunk like "Unused days carry over…" says what it is about, and both search and the LLM know these are vacation days', 'Because embedding models require a title', 'To reduce the number of chunks'],
        answer: 1,
        why: 'Splitting often separates a passage from the heading that gives it meaning. Adding the heading path restores that context for the embedding and for the model reading the prompt, while the original text is still kept for display.'
      },
      {
        q: 'Which statement about chunk overlap is true?',
        options: ['More overlap is always better', 'Overlap makes cuts land at sentence boundaries', 'Overlap repeats text across neighbouring chunks so content near a cut appears whole in one of them, at the cost of more chunks', 'Overlap is only needed for semantic chunking'],
        answer: 2,
        why: 'Overlap does not move the cuts; it makes each window share text with the next. That protects sentences that straddle a boundary but adds chunks, storage and duplicated prompt text, so 10–20% is typical.'
      }
    ]
  });
})();
