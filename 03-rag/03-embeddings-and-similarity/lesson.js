/* RAG 03 — Embedding Models & Similarity.
   One chunk becomes one vector; cosine similarity scores the question against
   every chunk. All numbers are computed below from the toy vectors so the
   steps cannot disagree with each other. */

(function () {
  'use strict';

  /* ---------------- the toy data ---------------- */
  var CHUNKS = [
    { id: 'vac', name: 'vacation', text: 'New employees receive 20 days of paid vacation per year, accrued monthly.' },
    { id: 'sick', name: 'sick leave', text: 'Employees get 10 paid sick days per year.' },
    { id: 'hol', name: 'holidays', text: 'The office is closed on 11 public holidays.' },
    { id: 'rem', name: 'remote work', text: 'Staff may work remotely up to 2 days a week.' },
    { id: 'lap', name: 'laptop', text: 'Lost laptops must be reported to IT within 24 hours.' },
    { id: 'exp', name: 'expenses', text: 'Expense reports are due within 30 days, with receipts.' }
  ];
  var NAMES = CHUNKS.map(function (c) { return c.name; });
  /* toy 3-d embeddings: [time off, money, IT] */
  var E = [[0.9, 0.3, 0.1], [0.8, 0.1, 0.2], [0.5, 0.0, 0.4], [0.3, 0.2, 0.7], [0.1, 0.2, 0.9], [0.1, 0.9, 0.2]];
  var DIMS = ['time off', 'money', 'IT'];
  var QTEXT = 'How many vacation days do new employees get?';
  var Q = [0.8, 0.2, 0.1];

  /* the four questions of the interactive step */
  var QUESTIONS = [
    { label: 'How many vacation days do new employees get?', v: [0.8, 0.2, 0.1] },
    { label: 'What do I do if I lose my laptop?', v: [0.1, 0.1, 0.8] },
    { label: 'When are expense reports due?', v: [0.1, 0.8, 0.1] },
    { label: 'Can I work from home on Fridays?', v: [0.4, 0.1, 0.7] }
  ];

  /* toy token vectors for the vacation chunk; their mean is exactly E[0] */
  var TOKS = ['employees', '20', 'vacation', 'monthly'];
  var TV = [[0.6, 0.4, 0.2], [0.8, 0.5, 0.0], [1.4, 0.1, 0.0], [0.8, 0.2, 0.2]];

  /* ---------------- maths ---------------- */
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { var n = norm(a); return a.map(function (v) { return v / n; }); }
  function cos(a, b) { return dot(a, b) / (norm(a) * norm(b)); }
  function dist(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return Math.sqrt(s); }
  function f(v, d) { return v.toFixed(d == null ? 2 : d); }
  function r2(v) { return Math.round(v * 100) / 100; }

  var POOL = [0, 1, 2].map(function (j) { return TV.reduce(function (s, row) { return s + row[j]; }, 0) / TV.length; });
  var DOT = dot(Q, E[0]);
  var NQ = norm(Q), NV = norm(E[0]);
  var COS = E.map(function (e) { return cos(Q, e); });
  var DOTS = E.map(function (e) { return dot(Q, e); });
  var DISTS = E.map(function (e) { return dist(Q, e); });
  var QU = unit(Q), VU = unit(E[0]);
  var EU = E.map(unit);
  var ORDER = COS.map(function (_, i) { return i; }).sort(function (a, b) { return COS[b] - COS[a]; });

  /* keyword overlap for "How much paid time off do I get?" */
  var KWQ = ['how', 'much', 'paid', 'time', 'off', 'do', 'i', 'get'];
  var KW = CHUNKS.map(function (c) {
    var words = c.text.toLowerCase().replace(/[^a-z0-9 ]/g, '').split(' ');
    return KWQ.filter(function (w) { return words.indexOf(w) >= 0; }).length;
  });

  /* ---------------- shared drawing helpers ---------------- */
  function title(t) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: 'neutral', cls: 'center' });
  }
  function note(t, y, w, x) {
    return LV.S.text({ key: 'note', x: x == null ? 500 : x, y: y || 500, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  /* the six chunk cards stacked on the right */
  function chunkList(o) {
    o = o || {};
    var S = LV.S, out = [], x = o.x == null ? 540 : o.x, w = o.w || 420;
    for (var i = 0; i < CHUNKS.length; i++) {
      var tone = 'teal';
      if (o.hl != null && o.hl.indexOf(i) >= 0) tone = o.hlTone || 'orange';
      out.push(S.box({
        key: 'ch' + i, x: x, y: 96 + i * 62, w: w, h: 50, text: '#' + i + '  ' + CHUNKS[i].text,
        tone: tone, size: 13, cls: 'wrap', style: 'text-align:left;padding:4px 12px',
        dim: o.dim && (o.hl == null || o.hl.indexOf(i) < 0)
      }));
    }
    return out;
  }
  function qBox(x, y, w, extra) {
    var spec = { key: 'q', x: x, y: y, w: w || 330, h: 54, text: QTEXT, tone: 'accent', size: 15, bold: true, cls: 'wrap', label: 'question' };
    if (extra) for (var k in extra) spec[k] = extra[k];
    return LV.S.box(spec);
  }
  function model(x, y, extra) {
    var spec = { key: 'model', x: x, y: y, w: 170, h: 70, text: 'embedding\nmodel', tone: 'purple', bold: true, size: 15, anchor: 'center', sub: 'one network, frozen' };
    if (extra) for (var k in extra) spec[k] = extra[k];
    return LV.S.box(spec);
  }
  function eMatrix(x, y, extra) {
    var spec = { key: 'E', x: x, y: y, data: E, cell: 62, cellH: 34, digits: 1, tone: 'teal', rowLabels: NAMES, rowLabelW: 92, colLabels: DIMS, label: 'chunk embeddings E', showShape: '6 × 3' };
    if (extra) for (var k in extra) spec[k] = extra[k];
    return LV.S.matrix(spec);
  }
  function qVec(x, y, extra) {
    var spec = { key: 'qv', x: x, y: y, values: Q, cell: 62, cellH: 34, digits: 1, tone: 'accent', label: 'question vector q', showShape: '3' };
    if (extra) for (var k in extra) spec[k] = extra[k];
    return LV.S.vector(spec);
  }

  /* ---- the 2-D picture: x = "time off", y = "IT" ---- */
  var PX0 = 90, PY0 = 520, PS = 380;
  function px(v) { return PX0 + v[0] * PS; }
  function py(v) { return PY0 - v[2] * PS; }
  var LBL = {   /* where each point's label sits, relative to the point */
    vac: [12, -2, 'left'], sick: [0, -14, 'bottom'], hol: [12, -2, 'left'], rem: [12, -2, 'left'],
    lap: [12, -2, 'left'], exp: [12, -2, 'left']
  };
  function plot(o) {
    o = o || {};
    var S = LV.S, out = [];
    var svg = '<svg width="440" height="460" viewBox="0 0 440 460" style="overflow:visible">' +
      '<line x1="40" y1="420" x2="430" y2="420" stroke="var(--muted)" stroke-width="1.5"/>' +
      '<line x1="40" y1="420" x2="40" y2="20" stroke="var(--muted)" stroke-width="1.5"/>' +
      '<line x1="230" y1="420" x2="230" y2="20" stroke="var(--border)" stroke-dasharray="3 4"/>' +
      '<line x1="40" y1="230" x2="430" y2="230" stroke="var(--border)" stroke-dasharray="3 4"/>' +
      '<text x="430" y="458" text-anchor="end" font-size="13" fill="var(--muted)">time off →</text>' +
      '<text x="48" y="14" text-anchor="start" font-size="13" fill="var(--muted)">↑ IT</text>' +
      '<text x="36" y="438" text-anchor="end" font-size="12" fill="var(--muted)">0</text>' +
      '<text x="230" y="438" text-anchor="middle" font-size="12" fill="var(--muted)">0.5</text>' +
      '<text x="420" y="438" text-anchor="middle" font-size="12" fill="var(--muted)">1.0</text>' +
      '<text x="34" y="44" text-anchor="end" font-size="12" fill="var(--muted)">1.0</text>' +
      '<text x="34" y="234" text-anchor="end" font-size="12" fill="var(--muted)">0.5</text>' +
      '</svg>';
    out.push(S.html({ key: 'axes', x: PX0 - 40, y: PY0 - 420, w: 440, h: 460, html: svg, allowOverlap: true }));
    out.push(S.box({ key: 'org', x: PX0, y: PY0, w: 6, h: 6, anchor: 'center', text: '', tone: 'muted', style: 'border-radius:50%;padding:0', allowOverlap: true }));
    for (var i = 0; i < E.length; i++) {
      var id = CHUNKS[i].id, hot = o.hl && o.hl.indexOf(i) >= 0;
      var dimP = o.dimOthers && !hot;
      out.push(S.box({
        key: 'pt_' + id, x: px(E[i]), y: py(E[i]), w: 14, h: 14, anchor: 'center', text: '',
        tone: hot ? 'orange' : 'teal', style: 'border-radius:50%;padding:0', from: o.from ? o.from(i) : undefined, dim: dimP, allowOverlap: true
      }));
      var L = LBL[id];
      out.push(S.text({ key: 'pl_' + id, x: px(E[i]) + L[0], y: py(E[i]) + L[1], anchor: L[2], text: CHUNKS[i].name, size: 13, tone: hot ? 'orange' : 'teal', bold: hot, dim: dimP }));
      if (o.rays && (o.rays === true || o.rays.indexOf(i) >= 0)) {
        out.push(S.arrow({ key: 'ray_' + id, from: 'org@center', to: 'pt_' + id + '@center', tone: hot ? 'orange' : 'teal', gap: 7, width: hot ? 2.5 : 1.5, dim: dimP }));
      }
    }
    if (o.query) {
      out.push(S.box({ key: 'pt_q', x: px(Q), y: py(Q), w: 16, h: 16, anchor: 'center', text: '', tone: 'accent', style: 'border-radius:50%;padding:0', glow: true, from: o.qFrom, allowOverlap: true }));
      out.push(S.text({ key: 'pl_q', x: px(Q) - 4, y: py(Q) + 16, anchor: 'top', text: 'question', size: 13, bold: true, tone: 'accent' }));
      if (o.rays) out.push(S.arrow({ key: 'ray_q', from: 'org@center', to: 'pt_q@center', tone: 'accent', gap: 8, width: 2.5 }));
    }
    return out;
  }

  /* bars of cosine scores */
  function scoreBars(values, o) {
    o = o || {};
    return LV.S.bars({
      key: 'sc', x: o.x == null ? 540 : o.x, y: o.y == null ? 110 : o.y, w: o.w || 420, h: o.h || 300,
      values: values, labels: o.labels || NAMES, max: 1, tone: 'green', hl: o.hl, digits: 3,
      label: o.label || 'cosine similarity with the question'
    });
  }

  LV.create({
    title: 'Embedding Models & Similarity',

    glossary: {
      'embedding': 'A fixed-length list of numbers (a vector) that represents the meaning of a piece of text. Texts with similar meaning get vectors that point in similar directions.',
      'embedding model': 'A neural network — usually a small transformer encoder — that reads a piece of text and outputs one embedding vector for it.',
      'chunk': 'A short passage cut out of a document, typically a few hundred tokens, that is embedded and retrieved as one unit.',
      'keyword search': 'Finding documents by counting the words they share with the query. Fast and exact, but blind to synonyms.',
      'token': 'A piece of text — a word or part of a word — that a language model reads as one unit.',
      'pooling': 'Squashing many per-token vectors into one vector for the whole text, for example by averaging them (mean pooling).',
      'mean pooling': 'Averaging the token vectors column by column, so n token vectors of size d become one vector of size d.',
      'dimension': 'One position in a vector. A 384-dimensional embedding is a list of 384 numbers.',
      'dot product': 'Multiply two vectors position by position and add everything up. One number comes out; bigger means more aligned (and longer).',
      'norm': 'The length of a vector: the square root of the sum of its squared entries, written |v|.',
      'cosine similarity': 'The dot product of two vectors divided by both their lengths. It is the cosine of the angle between them: 1 = same direction, 0 = unrelated, −1 = opposite.',
      'unit vector': 'A vector whose length is exactly 1. Dividing any vector by its norm gives the unit vector pointing the same way.',
      'normalise': 'Divide a vector by its own length so that it becomes a unit vector. After normalising, dot product equals cosine similarity.',
      'Euclidean distance': 'The straight-line distance between two points: the square root of the sum of squared differences.',
      'top-k': 'Keep only the k highest-scoring chunks and pass those on. k is usually between 3 and 10.',
      'contrastive learning': 'Training by pairs: pull the vectors of matching texts together and push non-matching texts apart.',
      'bi-encoder': 'An embedding setup where the question and each chunk are encoded separately, so chunk vectors can be computed once, ahead of time.',
      'context window': 'The maximum number of tokens a model can read at once. Text beyond it is cut off.'
    },

    steps: [
      /* ============ chapter 1: the problem ============ */
      {
        chapter: 'The problem',
        title: 'Six chunks and one question',
        text: '<p>On the right are six <span class="term">chunk</span>s, cut from the Acme Corp Employee Handbook in the previous lesson. ' +
          'On the left is a <span class="c-accent">question</span> from an employee.</p>' +
          '<p>Retrieval has one job: pick the chunk that answers the question — here, <span class="c-teal">#0</span>, the vacation policy — ' +
          'so it can be pasted into the LLM\'s prompt.</p>' +
          '<p>This lesson is about how a computer decides which chunk is "about" the question.</p>',
        scene: function (S) {
          return [
            title('Which chunk answers the question?'),
            qBox(60, 260, 360),
            chunkList(),
            S.text({ key: 'qq', x: 240, y: 360, anchor: 'top', w: 330, cls: 'wrap center', size: 14, tone: 'muted', text: 'We need a score for every chunk, then we keep the best ones.' })
          ];
        }
      },
      {
        chapter: 'The problem',
        title: 'Counting shared words fails',
        text: '<p>The obvious approach is <span class="term">keyword search</span>: count the words a chunk shares with the question. ' +
          'Suppose the employee phrases it as <i>"How much paid time off do I get?"</i></p>' +
          '<p>The vacation chunk shares only one word, <code>paid</code>. The sick-leave chunk shares two, <code>paid</code> and <code>get</code>. ' +
          'Keyword counting puts the <span class="c-red">wrong chunk</span> first.</p>' +
          '<p>"Time off" and "vacation" mean the same thing, but they have no letters in common, so word counting cannot connect them.</p>',
        deeper: '<p>Real keyword search (BM25, which you will meet in the advanced-retrieval lesson) also weighs rare words more than common ones, and it is still useful for exact names and codes. ' +
          'But it has the same blind spot: it only matches words, not meanings.</p>',
        scene: function (S) {
          return [
            title('Keyword overlap with "How much paid time off do I get?"'),
            S.box({ key: 'q', x: 60, y: 260, w: 360, h: 54, text: 'How much paid time off do I get?', tone: 'accent', size: 15, bold: true, cls: 'wrap', label: 'question, rephrased' }),
            S.bars({ key: 'kw', x: 540, y: 110, w: 420, h: 290, values: KW, labels: NAMES, max: 3, tone: 'muted', hl: KW.indexOf(Math.max.apply(null, KW)), digits: 0, label: 'shared words' }),
            S.box({ key: 'bad', x: 750, y: 480, anchor: 'top', w: 420, h: 46, text: 'Top hit: sick leave — the wrong chunk', tone: 'red', bold: true, size: 15 }),
            S.text({ key: 'qq', x: 240, y: 360, anchor: 'top', w: 330, cls: 'wrap center', size: 14, tone: 'muted', text: '"time off" and "vacation" share no words, so the right chunk scores only 1.' })
          ];
        }
      },
      {
        chapter: 'The problem',
        title: 'What we want instead: coordinates for meaning',
        text: '<p>We want a way to turn any text into a short list of numbers — an <span class="term">embedding</span> — such that ' +
          'texts that <b>mean</b> similar things get similar numbers, whatever words they use.</p>' +
          '<p>Then "time off" and "vacation" land close together, and comparing meanings becomes comparing numbers.</p>' +
          '<div class="note analogy">Think of GPS coordinates. Two cafés on the same street have nearly the same coordinates even if their names have nothing in common. An embedding is a coordinate for meaning.</div>',
        scene: function (S) {
          return [
            title('Text in, numbers out — similar meaning, similar numbers'),
            S.box({ key: 'w1', x: 100, y: 180, w: 220, h: 50, text: '"paid time off"', tone: 'accent', mono: true, size: 15 }),
            S.box({ key: 'w2', x: 100, y: 270, w: 220, h: 50, text: '"vacation days"', tone: 'teal', mono: true, size: 15 }),
            S.box({ key: 'w3', x: 100, y: 360, w: 220, h: 50, text: '"lost laptop"', tone: 'teal', mono: true, size: 15 }),
            S.vector({ key: 'v1', x: 600, y: 185, values: [0.8, 0.2, 0.1], digits: 1, cell: 62, cellH: 38, tone: 'accent' }),
            S.vector({ key: 'v2', x: 600, y: 275, values: [0.9, 0.3, 0.1], digits: 1, cell: 62, cellH: 38, tone: 'teal' }),
            S.vector({ key: 'v3', x: 600, y: 365, values: [0.1, 0.2, 0.9], digits: 1, cell: 62, cellH: 38, tone: 'teal' }),
            S.arrow({ key: 'a1', from: 'w1', to: 'v1', tone: 'muted' }),
            S.arrow({ key: 'a2', from: 'w2', to: 'v2', tone: 'muted' }),
            S.arrow({ key: 'a3', from: 'w3', to: 'v3', tone: 'muted' }),
            S.text({ key: 'same', x: 820, y: 240, anchor: 'left', text: '← nearly\n    the same', size: 14, bold: true, tone: 'green' }),
            S.text({ key: 'diff', x: 820, y: 384, anchor: 'left', text: '← very\n    different', size: 14, bold: true, tone: 'muted' }),
            note('The numbers here are a toy. The next chapter shows where real ones come from.', 480)
          ];
        }
      },
      {
        chapter: 'The problem',
        title: 'The plan: embed everything, then compare',
        text: '<p>The whole lesson in one picture:</p>' +
          '<ol><li><b>Ahead of time</b>, run every chunk through an <span class="term">embedding model</span> and store its vector.</li>' +
          '<li><b>When a question arrives</b>, run it through the <i>same</i> model.</li>' +
          '<li>Score the question vector against every chunk vector and keep the best few.</li></ol>' +
          '<p>Step 1 happens once per document. Steps 2 and 3 happen on every question, so they must be fast.</p>',
        scene: function (S) {
          return [
            title('Embed once, compare on every question'),
            S.region({ key: 'off', x: 40, y: 90, w: 920, h: 190, title: 'offline — once per document', tone: 'teal' }),
            S.region({ key: 'on', x: 40, y: 320, w: 920, h: 190, title: 'online — on every question', tone: 'accent' }),
            S.doc({ key: 'docs', x: 90, y: 125, w: 110, h: 130, icon: '📄', title: 'handbook.pdf', lines: 5, tone: 'teal' }),
            S.box({ key: 'm1', x: 400, y: 190, w: 170, h: 64, anchor: 'center', text: 'embedding\nmodel', tone: 'purple', bold: true }),
            S.box({ key: 'st', x: 760, y: 190, w: 220, h: 64, anchor: 'center', text: '6 chunk vectors\n(stored)', tone: 'teal', bold: true }),
            S.box({ key: 'q2', x: 160, y: 420, w: 200, h: 64, anchor: 'center', text: 'question', tone: 'accent', bold: true }),
            S.box({ key: 'm2', x: 400, y: 420, w: 170, h: 64, anchor: 'center', text: 'same embedding\nmodel', tone: 'purple', bold: true }),
            S.box({ key: 'cmp', x: 760, y: 420, w: 220, h: 64, anchor: 'center', text: 'score vs every chunk\n→ keep top k', tone: 'green', bold: true }),
            S.arrow({ key: 'f1', from: 'docs', to: 'm1', tone: 'teal', flow: true }),
            S.arrow({ key: 'f2', from: 'm1', to: 'st', tone: 'teal', flow: true }),
            S.arrow({ key: 'f3', from: 'q2', to: 'm2', tone: 'accent', flow: true }),
            S.arrow({ key: 'f4', from: 'm2', to: 'cmp', tone: 'accent', flow: true }),
            S.arrow({ key: 'f5', from: 'st', to: 'cmp', tone: 'teal', dashed: true }),
            note('The rest of this lesson walks through both rows with real numbers.', 535)
          ];
        }
      },

      /* ============ chapter 2: text to vector ============ */
      {
        chapter: 'Text → vector',
        title: 'One chunk goes into the model',
        text: '<p>Take chunk <span class="c-teal">#0</span>, the vacation policy, and feed it to the <span class="c-purple">embedding model</span>.</p>' +
          '<p>Out comes a vector of 3 numbers: <code>[0.9, 0.3, 0.1]</code>. That is the chunk\'s embedding — its coordinates.</p>' +
          '<p>In this lesson the 3 positions have friendly names — <i>time off</i>, <i>money</i>, <i>IT</i> — so you can read them. The next steps open the box to see how the numbers are made.</p>',
        scene: function (S) {
          return [
            title('chunk → embedding model → one vector'),
            S.box({ key: 'ch0', x: 60, y: 230, w: 300, h: 80, text: CHUNKS[0].text, tone: 'teal', size: 14, cls: 'wrap', label: 'chunk #0' }),
            model(500, 270),
            S.vector({ key: 'v0', x: 650, y: 252, values: E[0], digits: 1, cell: 62, cellH: 38, tone: 'teal', label: 'embedding of chunk #0', labels: DIMS, showShape: '3' }),
            S.arrow({ key: 'a1', from: 'ch0', to: 'model', tone: 'teal', flow: true }),
            S.arrow({ key: 'a2', from: 'model', to: 'v0', tone: 'teal', flow: true })
          ];
        }
      },
      {
        chapter: 'Text → vector',
        title: 'Inside: the text becomes tokens',
        text: '<p>The embedding model is a transformer, like the ones in the LLM section. It starts the same way: the text is split into <span class="term">token</span>s.</p>' +
          '<p>The real chunk is about 16 tokens. To keep every number visible we follow a toy version with just four: ' +
          '<code>employees</code>, <code>20</code>, <code>vacation</code>, <code>monthly</code>.</p>',
        scene: function (S) {
          var out = [title('Step 1 inside the model: tokenise'),
            S.box({ key: 'ch0', x: 60, y: 120, w: 300, h: 80, text: CHUNKS[0].text, tone: 'teal', size: 14, cls: 'wrap', label: 'chunk #0' }),
            S.region({ key: 'inside', x: 420, y: 90, w: 540, h: 420, title: 'inside the embedding model', tone: 'purple' })];
          for (var i = 0; i < TOKS.length; i++) {
            out.push(S.token({ key: 'tk' + i, x: 520, y: 170 + i * 70, anchor: 'center', text: TOKS[i], tone: 'accent', size: 15, from: 'ch0', delay: i * 80 }));
          }
          out.push(S.arrow({ key: 'a1', from: 'ch0@right', to: 'inside@left', tone: 'teal', flow: true }));
          out.push(note('Four tokens instead of sixteen, so every number fits on screen. The arithmetic is identical for any length.', 530, 760));
          return out;
        }
      },
      {
        chapter: 'Text → vector',
        title: 'Every token gets its own vector',
        text: '<p>The transformer layers turn each token into a vector, and — because of self-attention — each vector already reflects the tokens around it. ' +
          '<code>vacation</code> here is "vacation in an HR policy", not "vacation in a travel ad".</p>' +
          '<p>Four tokens, three numbers each: a <b>(4, 3)</b> matrix. But we want <b>one</b> vector for the whole chunk, not four.</p>',
        scene: function (S) {
          var out = [title('Step 2: one contextual vector per token  →  (4, 3)'),
            S.box({ key: 'ch0', x: 60, y: 120, w: 300, h: 80, text: CHUNKS[0].text, tone: 'teal', size: 14, cls: 'wrap', label: 'chunk #0', dim: true }),
            S.region({ key: 'inside', x: 420, y: 90, w: 540, h: 420, title: 'inside the embedding model', tone: 'purple' })];
          for (var i = 0; i < TOKS.length; i++) {
            out.push(S.token({ key: 'tk' + i, x: 520, y: 170 + i * 70, anchor: 'center', text: TOKS[i], tone: 'accent', size: 15 }));
          }
          out.push(S.matrix({ key: 'TV', x: 640, y: 128, data: TV, cell: 62, cellH: 38, gap: 32, digits: 1, tone: 'purple', colLabels: DIMS, showShape: '4 × 3', cellFrom: 'tk0', stagger: 30 }));
          out.push(note('Same model, same weights for every chunk — only the input text changes.', 530, 760));
          return out;
        }
      },
      {
        chapter: 'Text → vector',
        title: 'Mean pooling: average the columns',
        text: '<p>The simplest way to get one vector is <span class="term">mean pooling</span>: average each column.</p>' +
          '<div class="formula">time off = (0.6 + 0.8 + 1.4 + 0.8) / 4 = ' + f(POOL[0], 1) + '</div>' +
          '<p>Do the same for <i>money</i> and <i>IT</i> and you get <code>[' + POOL.map(function (v) { return f(v, 1); }).join(', ') + ']</code> — exactly the embedding of chunk #0.</p>' +
          '<p>Averaging works because every token votes on what the chunk is about. One token (<code>vacation</code>) shouts "time off" loudly, and the average keeps that.</p>',
        deeper: '<p>Some models instead keep only the vector of a special first token (<code>[CLS]</code>) or the last token, and train that position to summarise the text. ' +
          'Which pooling a model uses is fixed by how it was trained — you never choose it yourself, the library does it for you.</p>',
        code: 'H = out.last_hidden_state[0]  # (4, 3)\nv = H.mean(dim=0)             # (3,)',
        codeTitle: 'mean pooling in PyTorch',
        scene: function (S) {
          var out = [title('Step 3: average the 4 rows  →  one vector (3,)'),
            S.box({ key: 'ch0', x: 60, y: 120, w: 300, h: 80, text: CHUNKS[0].text, tone: 'teal', size: 14, cls: 'wrap', label: 'chunk #0', dim: true }),
            S.region({ key: 'inside', x: 420, y: 90, w: 540, h: 420, title: 'inside the embedding model', tone: 'purple' })];
          for (var i = 0; i < TOKS.length; i++) {
            out.push(S.token({ key: 'tk' + i, x: 520, y: 170 + i * 70, anchor: 'center', text: TOKS[i], tone: 'accent', size: 15, dim: true }));
          }
          out.push(S.matrix({ key: 'TV', x: 640, y: 128, data: TV, cell: 62, cellH: 38, gap: 32, digits: 1, tone: 'purple', colLabels: DIMS, showShape: '4 × 3', hl: { cols: [0], tone: 'orange' } }));
          out.push(S.box({ key: 'work', x: 60, y: 300, w: 320, h: 54, text: '(0.6+0.8+1.4+0.8) / 4 = ' + f(POOL[0], 1), tone: 'orange', mono: true, size: 14, bold: true, label: 'column 0, averaged' }));
          out.push(S.vector({ key: 'v0', x: 90, y: 410, values: POOL.map(r2), digits: 1, cell: 62, cellH: 38, tone: 'teal', label: 'embedding of chunk #0', showShape: '3', from: 'TV' }));
          return out;
        }
      },
      {
        chapter: 'Text → vector',
        title: 'Any length in, the same size out',
        text: '<p>Look at the shapes: <b>(4 tokens, 3)</b> went in, <b>(3,)</b> came out. A chunk of 400 tokens would give a (400, 3) matrix — and still pool down to <b>(3,)</b>.</p>' +
          '<p>That fixed size is the point. Every chunk, every question, whatever its length, becomes a vector of the same length, so any two can be compared.</p>' +
          '<div class="note scale">Real embedding models output far more than 3 numbers: <b>384</b> (all-MiniLM-L6-v2), <b>768</b> (bge-base, e5-base), <b>1536</b> (OpenAI text-embedding-3-small) or <b>3072</b> (text-embedding-3-large). Each position is a <span class="term">dimension</span>.</div>',
        scene: function (S) {
          return [
            title('(n tokens, d)  →  pool  →  (d,)'),
            S.box({ key: 'sh1', x: 80, y: 150, w: 240, h: 60, text: '4 tokens → (4, 3)', tone: 'purple', mono: true, size: 16, bold: true }),
            S.box({ key: 'sh2', x: 80, y: 250, w: 240, h: 60, text: '16 tokens → (16, 3)', tone: 'purple', mono: true, size: 16, bold: true }),
            S.box({ key: 'sh3', x: 80, y: 350, w: 240, h: 60, text: '400 tokens → (400, 3)', tone: 'purple', mono: true, size: 16, bold: true }),
            S.box({ key: 'pool', x: 470, y: 280, w: 120, h: 60, anchor: 'center', text: 'mean\npool', tone: 'orange', bold: true }),
            S.box({ key: 'out', x: 800, y: 280, w: 200, h: 60, anchor: 'center', text: 'always (3,)', tone: 'teal', mono: true, size: 17, bold: true }),
            S.arrow({ key: 'p1', from: 'sh1@right', to: 'pool@left', tone: 'muted' }),
            S.arrow({ key: 'p2', from: 'sh2@right', to: 'pool@left', tone: 'muted' }),
            S.arrow({ key: 'p3', from: 'sh3@right', to: 'pool@left', tone: 'muted' }),
            S.arrow({ key: 'p4', from: 'pool', to: 'out', tone: 'teal', flow: true, width: 2.5 }),
            note('In a real model, replace 3 with 384, 768 or 1536. The shapes work the same way.', 470)
          ];
        }
      },
      {
        chapter: 'Text → vector',
        title: 'All six chunks, one matrix',
        text: '<p>Run every chunk through the model and stack the results: six chunks × 3 numbers = a <b>(6, 3)</b> matrix <span class="c-teal">E</span>. Row <i>i</i> is chunk <i>#i</i>.</p>' +
          '<p>Read across a row and you can see what each chunk is about: vacation is high on <i>time off</i>, laptop is high on <i>IT</i>, expenses is high on <i>money</i>.</p>' +
          '<div class="note warn">Real embedding dimensions have <b>no names</b>. Nobody decides that position 17 means "time off" — meaning is spread across hundreds of positions in ways no person can read. The labels here are a teaching aid only.</div>',
        scene: function (S) {
          return [
            title('Every chunk embedded once:  E  is  (6, 3)'),
            chunkList({ x: 30, w: 400 }),
            eMatrix(560, 110, { stagger: 25, cellFrom: 'model' }),
            model(745, 520, { w: 150, h: 50, sub: null, text: 'embedding model' }),
            S.arrow({ key: 'a1', from: 'model@top', to: 'E@bottom', tone: 'teal', flow: true })
          ];
        }
      },
      {
        chapter: 'Text → vector',
        title: 'The question goes through the same model',
        text: '<p>At question time, the <span class="c-accent">question</span> is embedded with the <b>same</b> model: ' +
          '<code>q = [' + Q.join(', ') + ']</code>, shape <b>(3,)</b>.</p>' +
          '<p>High on <i>time off</i>, low on everything else — it already looks a lot like row 0 of E.</p>' +
          '<div class="note warn">The question and the chunks must be embedded by the same model. Vectors from two different models live in unrelated coordinate systems, so comparing them is like comparing a GPS position with a street address — the numbers mean nothing to each other.</div>',
        scene: function (S) {
          return [
            title('q = embed(question), shape (3,)'),
            qBox(40, 150, 330),
            model(200, 330),
            qVec(90, 430, { labels: DIMS }),
            S.arrow({ key: 'a1', from: 'q', to: 'model', tone: 'accent', flow: true }),
            S.arrow({ key: 'a2', from: 'model', to: 'qv', tone: 'accent', flow: true }),
            eMatrix(560, 110, { hl: { rows: [0], tone: 'teal' } }),
            S.text({ key: 'look', x: 760, y: 430, anchor: 'top', w: 360, cls: 'wrap center', size: 14, tone: 'muted', text: 'q looks a lot like the vacation row. Next: measure "looks a lot like" precisely.' })
          ];
        }
      },

      /* ============ chapter 3: meaning as geometry ============ */
      {
        chapter: 'Meaning as geometry',
        title: 'A vector is a point',
        text: '<p>Any vector can be drawn as a point. We have 3 dimensions but a screen has 2, so this picture shows two of them: ' +
          '<i>time off</i> across, <i>IT</i> up. (The <i>money</i> axis is hidden — keep that in mind for expenses.)</p>' +
          '<p>Each row of E flies out and lands at its coordinates. Vacation is at (0.9, 0.1); laptop is at (0.1, 0.9).</p>',
        scene: function (S) {
          return [
            title('Each chunk embedding drawn as a point'),
            plot({ from: function (i) { return 'E[' + i + '][0]'; } }),
            eMatrix(560, 110, { hl: { cols: [0, 2], tone: 'orange' } }),
            S.text({ key: 'side', x: 760, y: 430, anchor: 'top', w: 360, cls: 'wrap center', size: 14, tone: 'muted', text: 'Plotted: column 0 (time off) across and column 2 (IT) up.' })
          ];
        }
      },
      {
        chapter: 'Meaning as geometry',
        title: 'Similar meanings sit together',
        text: '<p>Look at where the points fell. <b>Vacation, sick leave and holidays</b> cluster at the bottom right — all about time off. ' +
          '<b>Laptop and remote work</b> sit up the IT axis.</p>' +
          '<p>Nobody told the model to group them. It learned during training that these texts are used in similar ways, and similar usage became nearby coordinates.</p>' +
          '<p>Expenses looks close to the origin only because its big number is on the hidden <i>money</i> axis.</p>',
        scene: function (S) {
          return [
            title('Nearby points = related meanings'),
            plot({ hl: [0, 1, 2] }),
            S.region({ key: 'cl1', x: 250, y: 330, w: 230, h: 180, title: 'time off', tone: 'orange' }),
            S.region({ key: 'cl2', x: 92, y: 140, w: 226, h: 160, title: 'IT', tone: 'teal' }),
            S.box({ key: 'k', x: 560, y: 200, w: 400, h: 120, text: 'The embedding model has turned "what is this text about?" into "where is this point?". Retrieval is now a geometry problem.', tone: 'green', size: 15, cls: 'wrap' })
          ];
        }
      },
      {
        chapter: 'Meaning as geometry',
        title: 'The question lands among the time-off chunks',
        text: '<p>Now drop the <span class="c-accent">question</span> vector <code>q = [0.8, 0.2, 0.1]</code> onto the same picture.</p>' +
          '<p>It lands right next to vacation and sick leave. Already, by eye, you can see which chunks will be retrieved.</p>' +
          '<p>What we need now is a <b>number</b> for "how close", so a computer can rank all the chunks without looking at a picture.</p>',
        scene: function (S) {
          return [
            title('The question is a point in the same space'),
            plot({ query: true, qFrom: 'qv', hl: [0, 1] }),
            qVec(620, 150),
            S.text({ key: 'side', x: 760, y: 280, anchor: 'top', w: 360, cls: 'wrap center', size: 14, tone: 'muted', text: 'Same model, same axes — so the question can be placed right among the chunks.' })
          ];
        }
      },
      {
        chapter: 'Meaning as geometry',
        title: 'Direction matters more than length',
        text: '<p>Draw each vector as an arrow from the origin. Vacation and the question point in almost the <b>same direction</b>; laptop points somewhere else entirely.</p>' +
          '<p>For embeddings, direction carries the meaning. Length tends to reflect things like how long or how "typical" a text is, which is not what we are asking about.</p>' +
          '<p>So the score we want is about the <b>angle</b> between two arrows: small angle, similar meaning.</p>',
        scene: function (S) {
          return [
            title('Small angle between arrows = similar meaning'),
            plot({ query: true, hl: [0], rays: [0, 4], dimOthers: false }),
            S.box({ key: 'k', x: 560, y: 180, w: 400, h: 140, text: 'question ↔ vacation: almost the same direction (tiny angle).\n\nquestion ↔ laptop: very different direction (large angle).', tone: 'orange', size: 15, cls: 'wrap' })
          ];
        }
      },

      /* ============ chapter 4: measuring similarity ============ */
      {
        chapter: 'Measuring similarity',
        title: 'Start with the dot product',
        text: '<p>The <span class="term">dot product</span> from the neural-networks section: multiply position by position, then add.</p>' +
          '<div class="formula">q · v = 0.8×0.9 + 0.2×0.3 + 0.1×0.1 = 0.72 + 0.06 + 0.01 = ' + f(DOT) + '</div>' +
          '<p>Big when the two vectors are big in the same positions. The question and vacation are both big on <i>time off</i>, and that product (0.72) does most of the work.</p>',
        code: 'import numpy as np\nq = np.array([0.8, 0.2, 0.1])\nv = np.array([0.9, 0.3, 0.1])\nprint(q @ v)   # 0.79',
        scene: function (S) {
          return [
            title('q · vacation = ' + f(DOT)),
            qVec(140, 140, { labels: DIMS }),
            S.vector({ key: 'vv', x: 140, y: 270, values: E[0], cell: 62, cellH: 34, digits: 1, tone: 'teal', label: 'vacation vector v', showShape: '3' }),
            S.box({ key: 'work', x: 560, y: 175, w: 380, h: 60, text: '0.72 + 0.06 + 0.01 = ' + f(DOT), tone: 'orange', mono: true, size: 17, bold: true, label: 'multiply pairs, then add' }),
            S.arrow({ key: 'd0', from: 'qv[0]', to: 'vv[0]', tone: 'orange', dashed: true }),
            S.arrow({ key: 'd1', from: 'qv[1]', to: 'vv[1]', tone: 'orange', dashed: true }),
            S.arrow({ key: 'd2', from: 'qv[2]', to: 'vv[2]', tone: 'orange', dashed: true }),
            note('One number out. But on its own, is 0.79 a lot? We cannot tell yet.', 430)
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'The catch: dot product rewards length',
        text: '<p>Double the vacation vector to <code>[1.8, 0.6, 0.2]</code>. It points in exactly the same direction — same meaning — but the dot product doubles to <b>' + f(2 * DOT) + '</b>.</p>' +
          '<p>So a chunk with a "longer" vector would beat a better-matching chunk just for being long. ' +
          'We need to take length out of the score and keep only direction.</p>',
        scene: function (S) {
          return [
            title('Same direction, twice as long  →  twice the dot product'),
            qVec(140, 140),
            S.vector({ key: 'vv', x: 140, y: 270, values: E[0], cell: 62, cellH: 34, digits: 1, tone: 'teal', label: 'vacation vector v', showShape: '3' }),
            S.vector({ key: 'v2x', x: 140, y: 400, values: E[0].map(function (v) { return 2 * v; }), cell: 62, cellH: 34, digits: 1, tone: 'red', label: '2v — same direction', showShape: '3' }),
            S.box({ key: 'work', x: 560, y: 175, w: 380, h: 60, text: 'q · v  = ' + f(DOT), tone: 'teal', mono: true, size: 17, bold: true, label: 'original' }),
            S.box({ key: 'work2', x: 560, y: 400, w: 380, h: 60, text: 'q · 2v = ' + f(2 * DOT), tone: 'red', mono: true, size: 17, bold: true, label: 'doubled — score doubled, meaning did not' })
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Measure each vector\'s length',
        text: '<p>The length of a vector is its <span class="term">norm</span>: square each entry, add them, take the square root. It is Pythagoras in 3 dimensions.</p>' +
          '<div class="formula">|q| = √(0.8² + 0.2² + 0.1²) = √0.69 = ' + f(NQ, 4) + '</div>' +
          '<div class="formula">|v| = √(0.9² + 0.3² + 0.1²) = √0.91 = ' + f(NV, 4) + '</div>',
        code: 'np.linalg.norm(q)   # 0.8307\nnp.linalg.norm(v)   # 0.9539',
        scene: function (S) {
          return [
            title('Norms:  |q| = ' + f(NQ, 4) + ',  |v| = ' + f(NV, 4)),
            qVec(140, 140),
            S.vector({ key: 'vv', x: 140, y: 270, values: E[0], cell: 62, cellH: 34, digits: 1, tone: 'teal', label: 'vacation vector v', showShape: '3' }),
            S.box({ key: 'nq', x: 560, y: 150, w: 380, h: 60, text: '√(0.64+0.04+0.01) = ' + f(NQ, 4), tone: 'accent', mono: true, size: 16, bold: true, label: '|q|' }),
            S.box({ key: 'nv', x: 560, y: 280, w: 380, h: 60, text: '√(0.81+0.09+0.01) = ' + f(NV, 4), tone: 'teal', mono: true, size: 16, bold: true, label: '|v|' })
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Cosine similarity: divide the length out',
        text: '<p>Divide the dot product by both lengths. What is left is the <span class="term">cosine similarity</span> — the cosine of the angle between the two arrows.</p>' +
          '<div class="formula">cos(q, v) = (q · v) / (|q| |v|) = ' + f(DOT) + ' / (' + f(NQ, 4) + ' × ' + f(NV, 4) + ') = ' + f(DOT) + ' / ' + f(NQ * NV, 4) + ' = ' + f(COS[0], 4) + '</div>' +
          '<p>' + f(COS[0], 3) + ' is very close to the maximum of 1: the question and the vacation chunk point almost the same way. ' +
          'And the doubled vector <code>2v</code>? Its dot product doubles, but so does its length — the cosine is still ' + f(cos(Q, E[0].map(function (v) { return 2 * v; })), 4) + '.</p>',
        code: 'from numpy.linalg import norm\ncos = (q @ v) / (norm(q) * norm(v))\nprint(round(cos, 4))   # 0.997',
        scene: function (S) {
          return [
            title('cos(q, vacation) = ' + f(COS[0], 4)),
            qVec(140, 140),
            S.vector({ key: 'vv', x: 140, y: 270, values: E[0], cell: 62, cellH: 34, digits: 1, tone: 'teal', label: 'vacation vector v', showShape: '3' }),
            S.box({ key: 'work', x: 560, y: 150, w: 380, h: 60, text: 'q · v = ' + f(DOT), tone: 'orange', mono: true, size: 16, bold: true, label: 'dot product' }),
            S.box({ key: 'nq', x: 560, y: 250, w: 380, h: 60, text: '|q| × |v| = ' + f(NQ * NV, 4), tone: 'muted', mono: true, size: 16, bold: true, label: 'product of the lengths' }),
            S.box({ key: 'cos', x: 560, y: 370, w: 380, h: 64, text: f(DOT) + ' / ' + f(NQ * NV, 4) + ' = ' + f(COS[0], 4), tone: 'green', mono: true, size: 18, bold: true, label: 'cosine similarity', glow: true }),
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Try it: the angle sets the score',
        text: '<p>Drag the slider to change the angle between the two arrows. The cosine is computed live.</p>' +
          '<ul><li><b>0°</b> → cosine <b>1</b>: same direction, same meaning.</li>' +
          '<li><b>90°</b> → cosine <b>0</b>: unrelated.</li>' +
          '<li><b>180°</b> → cosine <b>−1</b>: opposite.</li></ul>' +
          '<p>Our question and the vacation chunk are about ' + f(Math.acos(COS[0]) * 180 / Math.PI, 1) + '° apart. ' +
          'In practice, text embeddings rarely go below 0 — even unrelated texts share a little direction — so "low" usually means 0.1–0.3, not −1.</p>',
        scene: function (S, ctx) {
          var deg = ctx.state.deg == null ? 30 : ctx.state.deg;
          var rad = deg * Math.PI / 180, L = 170, ox = 280, oy = 320;
          var c = Math.cos(rad);
          return [
            title('cosine = cos(angle)'),
            S.box({ key: 'ao', x: ox, y: oy, w: 8, h: 8, anchor: 'center', text: '', tone: 'muted', style: 'border-radius:50%;padding:0' }),
            S.box({ key: 'at1', x: ox + L, y: oy, w: 14, h: 14, anchor: 'center', text: '', tone: 'accent', style: 'border-radius:50%;padding:0' }),
            S.box({ key: 'at2', x: ox + L * Math.cos(rad), y: oy - L * Math.sin(rad), w: 14, h: 14, anchor: 'center', text: '', tone: 'teal', style: 'border-radius:50%;padding:0' }),
            S.arrow({ key: 'r1', from: 'ao@center', to: 'at1@center', tone: 'accent', width: 3, gap: 8 }),
            S.arrow({ key: 'r2', from: 'ao@center', to: 'at2@center', tone: 'teal', width: 3, gap: 8 }),
            S.html({
              key: 'ui', x: 580, y: 140, w: 360, h: 80,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:8px">angle = <span id="dv">30</span>°</div>' +
                '<input id="dslider" type="range" min="0" max="180" step="1" value="30" style="width:100%">'
            }),
            S.box({ key: 'cosv', x: 760, y: 300, anchor: 'top', w: 300, h: 70, text: 'cosine = ' + f(c, 3), tone: c > 0.5 ? 'green' : (c < -0.05 ? 'red' : 'orange'), mono: true, size: 22, bold: true }),
            S.text({ key: 'side', x: 760, y: 410, anchor: 'top', w: 340, cls: 'wrap center', size: 14, tone: 'muted', text: 'Both arrows have length 1 here, so the dot product and the cosine are the same number.' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var sl = el.querySelector('#dslider'), out = el.querySelector('#dv');
          if (!sl) return;
          var d = ctx.state.deg == null ? 30 : ctx.state.deg;
          sl.value = String(d); out.textContent = String(d);
          function onInput() { ctx.state.deg = parseInt(sl.value, 10); out.textContent = sl.value; ctx.refresh(); }
          sl.addEventListener('input', onInput);
          return function () { sl.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Normalise once, then just take dot products',
        text: '<p>Dividing by lengths on every comparison is wasteful. Instead, <span class="term">normalise</span> each vector once — divide it by its own norm — so it becomes a <span class="term">unit vector</span> of length 1.</p>' +
          '<p>For unit vectors the denominator is 1 × 1, so <b>dot product = cosine</b>:</p>' +
          '<div class="formula">q̂ · v̂ = ' + QU.map(function (v) { return f(v, 3); }).join('×') + ' … = ' + f(dot(QU, VU), 4) + '</div>' +
          '<p>Same ' + f(COS[0], 4) + ' as before. Most RAG systems store normalised vectors and then use the plain dot product, the cheapest score there is.</p>',
        code: 'E = model.encode(chunks,\n        normalize_embeddings=True)\n# every row now has length 1, so\nscores = E @ q   # = cosine scores',
        codeTitle: 'sentence-transformers',
        scene: function (S) {
          return [
            title('q̂ · v̂ = cosine, with no division'),
            S.vector({ key: 'qv', x: 140, y: 140, values: QU, cell: 70, cellH: 34, digits: 3, tone: 'accent', label: 'q̂ = q / |q|   (length 1)', showShape: '3' }),
            S.vector({ key: 'vv', x: 140, y: 270, values: VU, cell: 70, cellH: 34, digits: 3, tone: 'teal', label: 'v̂ = v / |v|   (length 1)', showShape: '3' }),
            S.box({ key: 'work', x: 560, y: 150, w: 380, h: 60, text: 'q̂ · v̂ = ' + f(dot(QU, VU), 4), tone: 'green', mono: true, size: 18, bold: true, label: 'just a dot product' }),
            S.box({ key: 'nq', x: 560, y: 270, w: 380, h: 60, text: '|q̂| = |v̂| = 1.0000', tone: 'muted', mono: true, size: 16, bold: true, label: 'nothing left to divide by' }),
            note('Normalise when you store a chunk and when you embed a question. After that, every comparison is one dot product.', 430)
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'What about plain distance?',
        text: '<p>Another natural score is <span class="term">Euclidean distance</span>: how far apart the two points are (smaller = more similar).</p>' +
          '<p>On our <b>un-normalised</b> toy vectors, the question is exactly ' + f(DISTS[0], 4) + ' from vacation <i>and</i> ' + f(DISTS[1], 4) + ' from sick leave — a tie, even though vacation is the better match by angle. Distance mixes length back in.</p>' +
          '<p>On <b>normalised</b> vectors the two scores agree perfectly, because <code>|â − b̂|² = 2 − 2·cos(a, b)</code>. Rank by one and you have ranked by the other.</p>' +
          '<div class="note">Vector databases let you pick the metric — usually called <code>cosine</code>, <code>dot</code> (inner product) or <code>l2</code> (Euclidean). Use whatever the embedding model\'s documentation says; for normalised vectors they give the same ranking.</div>',
        scene: function (S) {
          return [
            title('Cosine vs distance on the top three chunks'),
            S.matrix({ key: 'cmpM', x: 140, y: 140, data: [[f(COS[0], 3), f(DISTS[0], 4)], [f(COS[1], 3), f(DISTS[1], 4)], [f(COS[2], 3), f(DISTS[2], 4)]], cell: 110, cellH: 40, tone: 'neutral', rowLabels: NAMES.slice(0, 3), rowLabelW: 92, colLabels: ['cosine ↑', 'distance ↓'], hl: { cells: [[0, 1], [1, 1]], tone: 'red' } }),
            S.box({ key: 'tie', x: 560, y: 150, w: 380, h: 70, text: 'Distance: vacation and sick leave tie at ' + f(DISTS[0], 4) + '.', tone: 'red', size: 15, bold: true, cls: 'wrap' }),
            S.box({ key: 'fix', x: 560, y: 270, w: 380, h: 70, text: 'After normalising: |â − b̂|² = 2 − 2·cos — same ranking as cosine.', tone: 'green', size: 15, bold: true, cls: 'wrap' }),
            note('This is one reason cosine (or normalised dot product) is the default for text embeddings.', 450)
          ];
        }
      },

      /* ============ chapter 5: ranking every chunk ============ */
      {
        chapter: 'Ranking every chunk',
        title: 'Score the question against all six chunks',
        text: '<p>Repeat the cosine calculation for every row of E. Six chunks, six scores:</p>' +
          '<p>' + NAMES.map(function (n, i) { return n + ' <b>' + f(COS[i], 3) + '</b>'; }).join(' · ') + '</p>' +
          '<p>The time-off chunks score high, laptop and expenses score low — the picture from the geometry chapter, turned into numbers.</p>',
        scene: function (S) {
          return [
            title('cos(q, every chunk)'),
            eMatrix(40, 110),
            qVec(140, 420),
            scoreBars(COS, { hl: 0 })
          ];
        }
      },
      {
        chapter: 'Ranking every chunk',
        title: 'Sort and keep the top k',
        text: '<p>Sort by score and keep the best few — the <span class="term">top-k</span>. With <b>k = 2</b>:</p>' +
          '<ol><li><span class="c-green">vacation</span> — ' + f(COS[ORDER[0]], 3) + ' (the answer)</li>' +
          '<li><span class="c-green">sick leave</span> — ' + f(COS[ORDER[1]], 3) + '</li></ol>' +
          '<p>Both go into the prompt and the LLM reads them. Sick leave is not the answer, but it is a sensible neighbour, and the LLM can easily ignore it.</p>' +
          '<div class="note warn">The top two are close (' + f(COS[ORDER[0]], 3) + ' vs ' + f(COS[ORDER[1]], 3) + '). Cosine tells you <i>topic</i> similarity, not "this answers the question". That is why we retrieve several chunks rather than just one, and why re-ranking (lesson 06) exists.</div>',
        scene: function (S) {
          var sorted = ORDER.map(function (i) { return COS[i]; });
          var out = [title('Ranked: keep the top k = 2'),
            scoreBars(sorted, { labels: ORDER.map(function (i) { return NAMES[i]; }), hl: 0, x: 60, w: 480, label: 'sorted by cosine' })];
          for (var r = 0; r < 2; r++) {
            var i = ORDER[r];
            out.push(S.box({ key: 'ch' + i, x: 600, y: 140 + r * 110, w: 360, h: 80, text: '#' + i + '  ' + CHUNKS[i].text, tone: 'green', size: 14, cls: 'wrap', style: 'text-align:left;padding:4px 12px', label: 'rank ' + (r + 1) + ' — ' + f(COS[i], 3) }));
          }
          out.push(S.box({ key: 'cut', x: 780, y: 400, anchor: 'top', w: 360, h: 50, text: 'ranks 3–6 are dropped', tone: 'muted', size: 14 }));
          return out;
        }
      },
      {
        chapter: 'Ranking every chunk',
        title: 'All the scores are one matrix multiply',
        text: '<p>With normalised vectors, every score is a dot product, so all six at once are a single matrix–vector multiply:</p>' +
          '<div class="formula">scores = Ê · q̂ &nbsp;&nbsp; (6, 3) · (3,) → (6,)</div>' +
          '<p>Each row of Ê dotted with q̂ gives one cell — the same row-times-column move from the matrix-multiply lesson, done six times.</p>' +
          '<div class="note scale">With 10 million chunks of 1536 dimensions this is 15 billion multiply-adds per question — and the matrix alone is 61 GB of float32. Making that fast is the whole subject of the next lesson.</div>',
        code: 'n = np.linalg.norm\nE_hat = E / n(E, axis=1, keepdims=True)\nq_hat = q / n(q)          # (3,)\nscores = E_hat @ q_hat    # (6,)\ntop_k = np.argsort(-scores)[:2]\n# -> [0, 1]',
        scene: function (S) {
          return [
            title('Ê (6, 3)  ·  q̂ (3,)  =  scores (6,)'),
            S.matrix({ key: 'E', x: 40, y: 120, data: EU, cell: 70, cellH: 36, digits: 3, tone: 'teal', rowLabels: NAMES, rowLabelW: 92, label: 'Ê (rows normalised)', showShape: '6 × 3', hl: { rows: [0], tone: 'orange' } }),
            S.vector({ key: 'qv', x: 470, y: 180, values: QU, vertical: true, cell: 70, cellH: 36, digits: 3, tone: 'accent', label: 'q̂', showShape: '3 × 1' }),
            S.vector({ key: 'scv', x: 680, y: 120, values: COS, vertical: true, cell: 80, cellH: 36, digits: 3, tone: 'green', label: 'scores', showShape: '6 × 1', hl: { cells: [[0, 0]], tone: 'orange' }, cellFrom: 'E' }),
            S.text({ key: 'eqs', x: 640, y: 260, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.text({ key: 'dt', x: 445, y: 260, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.box({ key: 'work', x: 500, y: 500, anchor: 'top', w: 560, h: 50, text: 'row 0: 0.943×0.963 + 0.314×0.241 + 0.105×0.120 = ' + f(COS[0], 3), tone: 'orange', mono: true, size: 14, bold: true })
          ];
        }
      },
      {
        chapter: 'Ranking every chunk',
        title: 'Try it: ask a different question',
        text: '<p>Pick a question. Its toy embedding is shown, and the six cosine scores are recomputed for real.</p>' +
          '<p>Every question pulls a different chunk to the top: the laptop question finds the laptop policy, the expenses question finds the expense policy. ' +
          'Notice "work from home on Fridays" finds <b>remote work</b> even though the chunk says "remotely", not "from home".</p>',
        scene: function (S, ctx) {
          var qi = ctx.state.qi == null ? 0 : ctx.state.qi;
          var qv = QUESTIONS[qi].v;
          var sc = E.map(function (e) { return cos(qv, e); });
          var top = sc.indexOf(Math.max.apply(null, sc));
          var btns = QUESTIONS.map(function (qq, i) {
            return '<button class="lv-btn" data-q="' + i + '" style="display:block;width:100%;margin-bottom:8px;text-align:left;height:auto;padding:7px 10px;white-space:normal">' + qq.label + '</button>';
          }).join('');
          return [
            title('Different question, different winner'),
            S.html({ key: 'ui', x: 40, y: 100, w: 400, h: 220, html: btns }),
            S.vector({ key: 'qv', x: 90, y: 380, values: qv, cell: 62, cellH: 34, digits: 1, tone: 'accent', label: 'question vector', labels: DIMS }),
            scoreBars(sc, { hl: top }),
            S.box({ key: 'win', x: 750, y: 480, anchor: 'top', w: 420, h: 46, text: 'Top hit: ' + NAMES[top] + ' (' + f(sc[top], 3) + ')', tone: 'green', bold: true, size: 15 })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var bs = el.querySelectorAll('button[data-q]');
          var qi = ctx.state.qi == null ? 0 : ctx.state.qi;
          function onClick(e) { ctx.state.qi = parseInt(e.currentTarget.getAttribute('data-q'), 10); ctx.refresh(); }
          for (var i = 0; i < bs.length; i++) {
            bs[i].classList.toggle('primary', i === qi);
            bs[i].addEventListener('click', onClick);
          }
          return function () { for (var i = 0; i < bs.length; i++) bs[i].removeEventListener('click', onClick); };
        }
      },

      /* ============ chapter 6: embedding models in practice ============ */
      {
        chapter: 'Models in practice',
        title: 'How the model learned this: contrastive training',
        text: '<p>An embedding model is trained with <span class="term">contrastive learning</span> on millions of pairs that belong together — a question and the passage that answers it, a title and its article.</p>' +
          '<p>For each pair, training <span class="c-green">pulls</span> the two vectors together and <span class="c-red">pushes</span> the other passages in the batch away. ' +
          'Repeat a few hundred million times and texts used for the same purpose end up pointing the same way.</p>',
        deeper: '<p>The usual loss is InfoNCE: treat the batch as a classification problem where the correct passage must get the highest cosine score among all passages in the batch, and apply cross-entropy. ' +
          'A bigger batch means more negatives per step, which is why these models are trained with very large batches.</p>',
        scene: function (S) {
          return [
            title('Pull matching pairs together, push the rest apart'),
            S.box({ key: 'tq', x: 160, y: 300, w: 220, h: 56, anchor: 'center', text: '"how much PTO?"', tone: 'accent', mono: true, size: 15, bold: true, label: 'training question' }),
            S.box({ key: 'tp', x: 520, y: 200, w: 260, h: 56, anchor: 'center', text: '"20 days of vacation"', tone: 'green', mono: true, size: 14, bold: true, label: 'its true passage' }),
            S.box({ key: 'tn1', x: 560, y: 330, w: 260, h: 50, anchor: 'center', text: '"report lost laptops"', tone: 'red', mono: true, size: 14, label: 'other passage in batch' }),
            S.box({ key: 'tn2', x: 560, y: 450, w: 260, h: 50, anchor: 'center', text: '"expenses due in 30d"', tone: 'red', mono: true, size: 14, label: 'other passage in batch' }),
            S.arrow({ key: 'pull', from: 'tq', to: 'tp', tone: 'green', both: true, width: 3, label: 'pull together', labelDy: -14 }),
            S.arrow({ key: 'push1', from: 'tq', to: 'tn1', tone: 'red', dashed: true, label: 'push apart', labelDy: 12 }),
            S.arrow({ key: 'push2', from: 'tq@bottom', to: 'tn2@left', tone: 'red', dashed: true }),
            S.box({ key: 'mdl', x: 860, y: 300, w: 170, h: 120, anchor: 'center', text: 'weights\nupdated\nto make this\ntrue', tone: 'purple', bold: true })
          ];
        }
      },
      {
        chapter: 'Models in practice',
        title: 'A bi-encoder: chunks are embedded ahead of time',
        text: '<p>Because the question and each chunk go through the model <b>separately</b>, chunk vectors do not depend on the question. That makes this a <span class="term">bi-encoder</span>.</p>' +
          '<p>The payoff is huge: embed the whole handbook once, store the vectors, and at question time run the model just <b>once</b> — on the question — then do cheap dot products.</p>' +
          '<div class="note">The alternative, a cross-encoder, reads the question and a chunk <i>together</i> and is more accurate, but must run once per chunk per question. RAG systems use it only to re-rank a short list (lesson 06).</div>',
        scene: function (S) {
          return [
            title('Separate encoders  →  chunk vectors can be precomputed'),
            S.region({ key: 'off', x: 40, y: 90, w: 440, h: 420, title: 'bi-encoder (this lesson)', tone: 'green' }),
            S.region({ key: 'on', x: 520, y: 90, w: 440, h: 420, title: 'cross-encoder (lesson 06)', tone: 'muted' }),
            S.box({ key: 'bq', x: 150, y: 170, w: 160, h: 46, anchor: 'center', text: 'question', tone: 'accent', bold: true }),
            S.box({ key: 'bc', x: 370, y: 170, w: 160, h: 46, anchor: 'center', text: 'chunk', tone: 'teal', bold: true }),
            S.box({ key: 'bm1', x: 150, y: 280, w: 160, h: 50, anchor: 'center', text: 'model', tone: 'purple', bold: true }),
            S.box({ key: 'bm2', x: 370, y: 280, w: 160, h: 50, anchor: 'center', text: 'model (offline)', tone: 'purple', bold: true }),
            S.box({ key: 'bs', x: 260, y: 420, w: 220, h: 50, anchor: 'center', text: 'cos(q, c)  — cheap', tone: 'green', bold: true }),
            S.arrow({ key: 'b1', from: 'bq', to: 'bm1', tone: 'accent' }),
            S.arrow({ key: 'b2', from: 'bc', to: 'bm2', tone: 'teal' }),
            S.arrow({ key: 'b3', from: 'bm1', to: 'bs', tone: 'accent' }),
            S.arrow({ key: 'b4', from: 'bm2', to: 'bs', tone: 'teal' }),
            S.box({ key: 'cq', x: 740, y: 170, w: 300, h: 46, anchor: 'center', text: '[question + chunk] together', tone: 'muted', bold: true }),
            S.box({ key: 'cm', x: 740, y: 280, w: 160, h: 50, anchor: 'center', text: 'model', tone: 'purple', bold: true }),
            S.box({ key: 'cs', x: 740, y: 420, w: 300, h: 50, anchor: 'center', text: 'relevance score — per pair', tone: 'muted', bold: true }),
            S.arrow({ key: 'c1', from: 'cq', to: 'cm', tone: 'muted' }),
            S.arrow({ key: 'c2', from: 'cm', to: 'cs', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'Models in practice',
        title: 'Real code: two popular ways',
        text: '<p>On the stage: the same retrieval with a local open-source model (<code>sentence-transformers</code>) and with a hosted API (OpenAI).</p>' +
          '<p>Both return one vector per input string. <code>all-MiniLM-L6-v2</code> gives <b>384</b> numbers, <code>text-embedding-3-small</code> gives <b>1536</b>. ' +
          'OpenAI\'s embeddings come back already normalised, so a plain dot product is the cosine.</p>',
        scene: function (S) {
          return [
            title('Embedding the handbook in practice'),
            S.code({
              key: 'cd1', x: 30, y: 90, w: 460, h: 300, title: 'local: sentence-transformers', lang: 'py', hl: [5, 6],
              code: 'from sentence_transformers import SentenceTransformer\n\nmodel = SentenceTransformer("all-MiniLM-L6-v2")\n\nE = model.encode(chunks, normalize_embeddings=True)\nq = model.encode(question, normalize_embeddings=True)\n\nscores = E @ q              # (6,) cosine scores\nbest = scores.argsort()[::-1][:2]\n# E.shape == (6, 384)'
            }),
            S.code({
              key: 'cd2', x: 510, y: 90, w: 460, h: 300, title: 'hosted: OpenAI embeddings API', lang: 'py', hl: [4, 5, 6],
              code: 'from openai import OpenAI\nclient = OpenAI()\n\nresp = client.embeddings.create(\n    model="text-embedding-3-small",\n    input=chunks + [question])\nvecs = [d.embedding for d in resp.data]\n\n# each vec has 1536 floats, length 1\n# score = dot(chunk_vec, question_vec)'
            }),
            note('Either way: one vector per string, the same model for chunks and questions, then dot products.', 440, 820)
          ];
        }
      },
      {
        chapter: 'Models in practice',
        title: 'Some models want a "query:" prefix',
        text: '<p>Questions and passages look different — a question is short and asks; a passage is long and states. Many models are trained to embed them <b>asymmetrically</b>, and expect you to say which is which.</p>' +
          '<p>The e5 family wants <code>"query: "</code> before questions and <code>"passage: "</code> before chunks; bge suggests an instruction before queries. ' +
          'Leave the prefix off and retrieval quality drops, quietly — nothing errors.</p>',
        code: 'm = SentenceTransformer(\n    "intfloat/e5-base-v2")\nE = m.encode(["passage: " + c\n              for c in chunks])\nq = m.encode("query: " + question)',
        codeTitle: 'asymmetric prefixes (e5)',
        scene: function (S) {
          return [
            title('Tell the model which side is which'),
            S.box({ key: 'pq', x: 60, y: 160, w: 420, h: 60, text: 'query: How many vacation days do new employees get?', tone: 'accent', mono: true, size: 13, cls: 'wrap', label: 'the question side' }),
            S.box({ key: 'pp', x: 60, y: 300, w: 420, h: 60, text: 'passage: New employees receive 20 days of paid vacation…', tone: 'teal', mono: true, size: 13, cls: 'wrap', label: 'the chunk side' }),
            model(720, 260),
            S.arrow({ key: 'a1', from: 'pq@right', to: 'model', tone: 'accent' }),
            S.arrow({ key: 'a2', from: 'pp@right', to: 'model', tone: 'teal' }),
            S.box({ key: 'chk', x: 560, y: 410, w: 380, h: 80, text: 'Read the model card: it tells you the prefix, the dimension and the max input length.', tone: 'orange', size: 14, cls: 'wrap', bold: true })
          ];
        }
      },
      {
        chapter: 'Models in practice',
        title: 'Two quiet ways to break retrieval',
        text: '<p><b>1. Truncation.</b> Every model has a maximum input length — its <span class="term">context window</span>. all-MiniLM-L6-v2 reads 256 tokens; anything after that is <b>silently dropped</b>. ' +
          'If your chunks are longer than the model\'s limit, their endings are invisible to search. This is one reason chunk size (lesson 02) matters.</p>' +
          '<p><b>2. Changing models.</b> Upgrade the embedding model and every stored vector is now in the wrong coordinate system. You must re-embed the whole corpus — never mix vectors from two models in one index.</p>',
        scene: function (S) {
          var parts = [];
          for (var i = 0; i < 10; i++) {
            parts.push(S.box({ key: 'tok' + i, x: 70 + i * 52, y: 170, w: 46, h: 34, text: '', tone: i < 6 ? 'teal' : 'red', dim: i >= 6, style: 'padding:0' }));
          }
          return [
            title('Truncated inputs and mismatched models'),
            parts,
            S.text({ key: 'lim', x: 380, y: 150, anchor: 'bottom', text: 'model limit ↓', size: 13, bold: true, tone: 'red' }),
            S.text({ key: 'cut', x: 70, y: 220, w: 510, cls: 'wrap', size: 14, tone: 'muted', text: 'Tokens after the limit (red) never reach the model — the vector only describes the first part of the chunk.' }),
            S.box({ key: 'mA', x: 70, y: 340, w: 230, h: 64, text: 'chunks embedded\nwith model A', tone: 'teal', bold: true }),
            S.box({ key: 'mB', x: 350, y: 340, w: 230, h: 64, text: 'question embedded\nwith model B', tone: 'accent', bold: true }),
            S.box({ key: 'bad', x: 640, y: 340, w: 300, h: 64, text: 'scores are noise', tone: 'red', bold: true, size: 16 }),
            S.arrow({ key: 'x1', from: 'mB', to: 'bad', tone: 'red' }),
            S.arrow({ key: 'x2', points: ['mA@bottom', [185, 430], [790, 430], 'bad@bottom'], tone: 'red' }),
            note('Neither mistake raises an error. Retrieval just gets worse — so evaluate it (lesson 07).', 470)
          ];
        }
      },
      {
        chapter: 'Models in practice',
        title: 'From six chunks to millions',
        text: '<p>We now have everything retrieval needs: an embedding per chunk, an embedding for the question, and cosine similarity to rank them. ' +
          'For six chunks, scoring all of them is instant.</p>' +
          '<p>But a company knowledge base can hold millions of chunks. Scoring every one on every question — 15 billion multiply-adds each time — is too slow. ' +
          'The next lesson, <b>Vector Databases &amp; ANN Search</b>, stores the vectors so that the nearest ones can be found without looking at them all.</p>',
        scene: function (S) {
          return [
            title('Next: finding the nearest vectors fast'),
            plot({ query: true, hl: [0, 1] }),
            S.box({ key: 'k1', x: 560, y: 150, w: 380, h: 60, text: '6 chunks → 6 dot products', tone: 'green', size: 16, bold: true }),
            S.box({ key: 'k2', x: 560, y: 250, w: 380, h: 60, text: '10,000,000 chunks → ?', tone: 'orange', size: 16, bold: true }),
            S.arrow({ key: 'nx', from: 'k1', to: 'k2', tone: 'muted' }),
            S.text({ key: 'side', x: 750, y: 350, anchor: 'top', w: 380, cls: 'wrap center', size: 14, tone: 'muted', text: 'A vector database answers "which stored vectors are closest to this one?" in milliseconds.' })
          ];
        }
      }
    ],

    summary: [
      'An <b>embedding model</b> turns any text into one fixed-length vector; similar meanings point in similar directions, whatever the words.',
      'Inside, every token gets a contextual vector and they are <b>pooled</b> (e.g. averaged) into one: (n tokens, d) → (d,).',
      '<b>Cosine similarity</b> = (q · v) / (|q| |v|) measures the angle and ignores length. Here cos(question, vacation) = ' + f(COS[0], 3) + '.',
      '<b>Normalise</b> vectors once and dot product equals cosine; all scores are then one matrix multiply, Ê · q̂.',
      'Rank chunks by score and keep the <b>top-k</b>: vacation (' + f(COS[0], 3) + ') then sick leave (' + f(COS[1], 3) + ').',
      'Use the <b>same model</b> (and its prefixes) for chunks and questions, respect its max input length, and re-embed everything when you change models.'
    ],

    quiz: [
      {
        q: 'Why does keyword overlap rank the sick-leave chunk above the vacation chunk for "How much paid time off do I get?"',
        options: ['Sick leave is more important', 'It shares more literal words ("paid", "get"); "time off" and "vacation" share none', 'The vacation chunk is too long', 'Keyword search ignores the word "paid"'],
        answer: 1,
        why: 'Keyword search only counts shared words. Synonyms like "time off" and "vacation" are invisible to it, which is exactly the gap embeddings fill.'
      },
      {
        q: 'A chunk of 400 tokens goes into a model with 768 dimensions and mean pooling. What shape is its embedding?',
        options: ['(400, 768)', '(400,)', '(768,)', '(400 × 768,)'],
        answer: 2,
        why: 'The transformer produces (400, 768) — one vector per token — and mean pooling averages over the 400 rows, leaving one vector of 768 numbers. Every chunk ends up the same size.'
      },
      {
        q: 'Vector v scores q · v = 0.79. Vector 2v (twice as long, same direction) is compared with q. What are its dot product and its cosine?',
        options: ['0.79 and 0.997', '1.58 and 0.997', '1.58 and 1.994', '0.395 and 0.4985'],
        answer: 1,
        why: 'The dot product scales with length, so it doubles to 1.58. Cosine divides by the length, which also doubled, so it stays at 0.997 — the meaning did not change.'
      },
      {
        q: 'All your stored vectors are normalised to length 1. What is the cheapest way to get cosine similarity?',
        options: ['Compute Euclidean distance and invert it', 'Plain dot product — the lengths are already 1', 'Divide the dot product by 2', 'Average the two vectors'],
        answer: 1,
        why: 'cos = (q · v) / (|q| |v|) and both lengths are 1, so the dot product is the cosine. That is why most systems normalise once at storage time.'
      },
      {
        q: 'You switch from all-MiniLM-L6-v2 to a newer embedding model but only embed new questions with it. What happens?',
        options: ['Retrieval improves immediately', 'An error is raised', 'The scores become meaningless: question and chunk vectors are in different coordinate systems', 'Nothing changes, because cosine ignores length'],
        answer: 2,
        why: 'Each model learns its own space. Comparing vectors across models is like comparing coordinates from two different maps — and nothing warns you. Re-embed the whole corpus with the new model.'
      }
    ]
  });
})();
