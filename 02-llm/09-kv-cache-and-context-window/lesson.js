/* Lesson 02-llm/09 — KV Cache & Context Window.
   Uses the shared attention toy ("the cat sat", X, W_Q, W_K, W_V from
   docs/TOY-NUMBERS.md). Prefill "the cat", then decode "sat" from the cache,
   and show the result equals the causal attention output from lesson 6. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the numbers                                                          */
  /* ------------------------------------------------------------------ */
  var TOK = ['the', 'cat', 'sat'];
  var X = [[0.2, 0.2, 0.0, 0.4], [1.0, 0.1, 0.9, 0.2], [0.1, 0.8, 0.2, 0.6]];
  var WQ = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var WK = [[0, 1], [1, 0], [1, 0], [0, 1]];
  var WV = [[1, 0], [0, 1], [0.5, 0.5], [0, 1]];

  function rnd(x, d) { var m = Math.pow(10, d == null ? 4 : d); return Math.round(x * m) / m; }
  function mm(A, B) {
    return A.map(function (r) {
      return B[0].map(function (_, j) { return rnd(r.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0), 6); });
    });
  }
  function dot(a, b) { return a.reduce(function (s, v, i) { return s + v * b[i]; }, 0); }
  var Q = mm(X, WQ), K = mm(X, WK), V = mm(X, WV);
  var q2 = Q[2], k2 = K[2], v2 = V[2];
  var SC = K.map(function (k) { return rnd(dot(q2, k), 6); });            /* [0.90, 1.98, 1.28] */
  var SCS = SC.map(function (s) { return s / Math.sqrt(2); });             /* ÷ √d_k */
  var EXS = SCS.map(Math.exp), EXSUM = EXS.reduce(function (a, b) { return a + b; }, 0);
  var W = EXS.map(function (e) { return e / EXSUM; });                     /* [0.2245, 0.4818, 0.2937] */
  var OUT = [0, 1].map(function (j) { return W.reduce(function (s, w, i) { return s + w * V[i][j]; }, 0); });
  function f(x, d) { return rnd(x, d == null ? 4 : d).toFixed(d == null ? 4 : d); }
  function vstr(v, d) { return '[' + v.map(function (x) { return f(x, d == null ? 2 : d); }).join(', ') + ']'; }

  /* how much K/V work: prompt of 2, then 6 generated tokens (sequence 2 → 8) */
  var PASSES = 7, MAXLEN = 8;
  var NAIVE_ROWS = 0; for (var pp = 0; pp < PASSES; pp++) NAIVE_ROWS += pp + 2;   /* 35 */
  var CACHED_ROWS = MAXLEN;                                                        /* 8 */
  var BIG_NAIVE = (1000 + 1999) * 1000 / 2;                                        /* 1 499 500 */

  /* real-model KV sizes (fp16 = 2 bytes) */
  function kvBytesPerToken(layers, kvHeads, headDim, bytes) { return 2 * layers * kvHeads * headDim * bytes; }
  var L2_TOK = kvBytesPerToken(32, 32, 128, 2);   /* Llama-2-7B style: 524 288 B = 512 KiB */
  var L3_TOK = kvBytesPerToken(32, 8, 128, 2);    /* Llama-3-8B style (GQA): 131 072 B = 128 KiB */
  var GiB = Math.pow(2, 30);
  var W7_GIB = 6.74e9 * 2 / GiB;                  /* 7B weights in fp16 ≈ 12.55 GiB */
  var L2_4K = L2_TOK * 4096 / GiB;                /* 2 GiB */
  function fmtGiB(x) { return x < 10 ? x.toFixed(2) : x.toFixed(1); }

  /* ------------------------------------------------------------------ */
  /* drawing helpers                                                      */
  /* ------------------------------------------------------------------ */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return S.text({ key: 'note', x: 500, y: y || 500, anchor: 'top', w: w || 820, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function copy(o, extra) { var r = {}, k; for (k in o) r[k] = o[k]; for (k in extra || {}) r[k] = extra[k]; return r; }

  /* the three matrices of chapters 1–2. n = number of rows present.
     dim: true greys the whole matrix (matrix cells ignore dim themselves). */
  function mx(o) { if (o.dim) { o.tone = 'muted'; delete o.dim; delete o.hl; } return S.matrix(o); }
  function GX(n, extra) {
    return mx(copy({ key: 'X', x: 40, y: 120, data: X.slice(0, n), cell: 50, cellH: 34, digits: 1, tone: 'accent', rowLabels: TOK.slice(0, n), label: 'X  (token + position) · n × 4' }, extra));
  }
  function GK(n, extra) {
    return mx(copy({ key: 'K', x: 440, y: 120, data: K.slice(0, n), cell: 58, cellH: 34, digits: 2, tone: 'neutral', rowLabels: TOK.slice(0, n), label: 'K = X · W_K', showShape: n + ' × 2' }, extra));
  }
  function GV(n, extra) {
    return mx(copy({ key: 'V', x: 700, y: 120, data: V.slice(0, n), cell: 58, cellH: 34, digits: 2, tone: 'neutral', rowLabels: TOK.slice(0, n), label: 'V = X · W_V', showShape: n + ' × 2' }, extra));
  }
  function projArrow(tone) {
    return S.arrow({ key: 'a.xk', points: [[340, 182], [438, 182]], tone: tone || 'purple', label: '· W_K, · W_V', labelDy: -12 });
  }
  function cacheRegion(n, extra) {
    return S.region(copy({ key: 'cache', x: 405, y: 88, w: 530, h: 250, title: 'KV cache · ' + n + ' token' + (n === 1 ? '' : 's') + ' stored', tone: 'teal' }, extra));
  }
  /* row highlight lists */
  function rowsHl(n, oldTone, newRow, newTone) {
    var list = [], old = [];
    for (var i = 0; i < n; i++) if (i !== newRow) old.push(i);
    if (old.length && oldTone) list.push({ rows: old, tone: oldTone });
    if (newRow != null) list.push({ rows: [newRow], tone: newTone || 'orange' });
    return list;
  }

  /* the work grid: one row per forward pass, one column per K/V row computed */
  function workGrid(key, x, y, mode, extra) {
    var data = [], hl = [], cellsNew = [], cellsOld = [], rows = [];
    for (var r = 0; r < PASSES; r++) {
      var len = r + 2, row = [];
      rows.push('pass ' + (r + 1));
      for (var c = 0; c < MAXLEN; c++) {
        var computed;
        if (mode === 'naive') computed = c < len;
        else computed = (r === 0 ? c < 2 : c === len - 1);
        row.push(computed ? '■' : '');
        if (computed) {
          if (c === len - 1 || (mode !== 'naive' && r === 0) || (mode === 'naive' && r === 0)) cellsNew.push([r, c]);
          else cellsOld.push([r, c]);
        }
      }
      data.push(row);
    }
    if (cellsOld.length) hl.push({ cells: cellsOld, tone: 'red' });
    hl.push({ cells: cellsNew, tone: mode === 'naive' ? 'orange' : 'teal' });
    return S.matrix(copy({ key: key, x: x, y: y, data: data, cell: 30, cellH: 24, gap: 3, cellSize: 12, rowLabels: rows, rowLabelW: 56, tone: 'muted', hl: hl, focus: true, labelSize: 11.5 }, extra));
  }

  LV.create({
    glossary: {
      'autoregressive': 'Generating one token at a time, feeding each new token back in as input for the next.',
      'forward pass': 'One full run of the model from input tokens to output logits.',
      'key': 'In attention, the vector k = x · W_K that a token offers so later tokens can decide how relevant it is.',
      'value': 'In attention, the vector v = x · W_V that a token hands over when it is attended to.',
      'query': 'In attention, the vector q = x · W_Q a token uses to ask "which earlier tokens matter to me?"',
      'causal mask': 'The rule that a token can only attend to itself and earlier tokens, never later ones (lesson 6).',
      'KV cache': 'Memory that stores every past token\'s key and value vectors, for every layer, so they are computed once and reused at each generation step.',
      'prefill': 'The first phase of generation: the whole prompt goes through the model in one parallel pass, filling the KV cache.',
      'decode': 'The second phase: one new token per forward pass, reading the cache and appending one row to it.',
      'time to first token': 'How long until the first output token appears. Dominated by prefill.',
      'memory-bound': 'Limited by how fast data can be read from memory, not by how fast the chip can do arithmetic.',
      'head_dim': 'The length of one attention head\'s key/value vectors. 2 in our toy, usually 64–128 in real models.',
      'GQA': 'Grouped-query attention: several query heads share one key/value head, so the KV cache shrinks by that factor.',
      'MQA': 'Multi-query attention: all query heads share a single key/value head. The extreme case of GQA.',
      'PagedAttention': 'Storing the KV cache in small fixed-size blocks (like operating-system memory pages) so memory is not wasted on reserved-but-unused space. Popularised by vLLM.',
      'context window': 'The maximum number of tokens — prompt plus generated output — the model can attend over in one sequence.',
      'truncation': 'Dropping tokens (usually the oldest) so a sequence fits into the context window.',
      'sliding-window attention': 'Each token attends only to the last W tokens, so the cache never holds more than W tokens.',
      'prompt caching': 'Keeping the KV cache of a shared prompt prefix (e.g. a long system prompt) between requests, so its prefill is not repeated.'
    },

    steps: [
      /* ================= chapter 1: the repeated work ================= */
      {
        chapter: 'Repeated work',
        title: 'Generation is a loop of full forward passes',
        text: '<p>From the previous lesson: an LLM generates <span class="term">autoregressively</span>. Each new token needs one complete <span class="term">forward pass</span>, and the token is then appended to the input for the next pass.</p>' +
          '<p>On the stage: the prompt <span class="c-accent">"the cat"</span> goes in, the model writes <span class="c-green">"sat"</span>, and "sat" joins the input for the next round.</p>' +
          '<p>This lesson asks a simple question: on the second pass, the model sees "the cat" <i>again</i>. Does it need to redo all its work on those two tokens?</p>',
        scene: function () {
          return [
            title('Every new token = one more trip through the model'),
            S.region({ key: 'inreg', x: 60, y: 220, w: 300, h: 110, title: 'input sequence', tone: 'accent' }),
            S.token({ key: 't0', x: 140, y: 278, anchor: 'center', text: 'the', tone: 'accent', size: 16 }),
            S.token({ key: 't1', x: 220, y: 278, anchor: 'center', text: 'cat', tone: 'accent', size: 16 }),
            S.box({ key: 'model', x: 560, y: 275, anchor: 'center', w: 190, h: 90, text: 'LLM\nforward pass', tone: 'purple', bold: true, size: 16 }),
            S.token({ key: 't2', x: 830, y: 275, anchor: 'center', text: 'sat', tone: 'green', size: 16, glow: true, label: 'new token' }),
            S.arrow({ key: 'a.in', from: 'inreg', to: 'model', tone: 'accent', flow: true }),
            S.arrow({ key: 'a.out', from: 'model', to: 't2', tone: 'green', flow: true }),
            S.arrow({ key: 'a.loop', points: ['t2@bottom', [830, 420], [210, 420], 'inreg@bottom'], dashed: true, tone: 'orange', label: 'append and run again on "the cat sat"', labelDy: 14 }),
            note('100 new tokens = 100 forward passes. Each one is billions of multiply-adds in a real model, so any work we can skip matters.', 480)
          ];
        }
      },
      {
        chapter: 'Repeated work',
        title: 'What attention needs from earlier tokens',
        text: '<p>Inside every attention layer (lesson 5), each token\'s input row of <span class="c-accent">X</span> is multiplied by learned matrices to make a <span class="term">query</span>, a <span class="term">key</span> and a <span class="term">value</span>.</p>' +
          '<p>On the stage are all three tokens of "the cat sat" with <code>d_model = 4</code>: X is 3 × 4, and <code>K = X · W_K</code>, <code>V = X · W_V</code> are both 3 × 2 — the exact numbers from lesson 5.</p>' +
          '<div class="formula">(3 × 4) · (4 × 2) → (3 × 2)</div>' +
          '<p>To produce its output, the newest token compares its query with the <b>keys of every token so far</b> and mixes their <b>values</b>. So every pass needs a K row and a V row for every earlier token.</p>',
        scene: function () {
          return [
            title('Attention needs K and V for every token so far'),
            GX(3), projArrow(), GK(3), GV(3),
            note('Row i of K and V depends only on row i of X — one token, one row.', 400)
          ];
        }
      },
      {
        chapter: 'Repeated work',
        title: 'Pass 1, the naive way: "the cat"',
        text: '<p>Let us generate naively. <b>Pass 1</b> sees the 2-token prompt "the cat". It computes 2 rows of K and 2 rows of V (both 2 × 2, <span class="c-orange">orange</span> = computed in this pass), runs attention, and predicts <span class="c-green">"sat"</span>.</p>' +
          '<p>At the end of the pass, the naive implementation throws K and V away.</p>',
        scene: function () {
          return [
            title('Pass 1: compute K and V for 2 tokens'),
            GX(2), projArrow('orange'),
            GK(2, { hl: rowsHl(2, 'orange') }), GV(2, { hl: rowsHl(2, 'orange') }),
            S.token({ key: 'pred', x: 500, y: 420, anchor: 'center', text: '→ predicts "sat"', tone: 'green', size: 16 }),
            note('Rows computed this pass: 2 of K + 2 of V.', 480)
          ];
        }
      },
      {
        chapter: 'Repeated work',
        title: 'Pass 2 recomputes rows it already had',
        text: '<p><b>Pass 2</b> sees "the cat sat". The naive loop computes K and V for all 3 tokens from scratch.</p>' +
          '<p>Look at the <span class="c-red">red rows</span>: <code>K[the] = ' + vstr(K[0], 1) + '</code> and <code>K[cat] = ' + vstr(K[1], 1) + '</code> are <b>exactly</b> the numbers pass 1 computed and threw away. Only the <span class="c-orange">orange row</span>, for "sat", is new information.</p>' +
          '<p>2 of the 3 rows in this pass are wasted work.</p>',
        scene: function () {
          return [
            title('Pass 2: 2 of 3 rows are recomputed — identical'),
            GX(3, { hl: rowsHl(3, null, 2) }), projArrow('orange'),
            GK(3, { hl: rowsHl(3, 'red', 2) }), GV(3, { hl: rowsHl(3, 'red', 2) }),
            S.text({ key: 'same', x: 690, y: 370, anchor: 'top', text: 'red = identical to pass 1   ·   orange = new', size: 14, bold: true, tone: 'red' }),
            note('Nothing about "the" or "cat" changed. Why compute them again?', 480)
          ];
        }
      },
      {
        chapter: 'Repeated work',
        title: 'Why old rows never change',
        text: '<p>Two facts make the old rows frozen:</p>' +
          '<ol><li>In the first layer, <code>k_i = x_i · W_K</code> uses only row i of X — the token itself plus its position. Adding "sat" at the end does not touch "the" or "cat".</li>' +
          '<li>The <span class="term">causal mask</span> (lesson 6) means a token never looks at later tokens. So in <i>every</i> layer, the hidden vector of "cat" depends only on "the cat", and its K and V rows come out the same no matter what is appended later.</li></ol>' +
          '<p>The grid counts the waste. Prompt of 2, generate 6 more tokens = 7 passes. Naively, pass t recomputes every row: <span class="c-red">' + (NAIVE_ROWS - CACHED_ROWS) + ' red cells</span> are repeats, and only <span class="c-orange">' + CACHED_ROWS + '</span> are new. Total: ' + NAIVE_ROWS + ' rows computed for 8 tokens.</p>' +
          '<div class="note scale">The waste grows with the square of the length. A 1,000-token prompt plus 1,000 generated tokens means ' + BIG_NAIVE.toLocaleString('en-US') + ' K/V row computations per layer naively, instead of 2,000.</div>',
        scene: function () {
          return [
            title(NAIVE_ROWS + ' rows computed, only ' + CACHED_ROWS + ' needed'),
            S.text({ key: 'wg.t', x: 500, y: 82, anchor: 'top', text: 'naive generation · each ■ = one K row + one V row computed', size: 14, bold: true, tone: 'neutral' }),
            workGrid('wgN', 500, 120, 'naive', { anchor: 'top', colLabels: ['t0', 't1', 't2', 't3', 't4', 't5', 't6', 't7'] }),
            S.text({ key: 'wg.k', x: 500, y: 400, anchor: 'top', text: 'orange = new token this pass  ·  red = recomputed, identical to an earlier pass', size: 13.5, tone: 'muted' }),
            S.box({ key: 'wg.sum', x: 500, y: 470, anchor: 'top', w: 520, h: 46, mono: true, bold: true, size: 15, tone: 'red', text: '2 + 3 + 4 + 5 + 6 + 7 + 8 = ' + NAIVE_ROWS + ' rows' })
          ];
        }
      },

      /* ================= chapter 2: the cache ================= */
      {
        chapter: 'The KV cache',
        title: 'Idea: keep K and V instead of throwing them away',
        text: '<p>The fix is almost embarrassingly simple: <b>store</b> every K row and V row the first time it is computed, and reuse it on every later pass. That store is the <span class="term">KV cache</span>, drawn as the <span class="c-teal">teal region</span>.</p>' +
          '<p>Each pass then only computes K and V for the <i>one</i> new token, and appends it to the cache.</p>' +
          '<div class="note analogy">Like taking notes in a long meeting. When someone asks a question, you read your notes — you do not ask everyone to repeat everything they said since the start.</div>',
        scene: function () {
          return [
            title('The KV cache: compute each row once, keep it'),
            GX(3, { dim: true }), projArrow('muted'),
            cacheRegion(3), GK(3, { tone: 'teal' }), GV(3, { tone: 'teal' }),
            note('One cache per layer. Each holds a K row and a V row for every token seen so far.', 400)
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Prefill: the prompt in one parallel pass',
        text: '<p>Generation with a cache has two phases. The first is <span class="term">prefill</span>: the whole prompt, "the cat", goes through the model in a single pass — both tokens at once, as one (2 × 4) · (4 × 2) matrix multiply.</p>' +
          '<p>Their K and V rows (2 × 2 each) are written straight into the <span class="c-teal">cache</span>. Prefill also produces the first predicted token, "sat".</p>' +
          '<p>Prefill is fast per token because it is parallel: a GPU is happiest multiplying big matrices, and a long prompt is one big matrix.</p>',
        scene: function () {
          return [
            title('Prefill: "the cat" → cache rows 0 and 1'),
            GX(2), projArrow('orange'),
            cacheRegion(2), GK(2, { tone: 'teal', hl: rowsHl(2, 'orange'), cellFrom: 'X' }), GV(2, { tone: 'teal', hl: rowsHl(2, 'orange'), cellFrom: 'X' }),
            S.token({ key: 'pred', x: 500, y: 420, anchor: 'center', text: '→ first output token: "sat"', tone: 'green', size: 16 }),
            note('Prefill = one pass over the whole prompt. It fills the cache.', 480)
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Decode: only the new token is projected',
        text: '<p>Now the second phase, <span class="term">decode</span>. The new token "sat" enters alone, as a single row <code>x₂ = ' + vstr(X[2], 1) + '</code> (1 × 4).</p>' +
          '<p>Only this row is multiplied by the three weight matrices — three tiny (1 × 4) · (4 × 2) products:</p>' +
          '<ul><li><code>q₂ = x₂ · W_Q = ' + vstr(q2, 1) + '</code></li><li><code>k₂ = x₂ · W_K = ' + vstr(k2, 1) + '</code></li><li><code>v₂ = x₂ · W_V = ' + vstr(v2, 1) + '</code></li></ul>' +
          '<p>"the" and "cat" are not recomputed at all. They are already in the cache.</p>',
        scene: function () {
          return [
            title('Decode: project ONE row, x₂ = "sat"'),
            GX(2, { dim: true }), cacheRegion(2), GK(2, { tone: 'teal' }), GV(2, { tone: 'teal' }),
            S.vector({ key: 'x2', x: 40, y: 430, values: X[2], cell: 50, cellH: 34, digits: 1, tone: 'orange', label: 'x₂ = "sat" · 1 × 4' }),
            S.vector({ key: 'q2', x: 400, y: 430, values: q2, cell: 58, cellH: 32, digits: 1, tone: 'orange', label: 'q₂ = x₂ · W_Q' }),
            S.vector({ key: 'k2', x: 590, y: 430, values: k2, cell: 58, cellH: 32, digits: 1, tone: 'orange', label: 'k₂ = x₂ · W_K' }),
            S.vector({ key: 'v2', x: 780, y: 430, values: v2, cell: 58, cellH: 32, digits: 1, tone: 'orange', label: 'v₂ = x₂ · W_V' }),
            S.arrow({ key: 'a.x2q', from: 'x2@right', to: 'q2@left', tone: 'purple' }),
            S.text({ key: 'dec.n', x: 500, y: 520, anchor: 'top', w: 600, cls: 'wrap center neutraltext', size: 13.5, text: 'Three (1 × 4) · (4 × 2) products instead of three (3 × 4) · (4 × 2) ones.' })
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Append k₂ and v₂ to the cache',
        text: '<p><code>k₂</code> and <code>v₂</code> fly into the cache as its third row. The cache now holds K and V for all three tokens — <b>3 × 2</b> each, identical to the matrices the naive loop rebuilt from scratch.</p>' +
          '<p><code>q₂</code> stays outside. It is only needed for this one attention step (more on that in two steps).</p>',
        scene: function () {
          return [
            title('Cache grows by one row: 2 → 3 tokens'),
            GX(2, { dim: true }), cacheRegion(3),
            GK(3, { tone: 'teal', hl: rowsHl(3, null, 2), cellFrom: 'k2' }), GV(3, { tone: 'teal', hl: rowsHl(3, null, 2), cellFrom: 'v2' }),
            S.vector({ key: 'x2', x: 40, y: 430, values: X[2], cell: 50, cellH: 34, digits: 1, tone: 'orange', label: 'x₂ = "sat" · 1 × 4', dim: true }),
            S.vector({ key: 'q2', x: 400, y: 430, values: q2, cell: 58, cellH: 32, digits: 1, tone: 'orange', label: 'q₂ = x₂ · W_Q' }),
            S.text({ key: 'dec.n', x: 500, y: 520, anchor: 'top', w: 600, cls: 'wrap center neutraltext', size: 13.5, text: 'The orange row in K and V is the only one computed during this pass.' })
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Attention for the new token, straight from the cache',
        text: '<p>Now <span class="c-orange">q₂</span> scores itself against <b>every cached key</b>:</p>' +
          '<div class="formula">q₂ · Kᵀ = (1 × 2) · (2 × 3) → (1 × 3)</div>' +
          '<p><code>[0.3, 1.4] · [0.2, 0.6] = ' + f(SC[0], 2) + '</code>, <code>· [1.0, 1.2] = ' + f(SC[1], 2) + '</code>, <code>· [1.0, 0.7] = ' + f(SC[2], 2) + '</code>.</p>' +
          '<p>Divide by <code>√d_k = √2</code> → <code>' + SCS.map(function (s) { return f(s); }).join(', ') + '</code>, then softmax → weights <code>' + W.map(function (w) { return f(w); }).join(', ') + '</code>. "sat" pays most attention to "cat".</p>' +
          '<div class="note">No mask is needed: the cache only contains tokens up to the current one, so there is nothing in the future to hide.</div>',
        scene: function () {
          return [
            title('q₂ · Kᵀ / √2 → softmax'),
            GX(2, { dim: true }), cacheRegion(3),
            GK(3, { tone: 'teal', hl: { rows: [0, 1, 2], tone: 'orange' } }), GV(3, { tone: 'teal', dim: true }),
            S.vector({ key: 'q2', x: 40, y: 430, values: q2, cell: 54, cellH: 34, digits: 1, tone: 'orange', label: 'q₂ · 1 × 2' }),
            S.vector({ key: 'sc', x: 230, y: 430, values: SC, cell: 54, cellH: 34, digits: 2, tone: 'orange', label: 'q₂ · Kᵀ · 1 × 3' }),
            S.vector({ key: 'scs', x: 470, y: 430, values: SCS.map(function (s) { return rnd(s); }), cell: 62, cellH: 34, digits: 4, tone: 'orange', label: '÷ √2' }),
            S.vector({ key: 'w', x: 730, y: 430, values: W.map(function (s) { return rnd(s); }), cell: 62, cellH: 34, digits: 4, tone: 'green', label: 'softmax → weights' }),
            S.arrow({ key: 'a.sc', from: 'K@bottom', to: 'sc@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'a.s1', from: 'sc@right', to: 'scs@left', tone: 'muted' }),
            S.arrow({ key: 'a.s2', from: 'scs@right', to: 'w@left', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Mix the cached values — same answer as before',
        text: '<p>Finally, weight the <b>cached values</b> by those attention weights:</p>' +
          '<div class="formula">out₂ = w · V = (1 × 3) · (3 × 2) → (1 × 2)</div>' +
          '<p><code>' + f(W[0]) + '·[0.2, 0.6] + ' + f(W[1]) + '·[1.45, 0.75] + ' + f(W[2]) + '·[0.2, 1.5] = <b>' + vstr(OUT, 4) + '</b></code>.</p>' +
          '<p>That is <b>exactly</b> row 2 of the causal attention output from lesson 6. The cache is not an approximation: it gives bit-for-bit the same result, with one row of projections instead of three.</p>' +
          '<div class="note key">A KV cache changes how much work generation does, never what it computes.</div>',
        scene: function () {
          return [
            title('out₂ = ' + vstr(OUT, 4) + ' — identical to lesson 6', 'green'),
            GX(2, { dim: true }), cacheRegion(3),
            GK(3, { tone: 'teal', dim: true }), GV(3, { tone: 'teal', hl: { rows: [0, 1, 2], tone: 'orange' } }),
            S.vector({ key: 'w', x: 240, y: 430, values: W.map(function (s) { return rnd(s); }), cell: 62, cellH: 34, digits: 4, tone: 'green', label: 'weights · 1 × 3' }),
            S.vector({ key: 'out', x: 620, y: 430, values: OUT.map(function (s) { return rnd(s); }), cell: 72, cellH: 34, digits: 4, tone: 'green', label: 'out₂ = w · V · 1 × 2', glow: true }),
            S.arrow({ key: 'a.v', from: 'V@bottom', to: 'out@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'a.wo', from: 'w@right', to: 'out@left', tone: 'green' })
          ];
        }
      },
      {
        chapter: 'The KV cache',
        title: 'Why there is no "Q cache"',
        text: '<p>Notice what we did <i>not</i> store: the queries of old tokens. Look at the stage — <code>q₀</code> and <code>q₁</code> are <span class="c-red">red</span>.</p>' +
          '<p>A query is the question "what should <i>I</i> attend to?". At each decode step, only the <b>newest</b> token asks that question; the old tokens already got their answers in earlier passes. But every old token\'s <i>key</i> (to be found) and <i>value</i> (to be read) is needed again on every future step.</p>' +
          '<div class="note warn">That is why it is called a <b>KV</b> cache and not a QKV cache. Keys and values are looked at again and again; each query is used exactly once.</div>',
        scene: function () {
          return [
            title('Keys and values are reused. Queries are not.'),
            GX(2, { dim: true }), cacheRegion(3), GK(3, { tone: 'teal' }), GV(3, { tone: 'teal' }),
            S.vector({ key: 'q0', x: 60, y: 420, values: Q[0], cell: 54, cellH: 32, digits: 1, tone: 'red', label: 'q₀ (the) — used once, in pass 1', dim: true }),
            S.vector({ key: 'q1', x: 340, y: 420, values: Q[1], cell: 54, cellH: 32, digits: 1, tone: 'red', label: 'q₁ (cat) — used once', dim: true }),
            S.vector({ key: 'q2', x: 620, y: 420, values: q2, cell: 54, cellH: 32, digits: 1, tone: 'orange', label: 'q₂ (sat) — needed now', glow: true }),
            note('Only the newest token\'s query is ever needed. Cache K and V; discard Q.', 520)
          ];
        }
      },

      /* ================= chapter 3: prefill vs decode ================= */
      {
        chapter: 'Prefill vs decode',
        title: 'Two phases with different speeds',
        text: '<p>With a cache, every request has two phases:</p>' +
          '<ul><li><span class="c-accent">Prefill</span> — all prompt tokens in one parallel pass. Big matrix-times-matrix products keep the GPU busy. Its length sets the <span class="term">time to first token</span>.</li>' +
          '<li><span class="c-orange">Decode</span> — one token per pass, each a skinny vector-times-matrix product, each appending one row to the cache. Its speed is your "tokens per second".</li></ul>' +
          '<p>This is why a chatbot pauses briefly before it starts writing (prefill of your whole conversation), then streams words at a steady pace (decode).</p>',
        scene: function () {
          var out = [title('Prefill once, then decode token by token')];
          out.push(S.region({ key: 'pre', x: 40, y: 110, w: 330, h: 250, title: 'prefill · 1 pass', tone: 'accent' }));
          ['the', 'cat'].forEach(function (t, i) {
            out.push(S.token({ key: 'pt' + i, x: 130 + i * 150, y: 175, anchor: 'center', text: t, tone: 'accent', size: 15 }));
          });
          out.push(S.box({ key: 'pbox', x: 205, y: 270, anchor: 'center', w: 270, h: 70, text: 'all prompt tokens at once\n(n × 4) · (4 × 2)', tone: 'purple', size: 14 }));
          out.push(S.region({ key: 'dec', x: 420, y: 110, w: 540, h: 250, title: 'decode · 1 pass per new token', tone: 'orange' }));
          ['sat', 'on', 'the', 'mat'].forEach(function (t, i) {
            out.push(S.token({ key: 'dt' + i, x: 490 + i * 130, y: 175, anchor: 'center', text: t, tone: 'green', size: 15, delay: i * 250 }));
            out.push(S.box({ key: 'db' + i, x: 490 + i * 130, y: 270, anchor: 'center', w: 110, h: 70, text: 'pass ' + (i + 2) + '\n(1 × 4) · (4 × 2)', tone: 'orange', size: 12.5, delay: i * 250 }));
          });
          out.push(S.box({ key: 'ttft', x: 205, y: 430, anchor: 'center', w: 300, h: 56, text: 'sets time to first token', tone: 'accent', bold: true }));
          out.push(S.box({ key: 'tps', x: 690, y: 430, anchor: 'center', w: 400, h: 56, text: 'sets tokens per second', tone: 'orange', bold: true }));
          out.push(S.arrow({ key: 'a.pd', from: 'pre@right', to: 'dec@left', tone: 'teal', label: 'cache', labelDy: -12 }));
          return out;
        }
      },
      {
        chapter: 'Prefill vs decode',
        title: 'Counting the saved work',
        text: '<p>Back to the work grid: prompt of 2, then 6 generated tokens. Left is the naive loop, right is the cached loop.</p>' +
          '<p>With the cache, pass 1 (prefill) computes 2 rows, and every decode pass computes exactly <b>one</b> <span class="c-teal">new row</span>. Total: <b>' + CACHED_ROWS + '</b> instead of <b>' + NAIVE_ROWS + '</b>.</p>' +
          '<p>The naive cost is a triangle (it grows like n²/2); the cached cost is a diagonal (it grows like n). For long outputs the gap is enormous — that 1,000 + 1,000-token example goes from about 1.5 million row computations per layer to 2,000.</p>',
        scene: function () {
          return [
            title('Naive: ' + NAIVE_ROWS + ' rows · Cached: ' + CACHED_ROWS + ' rows'),
            S.text({ key: 'wg.t', x: 250, y: 82, anchor: 'top', text: 'naive', size: 15, bold: true, tone: 'red' }),
            workGrid('wgN', 250, 120, 'naive', { anchor: 'top', colLabels: ['t0', 't1', 't2', 't3', 't4', 't5', 't6', 't7'] }),
            S.text({ key: 'wg.t2', x: 750, y: 82, anchor: 'top', text: 'with KV cache', size: 15, bold: true, tone: 'teal' }),
            workGrid('wgC', 750, 120, 'cached', { anchor: 'top', colLabels: ['t0', 't1', 't2', 't3', 't4', 't5', 't6', 't7'] }),
            S.box({ key: 'wg.sum', x: 250, y: 420, anchor: 'top', w: 400, h: 46, mono: true, bold: true, size: 15, tone: 'red', text: 'sum = ' + NAIVE_ROWS + ' rows  (≈ n² / 2)' }),
            S.box({ key: 'wg.sum2', x: 750, y: 420, anchor: 'top', w: 400, h: 46, mono: true, bold: true, size: 15, tone: 'teal', text: 'sum = ' + CACHED_ROWS + ' rows  (= n)' })
          ];
        }
      },
      {
        chapter: 'Prefill vs decode',
        title: 'The cache removes recomputation, not attention',
        text: '<p>A common surprise: even with a cache, each new token gets a little slower than the last. Why?</p>' +
          '<p>The new query still has to be scored against <b>every</b> cached key and mix <b>every</b> cached value. At token 3 that is 3 dot products (what we just did); at token 1,000 it is 1,000; at token 100,000 it is 100,000 — per head, per layer.</p>' +
          '<div class="note warn">The cache saves the K/V <i>projections</i> of old tokens. It does not shrink the attention step itself, which still grows linearly with the length of the context. Long conversations really are slower per token.</div>',
        scene: function () {
          var lens = [3, 8, 16, 32];
          var out = [title('Each decode step reads the whole cache')];
          lens.forEach(function (n, i) {
            var y = 120 + i * 105;
            out.push(S.text({ key: 'ln' + i, x: 60, y: y + 18, anchor: 'left', text: 'token ' + n, size: 14, mono: true, bold: true, tone: 'orange' }));
            for (var c = 0; c < n; c++) {
              out.push(S.box({ key: 'lc' + i + '_' + c, x: 170 + c * 24, y: y + 4, w: 20, h: 28, text: '', tone: c === n - 1 ? 'orange' : 'teal', style: { padding: '0' }, delay: c * 12 }));
            }
            out.push(S.text({ key: 'lx' + i, x: 170, y: y + 42, anchor: 'tl', text: n + ' scores q · k  +  ' + n + ' values mixed', size: 12.5, tone: 'muted' }));
          });
          return out;
        }
      },
      {
        chapter: 'Prefill vs decode',
        title: 'Decode is memory-bound',
        text: '<p>One more consequence. During decode, each pass does very little arithmetic — one row — but it must <b>read every weight of the model</b> plus <b>the whole KV cache</b> from GPU memory to do it.</p>' +
          '<p>So decode speed is set by memory bandwidth, not by compute: it is <span class="term">memory-bound</span>. A 7B model in fp16 is about ' + W7_GIB.toFixed(1) + ' GiB of weights read for <i>every single token</i>.</p>' +
          '<div class="note scale">This is why servers batch many users together: the weights are read once and used for everyone\'s next token. But each user brings their own KV cache, which is why the cache\'s <i>size</i> becomes the real limit — the next chapter.</div>',
        scene: function () {
          return [
            title('Every decode step: read all weights + the whole cache'),
            S.box({ key: 'hbm', x: 250, y: 260, anchor: 'center', w: 330, h: 220, tone: 'muted', text: '', label: 'GPU memory' }),
            S.box({ key: 'mw', x: 250, y: 220, anchor: 'center', w: 280, h: 80, tone: 'purple', bold: true, text: 'model weights\n≈ ' + W7_GIB.toFixed(1) + ' GiB (7B, fp16)' }),
            S.box({ key: 'mc', x: 250, y: 315, anchor: 'center', w: 280, h: 60, tone: 'teal', bold: true, text: 'KV cache (grows)' }),
            S.box({ key: 'core', x: 750, y: 260, anchor: 'center', w: 240, h: 100, tone: 'orange', bold: true, text: 'compute cores\n1 new row of math', label: 'GPU compute' }),
            S.arrow({ key: 'a.rd', from: 'hbm@right', to: 'core@left', tone: 'orange', flow: true, width: 4, label: 'everything read, every token', labelDy: -14 }),
            note('Prefill is compute-bound (lots of math per byte read). Decode is memory-bound (little math per byte read).', 470)
          ];
        }
      },

      /* ================= chapter 4: memory cost ================= */
      {
        chapter: 'Memory cost',
        title: 'What exactly is stored',
        text: '<p>The cache holds one K vector and one V vector, for every token, in every attention head, in every layer:</p>' +
          '<div class="formula">size = 2 × layers × kv_heads × head_dim × tokens × bytes</div>' +
          '<p>The 2 is "one K plus one V". <span class="term">head_dim</span> is the length of each vector.</p>' +
          '<p>Our toy: 1 layer, 1 head, head_dim 2, 3 tokens → <code>2 × 1 × 1 × 2 × 3 = 12 numbers</code> — the 6 in K and the 6 in V you have been looking at.</p>',
        scene: function () {
          return [
            title('2 × layers × kv_heads × head_dim × tokens'),
            cacheRegion(3, { x: 300, y: 90, w: 400, h: 200 }),
            S.matrix({ key: 'K', x: 330, y: 130, data: K, cell: 58, cellH: 34, digits: 2, tone: 'teal', rowLabels: TOK, label: 'K', showShape: '3 × 2' }),
            S.matrix({ key: 'V', x: 520, y: 130, data: V, cell: 58, cellH: 34, digits: 2, tone: 'teal', rowLabels: TOK, label: 'V', showShape: '3 × 2' }),
            S.box({ key: 'form', x: 500, y: 360, anchor: 'top', w: 640, h: 50, mono: true, bold: true, size: 16, tone: 'orange', text: '2 × 1 layer × 1 head × 2 dims × 3 tokens = 12 numbers' }),
            note('Real models multiply every one of those factors — and the token count keeps growing during a conversation.', 450)
          ];
        }
      },
      {
        chapter: 'Memory cost',
        title: 'A real model: half a megabyte per token',
        text: '<p>Plug in a Llama-2-7B-style model: 32 layers, 32 KV heads, head_dim 128, fp16 (2 bytes per number).</p>' +
          '<div class="formula">2 × 32 × 32 × 128 × 2 bytes = ' + L2_TOK.toLocaleString('en-US') + ' bytes = 512 KiB per token</div>' +
          '<p>A full 4,096-token context: <code>512 KiB × 4096 = ' + L2_4K.toFixed(0) + ' GiB</code> — for <b>one</b> conversation. Serve 8 users at once and the caches alone take ' + (L2_4K * 8).toFixed(0) + ' GiB, more than the ' + W7_GIB.toFixed(1) + ' GiB of weights.</p>',
        scene: function () {
          return [
            title('Llama-2-7B style: 512 KiB of cache per token'),
            S.bars({ key: 'mem', x: 140, y: 110, w: 720, h: 300, values: [W7_GIB, L2_4K, L2_4K * 8], labels: ['weights (7B fp16)', 'cache · 1 user · 4k', 'cache · 8 users · 4k'], labelMono: false, labelSize: 13.5, max: 18, digits: 1, tone: 'teal', hl: 2, label: 'GiB of GPU memory', barW: 120 }),
            note('The cache, not the weights, often decides how many users one GPU can serve.', 480)
          ];
        }
      },
      {
        chapter: 'Memory cost',
        title: 'Try it: drag the context length',
        text: '<p>Drag the slider to change how many tokens are in the context, and watch the cache grow <b>linearly</b>.</p>' +
          '<p>Two bars: the Llama-2-7B style model with 32 KV heads, and a Llama-3-8B style model that uses <span class="term">GQA</span> with only 8 KV heads (next step). Same layers, same head_dim — 4× less cache.</p>' +
          '<div class="note scale">At 128k tokens the 32-head model would need 64 GiB of cache per conversation — more than most GPUs have. Long-context models are only practical because of tricks like GQA.</div>',
        scene: function (S2, ctx) {
          var n = ctx.state.ctxLen == null ? 32768 : ctx.state.ctxLen;
          var a = L2_TOK * n / GiB, b = L3_TOK * n / GiB;
          return [
            title('KV cache size grows linearly with context'),
            S.html({
              key: 'ui', x: 500, y: 70, anchor: 'top', w: 460, h: 76,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">context length = <span id="cv">32,768</span> tokens</div>' +
                '<input id="cslider" type="range" min="10" max="17" step="0.25" value="15" style="width:100%">' +
                '<div style="font-size:12px;color:var(--muted);margin-top:3px">1k · 2k · 4k · 8k · 16k · 32k · 64k · 128k (log scale)</div>'
            }),
            S.bars({ key: 'kvb', x: 200, y: 175, w: 600, h: 280, values: [a, b], labels: ['32 KV heads (Llama-2-7B style)', '8 KV heads, GQA (Llama-3-8B style)'], labelMono: false, labelSize: 13.5, max: 64, digits: 2, tone: 'teal', hl: 0, label: 'GiB of KV cache · one conversation · fp16', barW: 140 }),
            S.text({ key: 'kvn', x: 500, y: 520, anchor: 'top', text: fmtGiB(a) + ' GiB  vs  ' + fmtGiB(b) + ' GiB', size: 16, mono: true, bold: true, tone: 'orange' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var slider = el.querySelector('#cslider'), out = el.querySelector('#cv');
          if (!slider) return;
          var n = ctx.state.ctxLen == null ? 32768 : ctx.state.ctxLen;
          slider.value = String(Math.log2(n));
          out.textContent = n.toLocaleString('en-US');
          function onInput() {
            ctx.state.ctxLen = Math.round(Math.pow(2, parseFloat(slider.value)));
            out.textContent = ctx.state.ctxLen.toLocaleString('en-US');
            ctx.refresh();
          }
          slider.addEventListener('input', onInput);
          return function () { slider.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'Memory cost',
        title: 'GQA: many query heads share one K/V head',
        text: '<p>Multi-head attention (lesson 6) gives every head its own Q, K and V. <span class="term">GQA</span> — grouped-query attention — keeps many <span class="c-orange">query heads</span> but lets each <i>group</i> of them share one <span class="c-teal">K/V head</span>.</p>' +
          '<p>On the stage: 8 query heads in 2 groups of 4, sharing 2 K/V heads. Only the K/V heads are cached, so the cache is <b>4× smaller</b>. Llama-3-8B does exactly this with 32 query heads and 8 K/V heads.</p>' +
          '<p>The extreme is <span class="term">MQA</span>: all query heads share a single K/V head. Quality drops a little; GQA is the popular middle ground.</p>',
        scene: function () {
          var out = [title('8 query heads → 2 shared K/V heads → 4× smaller cache')];
          for (var i = 0; i < 8; i++) {
            out.push(S.box({ key: 'qh' + i, x: 110 + i * 112, y: 150, anchor: 'center', w: 86, h: 48, text: 'Q head ' + (i + 1), tone: 'orange', size: 13 }));
          }
          out.push(S.box({ key: 'kv0', x: 278, y: 360, anchor: 'center', w: 260, h: 64, text: 'K/V head 1', tone: 'teal', bold: true }));
          out.push(S.box({ key: 'kv1', x: 726, y: 360, anchor: 'center', w: 260, h: 64, text: 'K/V head 2', tone: 'teal', bold: true }));
          for (var j = 0; j < 8; j++) {
            out.push(S.arrow({ key: 'ga' + j, from: 'qh' + j + '@bottom', to: (j < 4 ? 'kv0' : 'kv1') + '@top', tone: 'muted' }));
          }
          out.push(S.text({ key: 'gq', x: 500, y: 430, anchor: 'top', text: 'cached: 2 K/V heads instead of 8  →  2 / 8 = 1/4 of the memory', size: 15, bold: true, tone: 'teal' }));
          return out;
        }
      },
      {
        chapter: 'Memory cost',
        title: 'Other ways to shrink the cache',
        text: '<p>Because the cache is such a big cost, serving systems attack it from every side:</p>' +
          '<ul><li><b>Quantise it.</b> Store K and V in 8 bits (or fewer) instead of 16: half the memory, small accuracy cost.</li>' +
          '<li><b><span class="term">PagedAttention</span>.</b> Allocate the cache in small blocks as it grows, instead of reserving the maximum length up front. No more memory reserved for tokens that never arrive. This is the core idea of vLLM.</li>' +
          '<li><b><span class="term">sliding-window attention</span>.</b> Each layer only attends to the last W tokens, so its cache never holds more than W rows.</li></ul>',
        scene: function () {
          return [
            title('Three common tricks'),
            S.box({ key: 'tr1', x: 190, y: 270, anchor: 'center', w: 270, h: 190, tone: 'teal', size: 14, text: 'fp16 → int8\n\n16 bits → 8 bits\nper number\n\n½ the memory', label: 'quantised cache' }),
            S.box({ key: 'tr2', x: 500, y: 270, anchor: 'center', w: 270, h: 190, tone: 'teal', size: 14, text: 'blocks of 16 tokens\nallocated on demand\n\nno memory reserved\nfor unused length', label: 'paged cache (vLLM)' }),
            S.box({ key: 'tr3', x: 810, y: 270, anchor: 'center', w: 270, h: 190, tone: 'teal', size: 14, text: 'keep only the\nlast W tokens\n\ncache size capped\nat W', label: 'sliding window' }),
            note('GQA, quantisation and paging are usually combined — they multiply.', 440)
          ];
        }
      },

      /* ================= chapter 5: context window ================= */
      {
        chapter: 'Context window',
        title: 'Our toy has a 3-token context window',
        text: '<p>The <span class="term">context window</span> is the maximum number of tokens — prompt <i>plus</i> generated output — that the model can handle in one sequence.</p>' +
          '<p>Our toy makes it concrete. Lesson 4 gave it positional vectors for positions <b>0, 1 and 2 only</b>. So "the cat sat" fits, but a 4th token, "on", has no position vector: the model has never seen position 3 and has no defined way to process it. <span class="c-red">Context window = 3 tokens.</span></p>' +
          '<p>Real models are the same story with bigger numbers: they are trained on sequences up to some length, and that length is the window.</p>',
        scene: function () {
          var toks = ['the', 'cat', 'sat', 'on'];
          var pos = ['[0.0, 0.1, 0.0, 0.1]', '[0.1, 0.0, 0.1, 0.0]', '[0.0, −0.1, 0.0, −0.1]', 'no vector'];
          var out = [title('Positions 0, 1, 2 exist. Position 3 does not.')];
          out.push(S.region({ key: 'win', x: 60, y: 120, w: 660, h: 260, title: 'context window · 3 positions', tone: 'accent' }));
          toks.forEach(function (t, i) {
            var bad = i === 3;
            out.push(S.token({ key: 'ct' + i, x: 170 + i * 220, y: 190, anchor: 'center', text: t, size: 17, tone: bad ? 'red' : 'accent', glow: bad || undefined }));
            out.push(S.box({ key: 'cp' + i, x: 170 + i * 220, y: 300, anchor: 'center', w: 196, h: 56, mono: true, size: 13, text: 'pos ' + i + '\n' + pos[i], tone: bad ? 'red' : 'purple' }));
          });
          out.push(note('A 4th token would need a position the model was never trained on.', 440));
          return out;
        }
      },
      {
        chapter: 'Context window',
        title: 'Everything shares the window',
        text: '<p>A common mistake is to think the window is "how long my question can be". It is the total of <b>everything</b> in the sequence:</p>' +
          '<ul><li>the system prompt,</li><li>the whole conversation history,</li><li>any pasted or retrieved documents,</li><li>and the answer being generated (up to <code>max_tokens</code>).</li></ul>' +
          '<p>The bar adds them up for an 8,192-token model. 600 + 5,200 + 1,800 + 1,000 = <b>8,600</b> — <span class="c-red">408 tokens over</span>. Something has to give.</p>',
        scene: function () {
          var parts = [['system', 600, 'purple'], ['chat history', 5200, 'accent'], ['documents', 1800, 'teal'], ['answer (max_tokens)', 1000, 'green']];
          var X0 = 60, PX = 820 / 8192, x = X0, out = [title('System + history + documents + answer ≤ window')];
          parts.forEach(function (p, i) {
            var w = p[1] * PX;
            var last = i === parts.length - 1;
            out.push(S.box({ key: 'bp' + i, x: x, y: 220, w: w, h: 80, tone: p[2], size: 13, text: last ? '' : p[0] + '\n' + p[1].toLocaleString('en-US'), sub: last ? p[0] + ' · ' + p[1].toLocaleString('en-US') : undefined, subTone: 'green', allowOverlap: true }));
            x += w;
          });
          var lim = X0 + 8192 * PX;
          out.push(S.arrow({ key: 'lim', points: [[lim, 196], [lim, 300]], head: false, tone: 'red', width: 3, dashed: true }));
          out.push(S.text({ key: 'limt', x: lim, y: 192, anchor: 'bottom', text: 'window = 8,192', size: 13.5, bold: true, tone: 'red' }));
          out.push(S.text({ key: 'tot', x: 500, y: 110, anchor: 'top', text: 'total = 8,600 tokens', size: 16, mono: true, bold: true, tone: 'red' }));
          out.push(note('Tokens past the red line do not fit. The API rejects the request, or something must be cut.', 440));
          return out;
        }
      },
      {
        chapter: 'Context window',
        title: 'When the window is full',
        text: '<p>What happens depends on the software around the model — the model itself cannot read past its window.</p>' +
          '<ul><li><b>Reject.</b> Most APIs return an error if prompt + <code>max_tokens</code> exceeds the window.</li>' +
          '<li><b><span class="term">truncation</span>.</b> Chat apps usually drop the <span class="c-red">oldest messages</span> (keeping the system prompt). The model simply forgets them.</li>' +
          '<li><b>Summarise.</b> Replace old turns with a short summary, so the gist survives in fewer tokens.</li>' +
          '<li><b>Retrieve.</b> Store history or documents outside and fetch only relevant pieces — the idea behind RAG (section 3).</li></ul>' +
          '<div class="note warn">When a long chat "forgets" something you said at the start, this is usually why. Nothing went wrong in the model — the text was cut out of the window.</div>',
        scene: function () {
          var msgs = ['system prompt', 'user: hi, I\'m Sam', 'assistant: hello Sam!', 'user: …', 'assistant: …', 'user: …', 'user: what\'s my name?'];
          var out = [title('Truncation: the oldest turns fall out')];
          out.push(S.region({ key: 'winr', x: 300, y: 85, w: 400, h: 470, title: 'context window', tone: 'accent' }));
          var slot = 0;
          msgs.forEach(function (m, i) {
            var dropped = i === 1 || i === 2;
            var y = dropped ? 140 + i * 58 : 140 + (slot++) * 58;
            out.push(S.box({ key: 'm' + i, x: dropped ? 160 : 500, y: y, anchor: 'center', w: dropped ? 230 : 320, h: 44, text: m, size: 13.5, tone: i === 0 ? 'purple' : (dropped ? 'red' : (i === 6 ? 'orange' : 'accent')), dim: dropped || undefined }));
          });
          out.push(S.text({ key: 'dropt', x: 160, y: 300, anchor: 'top', w: 220, cls: 'wrap center', text: 'dropped to make room — "Sam" is gone', size: 13, tone: 'red', bold: true }));
          return out;
        }
      },
      {
        chapter: 'Context window',
        title: 'Why windows are limited at all',
        text: '<p>Three costs grow with the length n:</p>' +
          '<ol><li><b>Attention scores.</b> Prefill builds an n × n score matrix per head per layer. Our toy\'s is 3 × 3 = 9 numbers. At 4,096 tokens it is 16.8 million; at 128k it is 17 billion. Compute grows like <b>n²</b>.</li>' +
          '<li><b>KV cache memory</b>, growing like <b>n</b> (previous chapter).</li>' +
          '<li><b>Training.</b> The model only learns to handle positions it was trained on. Going beyond them usually breaks it (lesson 4\'s positional encodings stop making sense), unless the model is specifically extended, e.g. by rescaling RoPE and fine-tuning on long text.</li></ol>',
        scene: function () {
          var CAUSAL = [[1, 0, 0], [0.2311, 0.7689, 0], [0.2245, 0.4818, 0.2937]];
          return [
            title('n tokens → n × n attention scores'),
            S.matrix({ key: 'att', x: 110, y: 140, data: CAUSAL, cell: 60, cellH: 44, digits: 2, heat: true, tone: 'orange', rowLabels: TOK, colLabels: TOK, label: 'toy · 3 × 3 causal attention weights', showShape: true }),
            S.box({ key: 'n1', x: 640, y: 170, anchor: 'center', w: 400, h: 50, mono: true, size: 15, tone: 'muted', text: '3 tokens      →  9 scores' }),
            S.box({ key: 'n2', x: 640, y: 240, anchor: 'center', w: 400, h: 50, mono: true, size: 15, tone: 'orange', text: '4,096 tokens  →  16.8 million' }),
            S.box({ key: 'n3', x: 640, y: 310, anchor: 'center', w: 400, h: 50, mono: true, size: 15, tone: 'red', text: '131,072 tokens →  17.2 billion', bold: true }),
            S.text({ key: 'n4', x: 640, y: 350, anchor: 'top', text: 'per head, per layer', size: 13, tone: 'muted' }),
            note('Doubling the window quadruples the attention work of prefill. Optimised kernels (FlashAttention) avoid storing the n × n matrix, but the compute is still n².', 450)
          ];
        }
      },
      {
        chapter: 'Context window',
        title: 'Bigger is not automatically better',
        text: '<p>Context windows have grown fast: GPT-2 had 1,024 tokens, Llama 2 had 4,096, Llama 3.1 has 128k, and some commercial models offer a million or more.</p>' +
          '<p>But a token being <i>inside</i> the window does not guarantee the model uses it well. Models tend to recall information at the very start and end of a long prompt better than information buried in the middle ("lost in the middle").</p>' +
          '<p>And every token in the window costs money and time on every request: prefill processes all of it and the cache stores all of it. Putting only the relevant text in the window is often both cheaper and more accurate — which is the whole argument for RAG in the next section.</p>',
        scene: function () {
          return [
            title('Context windows over time'),
            S.bars({ key: 'cw', x: 120, y: 110, w: 760, h: 300, values: [1, 4, 128, 1000], labels: ['GPT-2 (2019)', 'Llama 2 (2023)', 'Llama 3.1 (2024)', 'largest today'], labelMono: false, labelSize: 13.5, max: 1000, digits: 0, tone: 'accent', hl: 3, label: 'thousands of tokens (1k, 4k, 128k, 1M+)', barW: 110 }),
            note('A longer window is a capability, not a guarantee: long prompts are slower, cost more, and their middle is recalled less reliably.', 480)
          ];
        }
      },

      /* ================= chapter 6: in practice ================= */
      {
        chapter: 'In practice',
        title: 'The cache in real code',
        text: '<p>In Hugging Face <code>transformers</code> the cache is called <code>past_key_values</code>. <code>model.generate()</code> uses it automatically (<code>use_cache=True</code> is the default).</p>' +
          '<p>Writing the loop by hand shows the two phases plainly: one call on the whole prompt (prefill), then one call per token that passes <b>only the new token id</b> plus the cache (decode).</p>',
        scene: function () {
          return [
            title('Prefill once, then feed one token + the cache'),
            S.code({
              key: 'hf', x: 500, y: 76, anchor: 'top', w: 760, h: 420, title: 'kv_cache_loop.py', lang: 'py', hl: [7, 13, 14], size: 14,
              code: 'import torch\nfrom transformers import AutoTokenizer, AutoModelForCausalLM\ntok = AutoTokenizer.from_pretrained("gpt2")\nmodel = AutoModelForCausalLM.from_pretrained("gpt2")\n\nids = tok("the cat", return_tensors="pt").input_ids\nout = model(ids, use_cache=True)              # prefill: whole prompt\ncache = out.past_key_values                   # K, V for every layer\nnext_id = out.logits[:, -1:].argmax(-1)\n\nfor _ in range(20):                           # decode\n    print(tok.decode(next_id[0]), end="")\n    out = model(next_id, past_key_values=cache, use_cache=True)\n    cache = out.past_key_values               # one row longer\n    next_id = out.logits[:, -1:].argmax(-1)'
            }),
            note('Line 13 passes a single token. Without the cache you would have to pass the whole growing sequence every time.', 520)
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Prompt caching: reuse a prefill across requests',
        text: '<p>The same idea one level up. Many requests start with the same long prefix — a big system prompt, a set of instructions, a document everyone asks about.</p>' +
          '<p>Since K and V of a token depend only on the tokens <i>before</i> it, the cache for an identical prefix is identical too. <span class="term">prompt caching</span> keeps that prefix\'s KV cache on the server, so the next request skips its prefill and only processes the new part.</p>' +
          '<p>Result: much faster time to first token and, on hosted APIs, cheaper input tokens for the cached part.</p>' +
          '<div class="note warn">It only works for an <b>exact prefix</b>. Change one token near the start — even a timestamp in the system prompt — and every K and V after it changes, so nothing after that point can be reused.</div>',
        scene: function () {
          return [
            title('Same prefix → same KV cache → skip its prefill'),
            S.text({ key: 'r1l', x: 40, y: 168, anchor: 'left', text: 'request 1', size: 14, bold: true, tone: 'muted' }),
            S.text({ key: 'r2l', x: 40, y: 318, anchor: 'left', text: 'request 2', size: 14, bold: true, tone: 'muted' }),
            S.box({ key: 'r1p', x: 160, y: 140, w: 440, h: 56, text: 'system prompt + manual  (5,000 tokens)', tone: 'teal', bold: true }),
            S.box({ key: 'r1q', x: 610, y: 140, w: 200, h: 56, text: 'question A', tone: 'accent' }),
            S.box({ key: 'r2p', x: 160, y: 290, w: 440, h: 56, text: 'same 5,000 tokens → read from cache', tone: 'teal', bold: true, glow: true }),
            S.box({ key: 'r2q', x: 610, y: 290, w: 200, h: 56, text: 'question B', tone: 'orange', bold: true }),
            S.arrow({ key: 'a.pc', from: 'r1p@bottom', to: 'r2p@top', tone: 'teal', flow: true, label: 'KV cache kept on the server', labelDx: 120 }),
            S.text({ key: 'pc.n', x: 830, y: 318, anchor: 'left', text: 'only this\nis prefilled', size: 13.5, tone: 'orange', bold: true }),
            note('Prefix caching (vLLM, SGLang) and provider "prompt caching" features are this exact idea.', 430)
          ];
        }
      }
    ],

    summary: [
      'Each generated token needs a forward pass. Old tokens\' <b>K and V rows never change</b> (each row depends only on its own token and, through the causal mask, on earlier ones), so recomputing them is pure waste.',
      'The <b>KV cache</b> stores K and V for every past token in every layer. Each decode step projects only the new token and appends one row — and the result is <b>identical</b> to recomputing (our out₂ = [0.8023, 0.9366] both ways).',
      'Only K and V are cached, not Q: each query is used once, by the newest token; keys and values are read on every later step.',
      'Generation has two phases: <b>prefill</b> (whole prompt in parallel, sets time to first token) and <b>decode</b> (one token per pass, memory-bound, sets tokens per second).',
      'Cache size = 2 × layers × kv_heads × head_dim × tokens × bytes — 512 KiB per token for a Llama-2-7B-style model. <b>GQA</b>, quantisation and paging shrink it.',
      'The <b>context window</b> is the maximum total of prompt + output tokens. It is limited by training positions, n² attention compute and linear cache memory; overflowing it means errors or dropped (forgotten) text.'
    ],

    quiz: [
      {
        q: 'Why can the K and V rows of earlier tokens be reused when a new token is appended?',
        options: ['Because the weights W_K and W_V are frozen during generation', 'Because of the causal mask: an earlier token never attends to later tokens, so its hidden vectors — and so its K and V — in every layer stay the same', 'Because K and V are approximations anyway', 'Because the new token is always similar to old ones'],
        answer: 1,
        why: 'Frozen weights alone are not enough: in a model without a causal mask, every token\'s hidden vector would change when a new token arrived. The causal mask is what guarantees old rows are unaffected by later tokens.'
      },
      {
        q: 'Why does the cache store keys and values but not queries?',
        options: ['Queries are too large to store', 'At each step only the newest token\'s query is needed; old queries were used once and are never needed again', 'Queries are recomputed from the keys', 'Queries are the same for every token'],
        answer: 1,
        why: 'The new token asks the question (its query) and compares it with every earlier key, then reads every earlier value. Old queries already did their job in their own pass.'
      },
      {
        q: 'A model has 40 layers, 8 KV heads, head_dim 128, and stores the cache in fp16 (2 bytes). How big is the cache per token?',
        options: ['40 KiB', '80 KiB', '160 KiB', '320 KiB'],
        answer: 2,
        why: '2 (K and V) × 40 × 8 × 128 × 2 bytes = 163,840 bytes = 160 KiB.'
      },
      {
        q: 'With a KV cache, is generating the 10,000th token as fast as generating the 10th?',
        options: ['Yes — the cache makes every step constant time', 'No — the new query still attends over all 10,000 cached keys and values, and all of them must be read from memory', 'No — the cache must be rebuilt every 1,000 tokens', 'Yes — but only with GQA'],
        answer: 1,
        why: 'The cache removes the re-projection of old tokens, not the attention over them. Each step still does one dot product per cached key and reads the whole cache, so per-token cost grows linearly with context length.'
      },
      {
        q: 'An 8,192-token model receives a 7,500-token prompt with <code>max_tokens = 1000</code>. What is the problem?',
        options: ['None — only the prompt counts towards the window', '7,500 + 1,000 = 8,500 exceeds the window, so the request may be rejected or the input truncated', 'The KV cache will be too small for the prompt', 'The model will automatically summarise the prompt'],
        answer: 1,
        why: 'The window covers prompt plus generated tokens together. 7,500 + 1,000 = 8,500 > 8,192, so the software must reject the request, cut the input, or allow fewer output tokens.'
      }
    ]
  });
})();
