/* Lesson 02-llm/05 — Self-Attention (Q, K, V).
   Every number is computed below from the shared toy inputs in docs/TOY-NUMBERS.md
   ("the cat sat", d_model = 4, d_k = 2), so the steps cannot disagree. */

(function () {
  'use strict';

  /* ================= the numbers ================= */
  var TOK = ['the', 'cat', 'sat'];
  var X = [[0.2, 0.2, 0.0, 0.4], [1.0, 0.1, 0.9, 0.2], [0.1, 0.8, 0.2, 0.6]];
  var Wq = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var Wk = [[0, 1], [1, 0], [1, 0], [0, 1]];
  var Wv = [[1, 0], [0, 1], [0.5, 0.5], [0, 1]];
  var DK = 2, SQ = Math.sqrt(DK);

  function mm(A, B) {
    return A.map(function (row) {
      return B[0].map(function (_, j) {
        return row.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0);
      });
    });
  }
  function tr(A) { return A[0].map(function (_, j) { return A.map(function (r) { return r[j]; }); }); }
  function softmax(row) {
    var m = Math.max.apply(null, row);
    var e = row.map(function (v) { return Math.exp(v - m); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }
  function f(v, d) { return (Math.abs(v) < 5e-10 ? 0 : v).toFixed(d == null ? 2 : d); }
  function vec(v, d) { return '[' + v.map(function (x) { return f(x, d); }).join(', ') + ']'; }

  var Q = mm(X, Wq), K = mm(X, Wk), V = mm(X, Wv);
  var KT = tr(K);
  var SC = mm(Q, KT);                                   /* raw scores 3×3 */
  var SS = SC.map(function (r) { return r.map(function (v) { return v / SQ; }); });  /* scaled */
  var EX = SS.map(function (r) { return r.map(Math.exp); });
  var EXSUM = EX.map(function (r) { return r.reduce(function (a, b) { return a + b; }, 0); });
  var W = SS.map(softmax);                              /* attention weights 3×3 */
  var O = mm(W, V);                                     /* output 3×2 */
  var CAUSAL = SS.map(function (r, i) {
    return softmax(r.map(function (v, j) { return j > i ? -Infinity : v; }).map(function (v) { return v === -Infinity ? -1e9 : v; }));
  });

  /* ================= helpers ================= */
  function cp(base, over) {
    var o = {}, k;
    for (k in base) o[k] = base[k];
    if (over) for (k in over) o[k] = over[k];
    return o;
  }
  function blank(r, c) {
    var o = [];
    for (var i = 0; i < r; i++) { o.push([]); for (var j = 0; j < c; j++) o[i].push(''); }
    return o;
  }
  /* fill only the listed rows of a matrix */
  function rowsOf(M, rows, digits) {
    return M.map(function (r, i) {
      return r.map(function (v) { return rows.indexOf(i) >= 0 ? v : ''; });
    });
  }
  function cellsOf(M, cells) {
    return M.map(function (r, i) {
      return r.map(function (v, j) {
        for (var n = 0; n < cells.length; n++) if (cells[n][0] === i && cells[n][1] === j) return v;
        return '';
      });
    });
  }
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return LV.S.text({ key: 'n', x: 500, y: y || 520, anchor: 'top', w: w || 820, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function sym(key, x, y, t) {
    return LV.S.text({ key: key, x: x, y: y, anchor: 'center', text: t, size: 28, bold: true, tone: 'muted' });
  }
  function work(t, y, label, x) {
    return LV.S.box({ key: 'work', x: x || 500, y: y || 430, anchor: 'top', text: t, tone: 'orange', mono: true, size: 14, bold: true, label: label || 'worked out', style: { whiteSpace: 'pre', textAlign: 'left', padding: '10px 16px' } });
  }

  /* ---- shared geometry ---- */
  var CH2 = { cell: 52, cellH: 36 };
  var GX = { key: 'X', x: 40, y: 232, data: X, cell: 52, cellH: 36, tone: 'accent', label: 'X  (input vectors)', showShape: true, rowLabels: TOK, rowLabelW: 44, digits: 1 };
  var GW_POS = { x: 385, y: 204 };
  var GWq = { key: 'Wq', data: Wq, cell: 52, cellH: 36, tone: 'purple', label: 'W_Q', showShape: true, digits: 1 };
  var GWk = { key: 'Wk', data: Wk, cell: 52, cellH: 36, tone: 'purple', label: 'W_K', showShape: true, digits: 1 };
  var GWv = { key: 'Wv', data: Wv, cell: 52, cellH: 36, tone: 'purple', label: 'W_V', showShape: true, digits: 1 };
  var RES_POS = { x: 585, y: 232 };
  var GQ = { key: 'Q', data: Q, cell: 52, cellH: 36, tone: 'accent', label: 'Q  (queries)', showShape: true, rowLabels: TOK, rowLabelW: 44, digits: 2 };
  var GK = { key: 'K', data: K, cell: 52, cellH: 36, tone: 'pink', label: 'K  (keys)', showShape: true, rowLabels: TOK, rowLabelW: 44, digits: 2 };
  var GV = { key: 'V', data: V, cell: 52, cellH: 36, tone: 'teal', label: 'V  (values)', showShape: true, rowLabels: TOK, rowLabelW: 44, digits: 2 };
  /* the "collected" stack on the right */
  var STACK = { cell: 46, cellH: 28 };
  function stacked(G, y) { return cp(G, { x: 805, y: y, cell: 46, cellH: 28 }); }

  /* chapter 3 geometry */
  var G3Q = cp(GQ, { x: 40, y: 220 });
  var GKT = { key: 'KT', x: 300, y: 190, data: KT, cell: 60, cellH: 36, tone: 'pink', label: 'Kᵀ  (keys, transposed)', showShape: true, colLabels: TOK, digits: 2 };
  var GS = { key: 'S', x: 600, y: 202, data: SC, cell: 64, cellH: 40, tone: 'neutral', label: 'scores = Q · Kᵀ', showShape: true, rowLabels: TOK, rowLabelW: 44, colLabels: TOK, digits: 2 };

  /* chapter 4 geometry */
  var GSS = { key: 'SS', x: 40, y: 200, data: SS, cell: 64, cellH: 40, tone: 'neutral', label: 'scaled scores', showShape: true, rowLabels: TOK, rowLabelW: 44, colLabels: TOK, digits: 3 };
  var GW = { key: 'W', x: 590, y: 200, data: W, cell: 64, cellH: 40, tone: 'green', label: 'attention weights', showShape: true, rowLabels: TOK, rowLabelW: 44, colLabels: TOK, digits: 3, heat: true };

  /* chapter 5 geometry */
  var G5W = cp(GW, { x: 30, y: 200 });
  var G5V = cp(GV, { x: 385, y: 220 });
  var GO = { key: 'O', x: 655, y: 220, data: O, cell: 64, cellH: 36, tone: 'green', label: 'output', showShape: true, rowLabels: TOK, rowLabelW: 44, digits: 4 };

  var gloss = {
    'self-attention': 'A layer in which every token computes a weighted average of information from every token in the same sequence (including itself). The weights are computed from the tokens themselves.',
    'query': 'A vector each token produces that says "this is what I am looking for". Row i of Q = X[i] · W_Q.',
    'key': 'A vector each token produces that says "this is what I contain, match me against queries". Row j of K = X[j] · W_K.',
    'value': 'A vector each token produces that holds the information it hands over if it is attended to. Row j of V = X[j] · W_V.',
    'projection': 'Multiplying a vector by a weight matrix to turn it into a new vector, often of a different length. Here 4 numbers → 2 numbers.',
    'attention score': 'The dot product of one token\'s query with another token\'s key. Higher = more relevant. One score per (query token, key token) pair.',
    'attention weights': 'The scores after scaling and softmax: positive numbers in each row that add up to 1. Row i says how much token i takes from each token.',
    'softmax': 'Turns any list of numbers into positive numbers that add up to 1: exponentiate each, then divide by the total.',
    'd_k': 'The length of each query and key vector. In this toy example d_k = 2; in GPT-style models it is typically 64 or 128 per head.',
    'dot product': 'Multiply two equal-length vectors position by position and add the results. Large when the vectors point the same way.',
    'transpose': 'Flip a matrix over its diagonal so rows become columns. A 3 × 2 matrix becomes 2 × 3. Written Kᵀ.',
    'weighted average': 'An average where each item has its own weight; the weights are non-negative and sum to 1.',
    'contextual embedding': 'A token vector that has been mixed with information from the surrounding tokens, so the same word gets a different vector in different sentences.',
    'causal mask': 'A mask that sets the scores for future tokens to −∞ before softmax, so a token can only attend to itself and earlier tokens. Covered in the next lesson.'
  };

  /* ================= steps ================= */
  var steps = [];

  /* ---------------- chapter 1: the problem ---------------- */
  function sentenceTokens(y, xs, extra) {
    var S = LV.S, out = [];
    for (var i = 0; i < 3; i++) {
      out.push(S.token(cp({ key: 'tk' + i, x: xs[i], y: y, anchor: 'center', text: TOK[i], tone: 'accent', size: 18 }, extra && extra[i])));
    }
    return out;
  }

  steps.push({
    chapter: 'Why attention',
    title: 'Where we are: three tokens, three vectors',
    text: '<p>We pick up exactly where <b>Token Embeddings</b> and <b>Positional Encoding</b> left off. The sentence ' +
      '<span class="c-accent">"the cat sat"</span> has become three vectors of 4 numbers each, stacked into a matrix ' +
      '<span class="c-accent">X</span>.</p>' +
      '<p>Row <i>i</i> of X is <code>E[token i] + P[i]</code>: the token\'s embedding plus its position vector. ' +
      'Shape: <b>3 tokens × 4 dimensions</b> → <code>(3, 4)</code>.</p>' +
      '<p>This lesson is about the single operation that turns these vectors into something much smarter: ' +
      '<span class="term">self-attention</span>.</p>',
    scene: function (S) {
      return [
        title('"the cat sat" as a (3 × 4) matrix'),
        sentenceTokens(110, [400, 500, 600]),
        S.arrow({ key: 'aX', from: 'tk1@bottom', to: 'X@top', tone: 'muted', label: 'embedding + position', labelDx: 90, gap: 10 }),
        S.matrix(cp(GX, { x: 500, y: 215, anchor: 'top', colLabels: ['d0', 'd1', 'd2', 'd3'] })),
        note('Each row is one token. Each column is one of the d_model = 4 dimensions. Real models use d_model = 4,096 or more, but the arithmetic is identical.', 440, 700)
      ];
    }
  });

  steps.push({
    chapter: 'Why attention',
    title: 'Each vector only knows about itself',
    text: '<p>Look at the <span class="c-orange">cat</span> row. It was built from just two things: the embedding of "cat" and the vector for position 1.</p>' +
      '<p>So it is <b>exactly the same</b> in "the cat sat", "the cat food" and "the cat burglar". Nothing in it says anything about the ' +
      'neighbouring words — yet the neighbours are what decide what "cat" means here.</p>' +
      '<p>The classic example is <i>bank</i>: "river bank" and "bank loan" start with the same vector for "bank". ' +
      'Something has to <b>mix information between tokens</b>.</p>',
    scene: function (S) {
      return [
        title('The "cat" vector is blind to its neighbours'),
        sentenceTokens(110, [400, 500, 600], [{ dim: true }, { tone: 'orange', glow: true }, { dim: true }]),
        S.arrow({ key: 'aX', from: 'tk1@bottom', to: 'X@top', tone: 'muted', label: 'embedding + position', labelDx: 90, gap: 10 }),
        S.matrix(cp(GX, { x: 500, y: 215, anchor: 'top', colLabels: ['d0', 'd1', 'd2', 'd3'], hl: { rows: [1], tone: 'orange' }, focus: true })),
        note('X[cat] = E[cat] + P[1] = [0.9, 0.1, 0.8, 0.2] + [0.1, 0.0, 0.1, 0.0] = [1.0, 0.1, 0.9, 0.2] — the same in every sentence where "cat" sits at position 1.', 440, 760)
      ];
    }
  });

  steps.push({
    chapter: 'Why attention',
    title: 'Let every token look at every token',
    text: '<p>Self-attention lets each token <b>look at every token in the sentence, including itself</b>, decide how relevant each one is, ' +
      'and pull in a blend of their information.</p>' +
      '<p>Here <span class="c-orange">cat</span> is asking the question. It will get a relevance number for <i>the</i>, for <i>sat</i>, ' +
      'and for itself. The other two tokens do exactly the same thing at the same time.</p>' +
      '<p>It is called <b>self</b>-attention because the tokens attend to other tokens of the <i>same</i> sequence.</p>',
    scene: function (S) {
      return [
        title('"cat" asks: how relevant is each token to me?'),
        sentenceTokens(230, [220, 500, 780], [{}, { tone: 'orange', glow: true }, {}]),
        S.arrow({ key: 'l0', points: ['tk1@top', [500, 150], [220, 150], 'tk0@top'], tone: 'orange', label: 'how relevant?', labelDy: -12 }),
        S.arrow({ key: 'l2', points: ['tk1@top', [500, 150], [780, 150], 'tk2@top'], tone: 'orange', label: 'how relevant?', labelDy: -12 }),
        S.arrow({ key: 'l1', points: ['tk1@bottom', [500, 300], [560, 300], [560, 230], 'tk1@right'], tone: 'orange', label: 'and itself', labelDx: 50 }),
        S.matrix(cp(GX, { x: 500, y: 360, anchor: 'top', dim: true, hl: { rows: [1], tone: 'orange' }, focus: true }))
      ];
    }
  });

  steps.push({
    chapter: 'Why attention',
    title: 'In: X. Out: one new vector per token',
    text: '<p>From the outside, self-attention is a box. In go <b>3 vectors</b>, out come <b>3 vectors</b> — one per token, in the same order.</p>' +
      '<p>The difference is that each output row is a <span class="term">contextual embedding</span>: a blend that contains information from the ' +
      'whole sentence, weighted by relevance.</p>' +
      '<p>In this toy example the output rows have 2 numbers each — that is <span class="term">d_k</span> = 2, and we will see why below. ' +
      'Shape: <code>(3, 4) → (3, 2)</code>.</p>',
    deeper: '<p>In a real transformer the output of attention is projected back to d_model with one more weight matrix (W_O), so that ' +
      'it can be added to the input. That projection belongs with multi-head attention and the transformer block, the next two lessons.</p>',
    scene: function (S) {
      return [
        title('Self-attention, seen from outside'),
        S.matrix(cp(GX, { x: 40, y: 232 })),
        S.box({ key: 'attn', x: 500, y: 290, anchor: 'center', w: 200, h: 96, text: 'self-attention', tone: 'purple', bold: true, size: 17, sub: 'learned weights inside' }),
        S.matrix(cp(GO, { x: 700, y: 232, data: blank(3, 2), label: 'output (contextual)', showShape: '3 × 2' })),
        S.arrow({ key: 'aIn', from: 'X', to: 'attn', tone: 'accent', flow: true, width: 2.5 }),
        S.arrow({ key: 'aOut', from: 'attn', to: 'O', tone: 'green', flow: true, width: 2.5 }),
        note('The output is empty for now. By the end of this lesson every one of its six numbers will have been computed in front of you.', 470, 700)
      ];
    }
  });

  steps.push({
    chapter: 'Why attention',
    title: 'The search-engine analogy: query, key, value',
    text: '<p>Inside the box, every token plays three roles at once:</p>' +
      '<ul><li><span class="c-accent">Query</span> — "what am I looking for?"</li>' +
      '<li><span class="c-pink">Key</span> — "what do I contain?" (the label others match against)</li>' +
      '<li><span class="c-teal">Value</span> — "what do I hand over if you pick me?"</li></ul>' +
      '<div class="note analogy">Think of a video site. You type a <b>query</b>. Every video has a title and tags — its <b>key</b>. ' +
      'The site compares your query with every key, and what you actually get back is the <b>value</b>: the video itself. ' +
      'Attention does this softly: instead of returning the single best match, it returns a blend of all values, weighted by how well each key matched.</div>',
    scene: function (S) {
      return [
        title('Every token produces a query, a key and a value'),
        S.box({ key: 'qa', x: 200, y: 260, anchor: 'center', w: 220, h: 84, text: 'query\n"what am I looking for?"', tone: 'accent', size: 15, bold: true }),
        S.box({ key: 'ka', x: 500, y: 260, anchor: 'center', w: 220, h: 84, text: 'key\n"what do I contain?"', tone: 'pink', size: 15, bold: true }),
        S.box({ key: 'va', x: 800, y: 260, anchor: 'center', w: 220, h: 84, text: 'value\n"what I hand over"', tone: 'teal', size: 15, bold: true }),
        S.arrow({ key: 'qk', from: 'qa', to: 'ka', label: 'compare', tone: 'orange' }),
        S.arrow({ key: 'kv', from: 'ka', to: 'va', label: 'good match →\ntake more', tone: 'orange' }),
        note('Query · key decides how much. The value decides what. Keeping those two jobs separate is what makes attention so flexible.', 420, 700)
      ];
    }
  });

  /* ---------------- chapter 2: Q, K, V ---------------- */
  steps.push({
    chapter: 'Queries, keys, values',
    title: 'Three learned weight matrices',
    text: '<p>The three roles come from three <span class="c-purple">weight matrices</span>: <code>W_Q</code>, <code>W_K</code> and <code>W_V</code>. ' +
      'They are learned during training, like every other weight in the model.</p>' +
      '<p>Each is <code>(4, 2)</code>: it takes a 4-number token vector and produces a 2-number vector. That operation is a ' +
      '<span class="term">projection</span>, and the output length (2) is <span class="term">d_k</span>.</p>' +
      '<div class="note">These toy weights are deliberately simple (0s, 1s and a 0.5) so you can check every multiplication in your head. ' +
      'Trained weights look like random-ish decimals.</div>',
    scene: function (S) {
      return [
        title('W_Q, W_K, W_V — each (4 × 2)'),
        S.matrix(cp(GWq, { x: 170, y: 190 })),
        S.matrix(cp(GWk, { x: 438, y: 190 })),
        S.matrix(cp(GWv, { x: 706, y: 190 })),
        S.text({ key: 'wqs', x: 232, y: 420, anchor: 'top', text: 'makes queries', tone: 'accent', size: 14, bold: true }),
        S.text({ key: 'wks', x: 500, y: 420, anchor: 'top', text: 'makes keys', tone: 'pink', size: 14, bold: true }),
        S.text({ key: 'wvs', x: 768, y: 420, anchor: 'top', text: 'makes values', tone: 'teal', size: 14, bold: true }),
        note('4 rows because the input has d_model = 4 numbers. 2 columns because we chose d_k = 2.', 490, 700)
      ];
    }
  });

  function ch2Frame(Gw, Gres, extra) {
    var S = LV.S;
    return [
      S.matrix(cp(GX, extra && extra.x)),
      S.matrix(cp(Gw, cp(GW_POS, extra && extra.w))),
      S.matrix(cp(Gres, cp(RES_POS, extra && extra.r))),
      sym('dot', 362, 300, '·'),
      sym('eq', 562, 300, '=')
    ];
  }

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'Q = X · W_Q',
    text: '<p>To get every token\'s <span class="term">query</span> at once, multiply the whole input matrix by <code>W_Q</code>.</p>' +
      '<p>Shapes: <code>(3, 4) · (4, 2) → (3, 2)</code>. The inner 4s match, and the result has one row per token and d_k = 2 columns.</p>' +
      '<p>This is the matrix multiply from <b>Matrices & Matrix Multiplication</b> — each output cell is a dot product of a row of X with a column of W_Q.</p>',
    code: 'Q = X @ W_q        # (3, 4) @ (4, 2) -> (3, 2)',
    scene: function (S) {
      return [title('Q = X · W_Q     (3 × 4) · (4 × 2) → (3 × 2)')].concat(
        ch2Frame(GWq, GQ, { r: { data: blank(3, 2) } }),
        [note('Q starts empty. Each row will be one token\'s query.', 470, 700)]);
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'The query for "cat", by hand',
    text: '<p>Row 1 of X (<span class="c-orange">cat</span>) against the two columns of W_Q:</p>' +
      '<ul><li>column 0: <code>1.0×1 + 0.1×0 + 0.9×1 + 0.2×0 = 1.90</code></li>' +
      '<li>column 1: <code>1.0×0 + 0.1×1 + 0.9×0 + 0.2×1 = 0.30</code></li></ul>' +
      '<p>So <code>q_cat = [1.90, 0.30]</code>. These toy weights simply add dimensions 0+2 and 1+3; a trained W_Q mixes all four in learned proportions.</p>',
    scene: function (S) {
      return [title('q_cat = X[cat] · W_Q')].concat(
        ch2Frame(GWq, GQ, {
          x: { hl: { rows: [1], tone: 'orange' }, focus: true },
          w: { hl: { cols: [0, 1], tone: 'orange' } },
          r: { data: rowsOf(Q, [1]), hl: { rows: [1], tone: 'orange' } }
        }),
        [work('col 0:  1.0×1 + 0.1×0 + 0.9×1 + 0.2×0 = ' + f(Q[1][0]) + '\ncol 1:  1.0×0 + 0.1×1 + 0.9×0 + 0.2×1 = ' + f(Q[1][1]), 440, 'row "cat" · each column of W_Q')]);
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'All three queries',
    text: '<p>The same two dot products for <i>the</i> and <i>sat</i> fill the rest of <span class="c-accent">Q</span>:</p>' +
      '<ul><li><code>q_the = [0.2+0.0, 0.2+0.4] = [0.20, 0.60]</code></li>' +
      '<li><code>q_sat = [0.1+0.2, 0.8+0.6] = [0.30, 1.40]</code></li></ul>' +
      '<p>Notice the same W_Q is used for every token. That is why one matrix multiply does all of them at once — and why attention runs so well on GPUs.</p>',
    scene: function (S) {
      return [title('Q is complete: one query per token')].concat(
        ch2Frame(GWq, GQ, {}),
        [work('q_the = ' + vec(Q[0]) + '    q_cat = ' + vec(Q[1]) + '    q_sat = ' + vec(Q[2]), 440, 'Q, row by row')]);
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'K = X · W_K',
    text: '<p>Q slides off to the side to wait. Now the <span class="term">key</span>s: same X, different weights, <code>K = X · W_K</code>, ' +
      'again <code>(3, 4) · (4, 2) → (3, 2)</code>.</p>' +
      '<p>For <i>cat</i>: <code>[0.1 + 0.9, 1.0 + 0.2] = [1.00, 1.20]</code>.</p>' +
      '<p>Because W_K is different from W_Q, a token\'s key is <b>not</b> the same as its query. "What I am looking for" and "what I offer" are allowed to differ.</p>',
    code: 'K = X @ W_k        # (3, 4) @ (4, 2) -> (3, 2)',
    scene: function (S) {
      return [title('K = X · W_K     (3 × 4) · (4 × 2) → (3 × 2)')].concat(
        ch2Frame(GWk, GK, {}),
        [S.matrix(stacked(GQ, 40)),
          work('k_the = ' + vec(K[0]) + '    k_cat = ' + vec(K[1]) + '    k_sat = ' + vec(K[2]), 440, 'K, row by row')]);
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'V = X · W_V',
    text: '<p>And the <span class="term">value</span>s: <code>V = X · W_V</code>, <code>(3, 4) · (4, 2) → (3, 2)</code>.</p>' +
      '<p>For <i>cat</i>: column 0 is <code>1.0×1 + 0.9×0.5 = 1.45</code>, column 1 is <code>0.1 + 0.9×0.5 + 0.2 = 0.75</code>.</p>' +
      '<p>The values are what actually gets passed along. Queries and keys only decide <i>how much</i> of each value each token receives.</p>',
    code: 'V = X @ W_v        # (3, 4) @ (4, 2) -> (3, 2)',
    scene: function (S) {
      return [title('V = X · W_V     (3 × 4) · (4 × 2) → (3 × 2)')].concat(
        ch2Frame(GWv, GV, {}),
        [S.matrix(stacked(GQ, 40)), S.matrix(stacked(GK, 205)),
          work('v_the = ' + vec(V[0]) + '    v_cat = ' + vec(V[1]) + '    v_sat = ' + vec(V[2]), 440, 'V, row by row')]);
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'One token, three roles',
    text: '<p>Here are Q, K and V side by side, with the <span class="c-orange">cat</span> row lit up in each.</p>' +
      '<ul><li><code>q_cat = [1.90, 0.30]</code> — what cat is looking for.</li>' +
      '<li><code>k_cat = [1.00, 1.20]</code> — how cat advertises itself to other queries.</li>' +
      '<li><code>v_cat = [1.45, 0.75]</code> — what cat hands over to whoever attends to it.</li></ul>' +
      '<p>All three are <code>(3, 2)</code>: 3 tokens, d_k = 2 numbers each.</p>',
    scene: function (S) {
      var h = { hl: { rows: [1], tone: 'orange' }, focus: true };
      return [
        title('Every token now has a query, a key and a value'),
        S.matrix(cp(GQ, cp(h, { x: 90, y: 220 }))),
        S.matrix(cp(GK, cp(h, { x: 410, y: 220 }))),
        S.matrix(cp(GV, cp(h, { x: 730, y: 220 }))),
        S.text({ key: 'qr', x: 170, y: 400, anchor: 'top', text: 'what cat is\nlooking for', tone: 'accent', size: 14, bold: true, cls: 'center' }),
        S.text({ key: 'kr', x: 490, y: 400, anchor: 'top', text: 'what cat\noffers to match', tone: 'pink', size: 14, bold: true, cls: 'center' }),
        S.text({ key: 'vr', x: 810, y: 400, anchor: 'top', text: 'what cat\nhands over', tone: 'teal', size: 14, bold: true, cls: 'center' })
      ];
    }
  });

  steps.push({
    chapter: 'Queries, keys, values',
    title: 'Why "self": all three come from the same X',
    text: '<p>Q, K and V are not three different inputs. They are three different <b>views of the same X</b>, made by three different weight matrices.</p>' +
      '<div class="note warn">A common confusion: "where do the keys and values come from — some database?" No. In self-attention every query, key and ' +
      'value is computed from the tokens of the sentence itself. (In <i>cross</i>-attention, used in translation models, keys and values come from a second sequence.)</div>' +
      '<p>Why three matrices instead of just comparing X with X? Because the model can learn that what a word <i>seeks</i> (a verb seeking its subject) ' +
      'is different from what it <i>is</i>.</p>',
    scene: function (S) {
      return [
        title('Three projections of one input'),
        S.matrix(cp(GX, { x: 40, y: 232 })),
        S.matrix(stacked(GQ, 40)), S.matrix(stacked(GK, 205)), S.matrix(stacked(GV, 370)),
        S.arrow({ key: 'pq', from: 'X@right', to: 'Q@left', tone: 'purple', label: '· W_Q', gap: 8 }),
        S.arrow({ key: 'pk', from: 'X@right', to: 'K@left', tone: 'purple', label: '· W_K', gap: 8 }),
        S.arrow({ key: 'pv', from: 'X@right', to: 'V@left', tone: 'purple', label: '· W_V', gap: 8 })
      ];
    }
  });

  /* ---------------- chapter 3: scores ---------------- */
  function ch3Frame(o) {
    var S = LV.S;
    o = o || {};
    return [
      S.matrix(cp(G3Q, o.q)),
      S.matrix(cp(GKT, o.k)),
      S.matrix(cp(GS, o.s)),
      sym('dot', 272, 300, '·'),
      sym('eq', 568, 300, '=')
    ];
  }

  steps.push({
    chapter: 'Attention scores',
    title: 'Compare every query with every key',
    text: '<p>Now each query has to be compared with each key. The comparison is a <span class="term">dot product</span>: big when the two vectors point the same way.</p>' +
      '<p>To do all 3 × 3 = 9 comparisons in one go we multiply Q by the <span class="term">transpose</span> of K:</p>' +
      '<div class="formula">scores = Q · Kᵀ</div>' +
      '<p>Shapes: <code>(3, 2) · (2, 3) → (3, 3)</code>. Transposing K turns its rows (one key per token) into columns, so the inner 2s line up.</p>',
    code: 'scores = Q @ K.T    # (3, 2) @ (2, 3) -> (3, 3)',
    scene: function (S) {
      return [title('Q · Kᵀ     (3 × 2) · (2 × 3) → (3 × 3)')].concat(
        ch3Frame({ s: { data: blank(3, 3) } }),
        [note('Row = the token asking (its query). Column = the token being looked at (its key).', 470, 760)]);
    }
  });

  steps.push({
    chapter: 'Attention scores',
    title: 'One score: how much does "cat" care about "the"?',
    text: '<p>Cell <code>[cat][the]</code> is the dot product of <span class="c-accent">q_cat</span> with <span class="c-pink">k_the</span>:</p>' +
      '<div class="formula">[1.90, 0.30] · [0.20, 0.60] = 1.90×0.20 + 0.30×0.60 = 0.56</div>' +
      '<p>That single number is an <span class="term">attention score</span>. On its own it means nothing; it only matters compared with the other scores in the same row.</p>',
    scene: function (S) {
      return [title('score[cat][the] = q_cat · k_the')].concat(
        ch3Frame({
          q: { hl: { rows: [1], tone: 'orange' }, focus: true },
          k: { hl: { cols: [0], tone: 'orange' }, focus: true },
          s: { data: cellsOf(SC, [[1, 0]]), hl: { cells: [[1, 0]], tone: 'orange' } }
        }),
        [work('1.90 × 0.20  +  0.30 × 0.60  =  0.38 + 0.18  =  ' + f(SC[1][0]), 440, 'q_cat · k_the')]);
    }
  });

  steps.push({
    chapter: 'Attention scores',
    title: 'The rest of the "cat" row',
    text: '<p>Same query, the other two keys:</p>' +
      '<ul><li><code>q_cat · k_cat = 1.90×1.00 + 0.30×1.20 = 2.26</code></li>' +
      '<li><code>q_cat · k_sat = 1.90×1.00 + 0.30×0.70 = 2.11</code></li></ul>' +
      '<p>So <i>cat</i> scores itself highest (2.26), <i>sat</i> a close second (2.11), and <i>the</i> far behind (0.56). ' +
      'The model has, in effect, decided that "the" tells cat little.</p>',
    scene: function (S) {
      return [title('The "cat" row: 0.56, 2.26, 2.11')].concat(
        ch3Frame({
          q: { hl: { rows: [1], tone: 'orange' }, focus: true },
          k: { hl: { cols: [0, 1, 2], tone: 'orange' } },
          s: { data: rowsOf(SC, [1]), hl: { rows: [1], tone: 'orange' } }
        }),
        [work('q_cat · k_the = 1.90×0.20 + 0.30×0.60 = ' + f(SC[1][0]) + '\nq_cat · k_cat = 1.90×1.00 + 0.30×1.20 = ' + f(SC[1][1]) + '\nq_cat · k_sat = 1.90×1.00 + 0.30×0.70 = ' + f(SC[1][2]), 430, 'one query against all three keys')]);
    }
  });

  steps.push({
    chapter: 'Attention scores',
    title: 'All nine scores',
    text: '<p>Doing the same for the <i>the</i> and <i>sat</i> queries fills the whole <code>(3, 3)</code> score matrix. Darker = higher score.</p>' +
      '<p>Read it row by row: <b>row i is everything token i thinks about the other tokens</b>. Row <i>sat</i>: it cares most about <i>cat</i> (1.98) — ' +
      'a verb looking at its subject, at least in our toy.</p>' +
      '<div class="note warn">The matrix is <b>not symmetric</b>: [cat][sat] = 2.11 but [sat][cat] = 1.98. "How much cat wants sat" uses q_cat and k_sat, ' +
      'while "how much sat wants cat" uses q_sat and k_cat — different vectors.</div>',
    scene: function (S) {
      return [title('The full score matrix')].concat(
        ch3Frame({ s: { heat: true } }),
        [note('row the: ' + SC[0].map(function (v) { return f(v); }).join(', ') + '      row cat: ' + SC[1].map(function (v) { return f(v); }).join(', ') + '      row sat: ' + SC[2].map(function (v) { return f(v); }).join(', '), 450, 820)]);
    }
  });

  steps.push({
    chapter: 'Attention scores',
    title: 'Divide by √d_k',
    text: '<p>Before softmax, every score is divided by <code>√d_k</code>. Here d_k = 2, so we divide by <code>√2 ≈ 1.414</code>: ' +
      'e.g. <code>2.26 / 1.414 = 1.598</code>.</p>' +
      '<p><b>Why?</b> A dot product adds up d_k products. With d_k = 128, scores get roughly √128 ≈ 11 times bigger than with d_k = 1. ' +
      'Softmax of big numbers is nearly all-or-nothing — one token gets ~100% — and its gradient becomes almost zero, so the model stops learning. ' +
      'Dividing by √d_k keeps the scores around the same size whatever d_k is.</p>',
    deeper: '<p>If the entries of q and k are independent with mean 0 and variance 1, then q · k is a sum of d_k terms each of variance 1, so its variance is d_k ' +
      'and its standard deviation √d_k. Dividing by √d_k brings the standard deviation back to 1.</p>',
    code: 'scaled = scores / np.sqrt(d_k)    # d_k = 2',
    scene: function (S) {
      return [
        title('scaled = scores / √d_k = scores / 1.414'),
        S.matrix(cp(GS, { x: 40, y: 202, heat: true })),
        S.arrow({ key: 'aSc', from: 'S@right', to: 'SS@left', tone: 'orange', label: '÷ √2', width: 2.5, gap: 12 }),
        S.matrix(cp(GSS, { x: 600, y: 202, heat: true })),
        work('[cat][cat]:  2.26 / 1.414 = ' + f(SS[1][1], 3) + '        [cat][the]:  0.56 / 1.414 = ' + f(SS[1][0], 3), 450, 'every cell divided by the same number')
      ];
    }
  });

  /* ---------------- chapter 4: softmax ---------------- */
  steps.push({
    chapter: 'Softmax → weights',
    title: 'Softmax, part 1: exponentiate',
    text: '<p>A score row like <code>[0.396, 1.598, 1.492]</code> is not yet usable as "how much of each". We want positive numbers that add up to 1. ' +
      'That is what <span class="term">softmax</span> does, in two moves.</p>' +
      '<p>Move one: raise <i>e</i> to each score. Everything becomes positive, and bigger scores grow much faster:</p>' +
      '<p><code>e^0.396 = ' + f(EX[1][0], 3) + '</code>, <code>e^1.598 = ' + f(EX[1][1], 3) + '</code>, <code>e^1.492 = ' + f(EX[1][2], 3) + '</code>.</p>',
    scene: function (S) {
      return [
        title('Softmax of the "cat" row — step 1: e^x'),
        S.matrix(cp(GSS, { hl: { rows: [1], tone: 'orange' }, focus: true })),
        S.vector({ key: 'ex', x: 390, y: 238, values: EX[1], labels: TOK, cell: 64, cellH: 40, tone: 'orange', digits: 3, label: 'e^score' }),
        S.arrow({ key: 'aEx', from: 'SS@right', to: 'ex@left', tone: 'orange', label: 'exp', gap: 10 }),
        work('e^' + f(SS[1][0], 3) + ' = ' + f(EX[1][0], 3) + '     e^' + f(SS[1][1], 3) + ' = ' + f(EX[1][1], 3) + '     e^' + f(SS[1][2], 3) + ' = ' + f(EX[1][2], 3) + '\nsum = ' + f(EXSUM[1], 3), 430, 'exponentiate, then add them up')
      ];
    }
  });

  steps.push({
    chapter: 'Softmax → weights',
    title: 'Softmax, part 2: divide by the total',
    text: '<p>Move two: divide each exponential by their sum, ' + f(EXSUM[1], 3) + '.</p>' +
      '<ul><li>the: <code>' + f(EX[1][0], 3) + ' / ' + f(EXSUM[1], 3) + ' = ' + f(W[1][0], 4) + '</code></li>' +
      '<li>cat: <code>' + f(EX[1][1], 3) + ' / ' + f(EXSUM[1], 3) + ' = ' + f(W[1][1], 4) + '</code></li>' +
      '<li>sat: <code>' + f(EX[1][2], 3) + ' / ' + f(EXSUM[1], 3) + ' = ' + f(W[1][2], 4) + '</code></li></ul>' +
      '<p>These are <span class="c-green">attention weights</span>: cat will take <b>13.7%</b> of its new vector from <i>the</i>, ' +
      '<b>45.5%</b> from itself and <b>40.9%</b> from <i>sat</i>. They add up to exactly 1.</p>',
    code: 'e = np.exp(row)\nweights = e / e.sum()   # [0.1366, 0.4546, 0.4088]',
    scene: function (S) {
      return [
        title('Softmax of the "cat" row — step 2: divide by the sum'),
        S.matrix(cp(GSS, { hl: { rows: [1], tone: 'orange' }, focus: true })),
        S.vector({ key: 'ex', x: 390, y: 238, values: EX[1], labels: TOK, cell: 64, cellH: 40, tone: 'orange', digits: 3, label: 'e^score' }),
        S.arrow({ key: 'aEx', from: 'SS@right', to: 'ex@left', tone: 'orange', label: 'exp', gap: 10 }),
        S.bars({ key: 'pb', x: 700, y: 150, w: 260, h: 220, values: W[1], labels: TOK, max: 0.6, tone: 'green', hl: 1, hlTone: 'green', digits: 3, label: 'weights for "cat" (sum = 1)' }),
        S.arrow({ key: 'aPb', from: 'ex@right', to: 'pb@left', tone: 'green', label: '÷ ' + f(EXSUM[1], 2), labelDy: -14, gap: 10 }),
        work(f(EX[1][0], 3) + '/' + f(EXSUM[1], 3) + ' = ' + f(W[1][0], 4) + '    ' + f(EX[1][1], 3) + '/' + f(EXSUM[1], 3) + ' = ' + f(W[1][1], 4) + '    ' + f(EX[1][2], 3) + '/' + f(EXSUM[1], 3) + ' = ' + f(W[1][2], 4), 450, 'divide by the sum')
      ];
    }
  });

  steps.push({
    chapter: 'Softmax → weights',
    title: 'Every row gets its own softmax',
    text: '<p>Softmax is applied to <b>each row separately</b> — each token gets its own budget of 1 to spend across the sentence.</p>' +
      '<p>The result is the <code>(3, 3)</code> <span class="term">attention weights</span> matrix. The column on the right checks the row sums: all exactly 1.000.</p>' +
      '<div class="note warn">Softmax goes along rows (<code>axis=-1</code>), not columns. Columns do <b>not</b> sum to 1: column <i>cat</i> adds to ' +
      f(W[0][1] + W[1][1] + W[2][1], 3) + '. Getting the axis wrong is a classic bug that still produces numbers, just wrong ones.</div>',
    code: 'weights = softmax(scaled, axis=-1)   # (3, 3), each row sums to 1',
    scene: function (S) {
      return [
        title('softmax(scaled scores), row by row'),
        S.matrix(cp(GSS, { heat: true })),
        S.arrow({ key: 'aSm', from: 'SS@right', to: 'W@left', tone: 'green', label: 'softmax\nper row', width: 2.5, gap: 12 }),
        S.matrix(GW),
        S.vector({ key: 'rs', x: 890, y: 220, vertical: true, values: W.map(function (r) { return r[0] + r[1] + r[2]; }), cell: 60, cellH: 40, tone: 'muted', digits: 3, label: 'sum', colLabels: null })
      ];
    }
  });

  steps.push({
    chapter: 'Softmax → weights',
    title: 'Reading the attention pattern',
    text: '<p>This grid is what people mean by an <b>attention pattern</b>. Each row is a token deciding where to look.</p>' +
      '<ul><li><i>the</i> spreads out almost evenly (28%, 40%, 32%) — it has no strong preference.</li>' +
      '<li><i>cat</i> splits between itself (45%) and <i>sat</i> (41%).</li>' +
      '<li><i>sat</i> looks mostly at <i>cat</i> (48%).</li></ul>' +
      '<div class="note scale">Our toy numbers are small, so the pattern is soft. In a trained model, many heads are extremely sharp: ' +
      'one head might put 95% of a pronoun\'s weight on the noun it refers to, another always looks at the previous token. ' +
      'Different heads learn different patterns — that is the next lesson.</div>',
    scene: function (S) {
      return [
        title('Who looks at whom'),
        S.matrix(cp(GW, { x: 355, y: 160, cell: 80, cellH: 50 })),
        S.text({ key: 'rowlab', x: 340, y: 420, anchor: 'top', text: 'rows = the token asking (query)', tone: 'accent', size: 14, bold: true }),
        S.text({ key: 'collab', x: 640, y: 420, anchor: 'top', text: 'columns = the token looked at (key)', tone: 'pink', size: 14, bold: true }),
        note('Biggest weight in each row: the → cat (' + f(W[0][1], 3) + '),  cat → cat (' + f(W[1][1], 3) + '),  sat → cat (' + f(W[2][1], 3) + ').', 480, 760)
      ];
    }
  });

  steps.push({
    chapter: 'Softmax → weights',
    title: 'Try it: what the scaling factor does',
    text: '<p>Drag the slider. It changes the number we divide the <span class="c-orange">cat</span> scores by before softmax. ' +
      'The bars are recomputed for real on every move.</p>' +
      '<ul><li><b>Small divisor</b> (scores stay big) → softmax gets sharp: one token takes nearly everything.</li>' +
      '<li><b>Large divisor</b> → the weights flatten towards 1/3 each.</li></ul>' +
      '<p>√d_k = 1.414 is the value the real formula uses for our d_k = 2. Setting the divisor to 0.25 shows what <i>unscaled</i> scores ' +
      'from a big d_k would feel like: cat ignores "the" almost entirely.</p>',
    scene: function (S, ctx) {
      var d = ctx.state.div == null ? SQ : ctx.state.div;
      var w = softmax(SC[1].map(function (v) { return v / d; }));
      var top = w.indexOf(Math.max.apply(null, w));
      return [
        title('Divide the scores by different numbers'),
        S.vector({ key: 'raw', x: 60, y: 210, values: SC[1], labels: TOK, cell: 70, cellH: 40, tone: 'orange', digits: 2, label: 'raw scores for "cat"' }),
        S.html({
          key: 'ui', x: 60, y: 340, w: 330, h: 96,
          html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">divide by <span id="dv">1.41</span></div>' +
            '<input id="dslider" type="range" min="0.25" max="6" step="0.01" value="1.41" style="width:100%">' +
            '<div style="font-size:12px;color:var(--muted);margin-top:4px">0.25 = sharp · 1.41 = √d_k · 6 = flat</div>'
        }),
        S.arrow({ key: 'aSl', from: 'raw@right', to: 'pb@left', tone: 'green', label: 'softmax(s / divisor)', gap: 12 }),
        S.bars({ key: 'pb', x: 640, y: 150, w: 300, h: 240, values: w, labels: TOK, max: 1, tone: 'green', hl: top, hlTone: 'green', digits: 3, label: 'weights for "cat"' }),
        S.text({ key: 'n', x: 60, y: 500, anchor: 'tl', w: 880, cls: 'wrap neutraltext', size: 14, text: 'Whatever you choose, the three bars always add up to 1 — the divisor only changes how sharp the choice is, never the total.' })
      ];
    },
    onEnter: function (ctx) {
      var el = ctx.el('ui');
      if (!el) return;
      var slider = el.querySelector('#dslider'), out = el.querySelector('#dv');
      if (!slider) return;
      var d = ctx.state.div == null ? SQ : ctx.state.div;
      slider.value = String(d);
      out.textContent = d.toFixed(2);
      function onInput() {
        ctx.state.div = parseFloat(slider.value);
        out.textContent = ctx.state.div.toFixed(2);
        ctx.refresh();
      }
      slider.addEventListener('input', onInput);
      return function () { slider.removeEventListener('input', onInput); };
    }
  });

  /* ---------------- chapter 5: mix the values ---------------- */
  function ch5Frame(o) {
    var S = LV.S;
    o = o || {};
    return [
      S.matrix(cp(G5W, o.w)),
      S.matrix(cp(G5V, o.v)),
      S.matrix(cp(GO, o.o)),
      sym('dot', 336, 300, '·'),
      sym('eq', 613, 300, '=')
    ];
  }

  steps.push({
    chapter: 'Mix the values',
    title: 'Output = weights · V',
    text: '<p>Last move. Each token\'s output is a <span class="term">weighted average</span> of all the <span class="c-teal">value</span> vectors, ' +
      'using its row of attention weights.</p>' +
      '<p>As a matrix multiply: <code>weights · V</code>, shapes <code>(3, 3) · (3, 2) → (3, 2)</code>. The inner 3 is the number of tokens: ' +
      'each token\'s weight lines up with that token\'s value row.</p>',
    code: 'out = weights @ V    # (3, 3) @ (3, 2) -> (3, 2)',
    scene: function (S) {
      return [title('output = weights · V     (3 × 3) · (3 × 2) → (3 × 2)')].concat(
        ch5Frame({ o: { data: blank(3, 2) } }),
        [note('The values come back from where we parked them. Now the weights decide how much of each value every token receives.', 470, 760)]);
    }
  });

  steps.push({
    chapter: 'Mix the values',
    title: 'The output for "cat", by hand',
    text: '<p>Take cat\'s weights <code>[' + f(W[1][0], 4) + ', ' + f(W[1][1], 4) + ', ' + f(W[1][2], 4) + ']</code> and scale each value vector by its weight, then add:</p>' +
      '<p>' + f(W[1][0], 4) + ' × v_the + ' + f(W[1][1], 4) + ' × v_cat + ' + f(W[1][2], 4) + ' × v_sat = <b>' + vec(O[1], 4) + '</b></p>' +
      '<p>Cat\'s new vector is mostly its own value plus sat\'s, with a little of the\'s. It now <b>contains information about the verb</b> next to it — ' +
      'something the original X[cat] never had.</p>',
    scene: function (S) {
      var lines = [0, 1, 2].map(function (j) {
        return f(W[1][j], 4) + ' × ' + vec(V[j]) + ' = ' + vec([W[1][j] * V[j][0], W[1][j] * V[j][1]], 4);
      });
      return [title('out_cat = Σ weight × value')].concat(
        ch5Frame({
          w: { hl: { rows: [1], tone: 'orange' }, focus: true, heat: false },
          v: { hl: { rows: [0, 1, 2], tone: 'orange' } },
          o: { data: rowsOf(O, [1]), hl: { rows: [1], tone: 'orange' } }
        }),
        [work(lines.join('\n') + '\n' + '                            sum = ' + vec(O[1], 4), 420, 'scale each value row, then add')]);
    }
  });

  steps.push({
    chapter: 'Mix the values',
    title: 'All three outputs',
    text: '<p>The same weighted sum for <i>the</i> and <i>sat</i> completes the output:</p>' +
      '<ul><li><code>out_the = ' + vec(O[0], 4) + '</code></li><li><code>out_cat = ' + vec(O[1], 4) + '</code></li><li><code>out_sat = ' + vec(O[2], 4) + '</code></li></ul>' +
      '<p>This is the box from the start of the lesson, now filled in: <code>(3, 4)</code> in, <code>(3, 2)</code> out, every number accounted for.</p>' +
      '<div class="note key">Self-attention = for every token, a weighted average of every token\'s value, where the weights come from query–key dot products.</div>',
    scene: function (S) {
      return [title('The output of self-attention')].concat(
        ch5Frame({ o: { glow: true } }),
        [note('Compare out_the ' + vec(O[0]) + ' with v_the ' + vec(V[0]) + ': "the" has pulled in a lot from cat and sat.', 470, 760)]);
    }
  });

  function scatterSvg(showOut) {
    var W0 = 440, H0 = 360, m = 44, max = 1.6;
    function px(v) { return m + v / max * (W0 - 2 * m); }
    function py(v) { return H0 - m - v / max * (H0 - 2 * m); }
    var s = '<svg width="' + W0 + '" height="' + H0 + '" viewBox="0 0 ' + W0 + ' ' + H0 + '" style="font-family:var(--mono);font-size:13px">';
    /* axes */
    s += '<line x1="' + m + '" y1="' + (H0 - m) + '" x2="' + (W0 - m + 10) + '" y2="' + (H0 - m) + '" style="stroke:var(--muted)" />';
    s += '<line x1="' + m + '" y1="' + (H0 - m) + '" x2="' + m + '" y2="' + (m - 10) + '" style="stroke:var(--muted)" />';
    [0, 0.5, 1, 1.5].forEach(function (t) {
      s += '<text x="' + px(t) + '" y="' + (H0 - m + 18) + '" text-anchor="middle" style="fill:var(--muted)">' + t + '</text>';
      s += '<text x="' + (m - 8) + '" y="' + (py(t) + 4) + '" text-anchor="end" style="fill:var(--muted)">' + t + '</text>';
    });
    s += '<text x="' + (W0 - m) + '" y="' + (H0 - 8) + '" text-anchor="end" style="fill:var(--muted)">dim 0</text>';
    s += '<text x="' + 6 + '" y="' + (m - 18) + '" style="fill:var(--muted)">dim 1</text>';
    /* triangle of values */
    s += '<polygon points="' + V.map(function (v) { return px(v[0]) + ',' + py(v[1]); }).join(' ') + '" style="fill:rgb(var(--t-teal-rgb) / 0.10);stroke:var(--t-teal);stroke-dasharray:4 4" />';
    V.forEach(function (v, i) {
      s += '<circle cx="' + px(v[0]) + '" cy="' + py(v[1]) + '" r="7" style="fill:var(--t-teal)" />';
      var dx = i === 1 ? 10 : -10, anc = i === 1 ? 'start' : 'end';
      s += '<text x="' + (px(v[0]) + dx) + '" y="' + (py(v[1]) - 10) + '" text-anchor="' + anc + '" style="fill:var(--t-teal);font-weight:700">v_' + TOK[i] + '</text>';
    });
    if (showOut) {
      O.forEach(function (o, i) {
        s += '<line x1="' + px(V[i][0]) + '" y1="' + py(V[i][1]) + '" x2="' + px(o[0]) + '" y2="' + py(o[1]) + '" style="stroke:var(--t-green);stroke-width:1.5;stroke-dasharray:3 3" />';
        s += '<circle cx="' + px(o[0]) + '" cy="' + py(o[1]) + '" r="6" style="fill:var(--t-green)" />';
        var ox = [-12, 4, 6][i], oy = [-6, -12, 24][i], an2 = i === 0 ? 'end' : 'start';
        s += '<text x="' + (px(o[0]) + ox) + '" y="' + (py(o[1]) + oy) + '" text-anchor="' + an2 + '" style="fill:var(--t-green);font-weight:700">out_' + TOK[i] + '</text>';
      });
    }
    return s + '</svg>';
  }

  steps.push({
    chapter: 'Mix the values',
    title: 'Outputs are blends of the values',
    text: '<p>Each 2-number vector can be drawn as a point. The <span class="c-teal">teal</span> points are the three values; ' +
      'the <span class="c-green">green</span> points are the outputs. The dashed line joins each token\'s value to its output.</p>' +
      '<p>Every output lands <b>inside the triangle</b> formed by the values. That is guaranteed: the weights are positive and sum to 1, so ' +
      'each output is an average of the values — it can never go outside them.</p>' +
      '<p>The outputs have also moved <b>towards each other</b>: each token now carries some of the others\' information.</p>',
    deeper: '<p>This is also why stacking many layers of pure attention would blur everything into the same vector. The transformer block (lesson 7) ' +
      'adds the input back on (a residual connection) and passes each token through a feed-forward network, which keeps tokens distinct.</p>',
    scene: function (S) {
      return [
        title('Values (teal) and outputs (green) as points'),
        S.html({ key: 'plot', x: 40, y: 80, w: 440, h: 360, html: scatterSvg(true) }),
        S.matrix(cp(GV, { x: 560, y: 110 })),
        S.matrix(cp(GO, { x: 560, y: 290 })),
        note('The outputs sit closer together than the values do: attention has mixed the tokens.', 500, 800)
      ];
    }
  });

  steps.push({
    chapter: 'Mix the values',
    title: 'The cost: every token meets every token',
    text: '<p>With n tokens there are <b>n × n</b> scores. Our 3 tokens gave 9. That number grows with the <i>square</i> of the length.</p>' +
      '<div class="note scale">A real model does this per head and per layer. With a 128,000-token context, one score matrix has ' +
      '16.4 billion entries. That is why long contexts are expensive, and why tricks such as FlashAttention (compute the softmax in tiles without ever ' +
      'storing the full matrix) and the KV cache (lesson 9) matter so much.</div>' +
      '<p>The upside is that every token can reach every other token in a <b>single step</b>, however far apart they are — something older recurrent networks could not do.</p>',
    scene: function (S) {
      var rows = [[3, '9'], [1024, '1.0 million'], [8192, '67 million'], [128000, '16.4 billion']];
      var out = [title('Scores needed = n²')];
      rows.forEach(function (r, i) {
        var y = 140 + i * 95;
        out.push(S.box({ key: 'cn' + i, x: 260, y: y, anchor: 'center', w: 220, h: 60, text: 'n = ' + r[0].toLocaleString('en-US'), tone: i === 0 ? 'orange' : 'neutral', mono: true, bold: true, size: 16 }));
        out.push(S.box({ key: 'cv' + i, x: 690, y: y, anchor: 'center', w: 300, h: 60, text: r[1] + ' scores', tone: i === 0 ? 'orange' : 'purple', mono: true, bold: true, size: 16 }));
        out.push(S.arrow({ key: 'ca' + i, from: 'cn' + i, to: 'cv' + i, tone: 'muted', label: 'n × n' }));
      });
      return out;
    }
  });

  /* ---------------- chapter 6: formula and code ---------------- */
  steps.push({
    chapter: 'Formula & code',
    title: 'The whole thing in one line',
    text: '<p>Everything we just did, written the way the 2017 paper <i>Attention Is All You Need</i> writes it:</p>' +
      '<div class="formula">Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V</div>' +
      '<p>Read it inside-out: compare queries with keys (<code>QKᵀ</code>), shrink by <code>√d_k</code>, turn each row into weights (<code>softmax</code>), ' +
      'and use the weights to average the values (<code>· V</code>).</p>',
    scene: function (S) {
      var items = [
        ['fX', 'X', '3 × 4', 'accent'], ['fQ', 'Q, K, V', '3 × 2 each', 'accent'], ['fS', 'QKᵀ / √d_k', '3 × 3', 'orange'],
        ['fW', 'softmax', '3 × 3', 'green'], ['fO', '· V', '3 × 2', 'green']
      ];
      var out = [title('softmax( Q Kᵀ / √d_k ) V')];
      items.forEach(function (it, i) {
        out.push(S.box({ key: it[0], x: 110 + i * 195, y: 270, anchor: 'center', w: 150, h: 70, text: it[1], tone: it[3], bold: true, size: 16, mono: true, sub: it[2] }));
        if (i) out.push(S.arrow({ key: 'fa' + i, from: items[i - 1][0], to: it[0], tone: 'muted', flow: true }));
      });
      out.push(S.text({ key: 'fl1', x: 207, y: 190, anchor: 'center', text: '× W_Q, W_K, W_V', tone: 'purple', size: 13, bold: true }));
      out.push(note('Only W_Q, W_K and W_V are learned. Everything else — the dot products, the scaling, the softmax, the weighted sum — is fixed arithmetic.', 420, 760));
      return out;
    }
  });

  var NP = 'import numpy as np\n\n' +
    'X = np.array([[0.2, 0.2, 0.0, 0.4],    # the\n' +
    '              [1.0, 0.1, 0.9, 0.2],    # cat\n' +
    '              [0.1, 0.8, 0.2, 0.6]])   # sat\n' +
    'W_q = np.array([[1,0],[0,1],[1,0],[0,1]])\n' +
    'W_k = np.array([[0,1],[1,0],[1,0],[0,1]])\n' +
    'W_v = np.array([[1,0],[0,1],[.5,.5],[0,1]])\n\n' +
    'Q, K, V = X @ W_q, X @ W_k, X @ W_v       # (3, 2) each\n' +
    'd_k = Q.shape[-1]                         # 2\n' +
    'scores = Q @ K.T / np.sqrt(d_k)           # (3, 3)\n' +
    'e = np.exp(scores - scores.max(-1, keepdims=True))\n' +
    'weights = e / e.sum(-1, keepdims=True)    # rows sum to 1\n' +
    'out = weights @ V                         # (3, 2)\n' +
    'print(out.round(4))';

  steps.push({
    chapter: 'Formula & code',
    title: 'In NumPy: the projections',
    text: '<p>Here is the entire lesson as runnable NumPy. Lines 1–8 set up our toy X and weights; line 10 is the three projections.</p>' +
      '<p><code>@</code> is matrix multiplication. One line gives Q, K and V, each <code>(3, 2)</code>.</p>',
    scene: function (S) {
      return [
        title('self_attention.py'),
        S.code({ key: 'np', x: 40, y: 80, w: 600, h: 400, title: 'self_attention.py', lang: 'py', hl: [10], code: NP }),
        S.matrix(cp(GQ, { x: 700, y: 120, cell: 52, cellH: 32 })),
        S.matrix(cp(GK, { x: 700, y: 300, cell: 52, cellH: 32 }))
      ];
    }
  });

  steps.push({
    chapter: 'Formula & code',
    title: 'In NumPy: scores, softmax, output',
    text: '<p>Lines 12–15 are the formula. Two details worth noticing:</p>' +
      '<ul><li><code>K.T</code> is the transpose, and <code>/ np.sqrt(d_k)</code> is the scaling.</li>' +
      '<li>Line 13 subtracts each row\'s maximum before <code>exp</code>. This does not change the softmax result at all, but stops <code>exp</code> ' +
      'from overflowing to infinity on big scores. Every real implementation does it.</li></ul>' +
      '<p>Running it prints exactly the output matrix we built by hand.</p>',
    scene: function (S) {
      return [
        title('self_attention.py'),
        S.code({ key: 'np', x: 40, y: 80, w: 600, h: 400, title: 'self_attention.py', lang: 'py', hl: [12, 13, 14, 15, 16], code: NP }),
        S.matrix(cp(GW, { x: 670, y: 110, cell: 60, cellH: 34, label: 'weights' })),
        S.matrix(cp(GO, { x: 690, y: 330, cell: 64, cellH: 34, glow: true, label: 'print(out)' }))
      ];
    }
  });

  var PT = 'import torch\nimport torch.nn.functional as F\n\n' +
    'X = torch.tensor([[0.2, 0.2, 0.0, 0.4],\n' +
    '                  [1.0, 0.1, 0.9, 0.2],\n' +
    '                  [0.1, 0.8, 0.2, 0.6]])\n' +
    'W_q = torch.tensor([[1.,0],[0,1],[1,0],[0,1]])\n' +
    'W_k = torch.tensor([[0.,1],[1,0],[1,0],[0,1]])\n' +
    'W_v = torch.tensor([[1.,0],[0,1],[.5,.5],[0,1]])\n\n' +
    'Q, K, V = X @ W_q, X @ W_k, X @ W_v\n' +
    'out = F.scaled_dot_product_attention(Q, K, V)\n' +
    'print(out)   # same 3 x 2 numbers as NumPy';

  steps.push({
    chapter: 'Formula & code',
    title: 'In PyTorch: one function call',
    text: '<p>PyTorch ships the whole formula as <code>F.scaled_dot_product_attention</code> (line 12). It does the <code>QKᵀ / √d_k</code>, the softmax ' +
      'and the <code>· V</code> for you, and on a GPU it uses fused kernels like FlashAttention.</p>' +
      '<p>In a real model the three weight matrices are <code>nn.Linear(d_model, d_k)</code> layers and the tensors have extra batch and head dimensions: ' +
      '<code>(batch, heads, tokens, d_k)</code>.</p>' +
      '<div class="note scale">GPT-2 small: d_model = 768, 12 heads with d_k = 64 each, 12 layers. Llama 3 8B: d_model = 4,096, 32 heads of d_k = 128, 32 layers.</div>',
    scene: function (S) {
      return [
        title('PyTorch'),
        S.code({ key: 'np', x: 40, y: 80, w: 600, h: 360, title: 'attention_torch.py', lang: 'py', hl: [12], code: PT }),
        S.matrix(cp(GO, { x: 690, y: 200, cell: 64, cellH: 34, label: 'out' })),
        note('Same inputs, same arithmetic, same six numbers.', 470, 600)
      ];
    }
  });

  steps.push({
    chapter: 'Formula & code',
    title: 'One thing is wrong for a language model',
    text: '<p>Look at the first row of the weights: <i>the</i> takes 40% of its information from <i>cat</i> and 32% from <i>sat</i> — words that come <b>after</b> it.</p>' +
      '<p>For understanding a finished sentence that is fine. But an LLM is trained to <b>predict the next word</b>; if "the" could see "cat", predicting "cat" would be cheating.</p>' +
      '<p>The fix is a <span class="term">causal mask</span>: set the <span class="c-red">future scores</span> to −∞ before softmax, so their weights become 0. ' +
      'The right-hand matrix shows the result. That, and running several heads side by side, is the next lesson: <b>Multi-Head & Causal Attention</b>.</p>',
    scene: function (S) {
      var future = { cells: [[0, 1], [0, 2], [1, 2]], tone: 'red' };
      return [
        title('Looking at the future'),
        S.matrix(cp(GW, { x: 40, y: 200, hl: future, label: 'what we computed' })),
        S.arrow({ key: 'aCm', from: 'W@right', to: 'CW@left', tone: 'red', label: 'mask future,\nre-softmax', gap: 12 }),
        S.matrix(cp(GW, { key: 'CW', x: 620, y: 200, data: CAUSAL, heat: true, hl: { cells: future.cells, tone: 'red' }, label: 'with a causal mask' })),
        note('Red cells = a token attending to a later token. After masking, "the" can only look at itself (1.000), and "cat" splits ' + f(CAUSAL[1][0], 3) + ' / ' + f(CAUSAL[1][1], 3) + ' between "the" and itself.', 450, 820)
      ];
    }
  });

  LV.create({
    glossary: gloss,
    steps: steps,
    summary: [
      'Self-attention lets every token build a new, <b>context-aware</b> vector by taking a weighted average of every token\'s value — including its own.',
      'Three learned matrices project the same input X into <b>queries</b> (what I look for), <b>keys</b> (what I offer) and <b>values</b> (what I hand over): <code>(3, 4) · (4, 2) → (3, 2)</code>.',
      '<code>Q · Kᵀ</code> gives an <code>(n, n)</code> grid of scores: row = the token asking, column = the token looked at. It is not symmetric.',
      'Scores are divided by <b>√d_k</b> so that softmax does not saturate when d_k is large, then softmax runs <b>along each row</b> so each row of weights sums to 1.',
      '<code>weights · V</code> mixes the values; each output lies inside the range of the values. Formula: <code>softmax(QKᵀ / √d_k) V</code>.',
      'The score grid has n² entries, which is why long contexts are expensive — and without a causal mask, tokens can see the future.'
    ],
    quiz: [
      {
        q: 'X is (3, 4) and W_Q is (4, 2). What is the shape of Q · Kᵀ?',
        options: ['(3, 2)', '(2, 2)', '(3, 3)', '(4, 4)'],
        answer: 2,
        why: 'Q and K are both (3, 2). Kᵀ is (2, 3), so (3, 2) · (2, 3) → (3, 3): one score for every pair of tokens. The d_k dimension disappears inside the dot products.'
      },
      {
        q: 'score[cat][sat] = 2.11 but score[sat][cat] = 1.98. Why are they different?',
        options: ['Rounding error', 'The first uses q_cat · k_sat, the second q_sat · k_cat — different vectors', 'Softmax was applied to one of them', 'The positional encoding is different'],
        answer: 1,
        why: 'Queries and keys come from different weight matrices, so q_cat ≠ k_cat. A score pairs one token\'s query with another\'s key, and swapping the roles uses different vectors.'
      },
      {
        q: 'What would most likely happen if you removed the division by √d_k in a model with d_k = 128?',
        options: ['Nothing — it is a cosmetic constant', 'Scores would be roughly 11× larger, softmax would become nearly one-hot, and gradients would shrink towards zero', 'The weights would no longer sum to 1', 'The output shape would change'],
        answer: 1,
        why: 'Dot products of length-128 vectors have a spread around √128 ≈ 11. Large inputs push softmax into all-or-nothing, where its gradient is tiny. The weights still sum to 1 and shapes are unchanged — training just gets much harder.'
      },
      {
        q: 'Which statement about the attention weights matrix is true?',
        options: ['Every column sums to 1', 'Every row sums to 1', 'Both rows and columns sum to 1', 'The diagonal is always the largest entry'],
        answer: 1,
        why: 'Softmax is applied along each row (axis = -1): each token spends a budget of 1 across the tokens it looks at. Columns have no such constraint — the "cat" column sums to about 1.34 here.'
      },
      {
        q: 'Which parts of self-attention are learned during training?',
        options: ['The softmax function', 'The √d_k constant', 'W_Q, W_K and W_V', 'The attention weights matrix directly'],
        answer: 2,
        why: 'Only the projection matrices are parameters. The attention weights are recomputed from scratch for every input from Q and K, which is exactly why the same model can attend differently in different sentences.'
      }
    ]
  });
})();
