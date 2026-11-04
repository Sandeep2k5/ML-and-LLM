/* Multi-Head & Causal Attention.
   Continues lesson 05 with the shared toy numbers ("the cat sat", d_model = 4, d_k = 2).
   Head 1 is exactly lesson 05's head. Head 2 has its own invented weights.
   Every derived number is computed below from the inputs, so nothing can drift. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the numbers                                                         */
  /* ------------------------------------------------------------------ */
  function mm(A, B) {
    return A.map(function (r) {
      return B[0].map(function (_, j) {
        return r.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0);
      });
    });
  }
  function T(A) { return A[0].map(function (_, j) { return A.map(function (r) { return r[j]; }); }); }
  function softmax(r) {
    var m = Math.max.apply(null, r);
    var e = r.map(function (v) { return Math.exp(v - m); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }
  function rnd(v, d) { var p = Math.pow(10, d); return Math.round(v * p) / p; }
  function f2(v) { return isFinite(v) ? v.toFixed(2) : (v > 0 ? '∞' : '-∞'); }
  function catCols(a, b) { return a.map(function (r, i) { return r.concat(b[i]); }); }

  var TOK = ['the', 'cat', 'sat'];
  var X = [[0.2, 0.2, 0.0, 0.4], [1.0, 0.1, 0.9, 0.2], [0.1, 0.8, 0.2, 0.6]];
  var SQ = Math.SQRT2;

  var W1 = {
    q: [[1, 0], [0, 1], [1, 0], [0, 1]],
    k: [[0, 1], [1, 0], [1, 0], [0, 1]],
    v: [[1, 0], [0, 1], [0.5, 0.5], [0, 1]]
  };
  var W2 = {
    q: [[0, 1], [1, 0], [0, 1], [1, 0]],
    k: [[0, 1], [1, 0], [0, 1], [1, 0.5]],
    v: [[0, 1], [1, 0], [0, 0], [1, 1]]
  };
  var WO = [[1, 0, 0.5, 0], [0, 1, 0, 0.5], [0.5, 0, 1, 0], [0, 0.5, 0, 1]];
  var MASK = [[0, -Infinity, -Infinity], [0, 0, -Infinity], [0, 0, 0]];

  function head(W) {
    var Q = mm(X, W.q), K = mm(X, W.k), V = mm(X, W.v);
    var S = mm(Q, T(K)).map(function (r) { return r.map(function (v) { return v / SQ; }); });
    var A = S.map(softmax);
    var Sm = S.map(function (r, i) { return r.map(function (v, j) { return j > i ? -Infinity : v; }); });
    var Am = Sm.map(softmax);
    return { Q: Q, K: K, V: V, R: mm(Q, T(K)), S: S, A: A, O: mm(A, V), Sm: Sm, Am: Am, Om: mm(Am, V) };
  }
  var H1 = head(W1), H2 = head(W2);
  var WQ = catCols(W1.q, W2.q);              /* 4 x 4: both heads' Wq side by side */
  var QF = mm(X, WQ);                        /* 3 x 4 */
  var CC = catCols(H1.O, H2.O);              /* 3 x 4 concat */
  var MH = mm(CC, WO);                       /* 3 x 4 */
  var CCm = catCols(H1.Om, H2.Om);
  var MHm = mm(CCm, WO);

  /* ------------------------------------------------------------------ */
  /* drawing helpers                                                     */
  /* ------------------------------------------------------------------ */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return LV.S.text({ key: 'n', x: 500, y: y || 470, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function ext(base, o) {
    var s = {}, k;
    for (k in base) s[k] = base[k];
    if (o) for (k in o) s[k] = o[k];
    return s;
  }
  /* a matrix with the lesson's defaults */
  function M(key, data, x, y, o) {
    return LV.S.matrix(ext({ key: key, data: data, x: x, y: y, cell: 50, cellH: 32, digits: 2, showShape: true }, o));
  }
  function tokRows(o) { return ext({ rowLabels: TOK }, o); }
  function attn(o) { return ext({ rowLabels: TOK, colLabels: TOK, heat: true }, o); }
  function op(key, x, y, t) {
    return LV.S.text({ key: key, x: x, y: y, anchor: 'center', text: t, size: 26, bold: true, tone: 'muted' });
  }
  function work(text, o) {
    return LV.S.box(ext({ key: 'work', x: 500, y: 452, anchor: 'top', w: 720, h: 50, text: text, tone: 'orange', mono: true, size: 14, bold: true, label: 'worked out' }, o));
  }
  function upper() { return [[0, 1], [0, 2], [1, 2]]; }
  function lower() { return [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]]; }

  /* ------------------------------------------------------------------ */
  /* the lesson                                                          */
  /* ------------------------------------------------------------------ */
  LV.create({
    glossary: {
      'attention head': 'One complete copy of the attention calculation (its own Wq, Wk and Wv), producing its own attention pattern and its own output.',
      'multi-head attention': 'Running several attention heads side by side on the same input, then concatenating their outputs and mixing them with one more matrix, W_O.',
      'd_model': 'The width of every token vector flowing through the model. 4 in our toy, 768 in GPT-2 small, 4096 in Llama-3-8B.',
      'd_k': 'The width of one head\'s queries, keys and values. Usually d_model divided by the number of heads.',
      'attention pattern': 'The square matrix of attention weights (after softmax). Row i says how much token i takes from each token.',
      'concatenate': 'Glue matrices together side by side. Two (3 × 2) matrices concatenated along their columns give one (3 × 4).',
      'output projection': 'W_O, a learned (d_model × d_model) matrix applied after concatenating the heads. It mixes what the heads found.',
      'subspace': 'A slice of the feature dimensions. Each head projects the 4-number token vector down to its own 2 numbers and works only there.',
      'causal mask': 'A triangular matrix added to the attention scores that blocks every token from attending to tokens that come after it.',
      'autoregressive': 'Generating one token at a time, each one conditioned only on the tokens before it.',
      'teacher forcing': 'Training on a whole known sentence at once: every position predicts its next token in parallel, from the true previous tokens.',
      'logit': 'A raw, unnormalised score. Softmax turns a row of them into probabilities.',
      'softmax': 'Exponentiate every number, then divide by the total. The results are positive and sum to 1.'
    },

    steps: [
      /* ============ chapter 1: one head is not enough ============ */
      {
        chapter: 'One head is not enough',
        title: 'Where lesson 05 left off',
        text: '<p>This is the whole of lesson 05 squeezed into one picture. On the left is <span class="c-accent">X</span>, the three tokens ' +
          '<code>the cat sat</code> as 4-number vectors: <code>(3, 4)</code>.</p>' +
          '<p>One <span class="term">attention head</span> turned it into <span class="c-green">O₁</span>, shape <code>(3, 2)</code>: for each token, a new vector that blends in information from the other tokens.</p>' +
          '<p>In this lesson we ask two questions. Why do real models run <b>many</b> heads at once? And why must a language model stop each token from looking at the words that come <b>after</b> it?</p>',
        scene: function (S) {
          return [
            title('One attention head: (3 × 4) in, (3 × 2) out'),
            M('X', X, 40, 200, tokRows({ tone: 'accent', label: 'X  (tokens + positions)' })),
            S.box({ key: 'h1', x: 400, y: 236, w: 200, h: 76, text: 'head 1\nsoftmax(QKᵀ/√2)·V', tone: 'purple', bold: true, size: 14 }),
            M('O1', H1.O, 690, 200, tokRows({ tone: 'green', label: 'O₁  (head 1 output)' })),
            S.arrow({ key: 'aX1', from: 'X@right', to: 'h1@left', tone: 'muted' }),
            S.arrow({ key: 'a1O', from: 'h1@right', to: 'O1@left', tone: 'green', flow: true }),
            note('These are the exact numbers from lesson 05. Same X, same Wq, Wk, Wv, same outputs.', 450)
          ];
        }
      },
      {
        chapter: 'One head is not enough',
        title: 'A head produces one pattern',
        text: '<p>Inside the head, the important object is the <span class="term">attention pattern</span> <span class="c-green">A₁</span>: the softmax of the scores, shape <code>(3, 3)</code>. ' +
          'Row <i>i</i> says how much token <i>i</i> takes from each token. Darker cell = more weight.</p>' +
          '<p>Head 1 has one strong habit: every row puts the most weight on <b>cat</b> (0.40, 0.45, 0.48).</p>' +
          '<p>Then <code>O₁ = A₁ · V₁</code>. Each output row is <b>one</b> weighted average of the value vectors.</p>',
        scene: function (S) {
          return [
            title('One head = one attention pattern'),
            M('X', X, 40, 120, tokRows({ tone: 'accent', label: 'X  (tokens + positions)', dim: true })),
            S.box({ key: 'h1', x: 400, y: 156, w: 200, h: 76, text: 'head 1\nsoftmax(QKᵀ/√2)·V', tone: 'purple', bold: true, size: 14, dim: true }),
            M('O1', H1.O, 690, 120, tokRows({ tone: 'green', label: 'O₁  (head 1 output)' })),
            S.arrow({ key: 'aX1', from: 'X@right', to: 'h1@left', tone: 'muted' }),
            S.arrow({ key: 'a1O', from: 'h1@right', to: 'O1@left', tone: 'green', flow: true }),
            M('A1', H1.A, 384, 300, attn({ tone: 'green', label: 'A₁  attention weights', hl: { cols: [1], tone: 'orange' } })),
            S.arrow({ key: 'aA1', from: 'h1@bottom', to: 'A1@top', tone: 'muted', dashed: true, gap: 26 }),
            note('Column "cat" is highlighted: it is the biggest number in every row.', 530)
          ];
        }
      },
      {
        chapter: 'One head is not enough',
        title: 'One average cannot do two jobs',
        text: '<p>Look at the <span class="c-orange">sat</span> row. To understand a verb, a model wants several different things at once: ' +
          '<i>who</i> did it (the subject, <b>cat</b>), and <i>what kind of word</i> it is itself (look at <b>sat</b>), and later perhaps <i>where</i> (the object, <b>mat</b>).</p>' +
          '<p>A single head has only one row of weights for <span class="c-orange">sat</span>. Whatever it puts on <b>cat</b> it cannot also put on <b>sat</b> — the weights must sum to 1. ' +
          'It is forced into one compromise blend.</p>' +
          '<div class="note analogy">One head is like reading a sentence with a single highlighter: you can mark the subject, or the verb, but every mark you make is the same colour and comes out of the same budget. ' +
          'Multi-head attention hands you several highlighters and lets each one mark something different.</div>',
        scene: function (S) {
          return [
            title('The "sat" row has to choose', 'orange'),
            M('A1', H1.A, 70, 170, attn({ tone: 'green', label: 'A₁  attention weights', hl: { rows: [2], tone: 'orange' }, focus: true })),
            S.bars({ key: 'b', x: 370, y: 170, w: 240, h: 170, values: H1.A[2], labels: TOK, max: 1, tone: 'green', hl: 1, digits: 2, label: 'sat → (sums to 1)' }),
            S.box({ key: 'j1', x: 680, y: 170, w: 270, h: 54, text: 'job 1: who sat?  → cat', tone: 'orange', size: 14, bold: true }),
            S.box({ key: 'j2', x: 680, y: 245, w: 270, h: 54, text: 'job 2: what am I?  → sat', tone: 'orange', size: 14, bold: true }),
            S.box({ key: 'j3', x: 680, y: 320, w: 270, h: 54, text: 'job 3: where?  → (later) mat', tone: 'muted', size: 14 }),
            note('One row of weights, one budget of 1.0. A single head blends all of these jobs into one average.', 450)
          ];
        }
      },
      {
        chapter: 'One head is not enough',
        title: 'The fix: several heads in parallel',
        text: '<p>The fix is almost embarrassingly simple: <b>run attention several times side by side</b>, each copy with its own learned ' +
          '<span class="c-purple">Wq, Wk, Wv</span>. That is <span class="term">multi-head attention</span>.</p>' +
          '<p>Every head reads the same <span class="c-accent">X</span>, computes its own pattern and its own output. Then the outputs are glued together ' +
          'and passed through one last matrix, <span class="c-purple">W_O</span>.</p>' +
          '<p>Our toy uses <b>2 heads</b>. The rest of the lesson computes every number of this diagram.</p>',
        scene: function (S) {
          return [
            title('Multi-head attention: 2 heads side by side'),
            M('X', X, 30, 220, tokRows({ tone: 'accent', label: 'X  (3 × 4)', showShape: false })),
            S.box({ key: 'h1', x: 350, y: 150, w: 150, h: 64, text: 'head 1', tone: 'pink', bold: true, size: 15 }),
            S.box({ key: 'h2', x: 350, y: 370, w: 150, h: 64, text: 'head 2', tone: 'teal', bold: true, size: 15 }),
            M('O1', H1.O, 540, 125, { tone: 'pink', label: 'O₁ (3 × 2)', showShape: false, cell: 44 }),
            M('O2', H2.O, 540, 345, { tone: 'teal', label: 'O₂ (3 × 2)', showShape: false, cell: 44 }),
            S.box({ key: 'cw', x: 700, y: 260, w: 110, h: 64, text: 'concat\n· W_O', tone: 'purple', bold: true, size: 14 }),
            S.box({ key: 'out', x: 850, y: 260, w: 120, h: 64, text: 'output\n(3 × 4)', tone: 'green', bold: true, size: 14 }),
            S.arrow({ key: 'aX1', from: 'X@right', to: 'h1@left', tone: 'muted' }),
            S.arrow({ key: 'aX2', from: 'X@right', to: 'h2@left', tone: 'muted' }),
            S.arrow({ key: 'a1O', from: 'h1@right', to: 'O1@left', tone: 'pink', flow: true }),
            S.arrow({ key: 'a2O', from: 'h2@right', to: 'O2@left', tone: 'teal', flow: true }),
            S.arrow({ key: 'aO1c', from: 'O1@right', to: 'cw@left', tone: 'muted' }),
            S.arrow({ key: 'aO2c', from: 'O2@right', to: 'cw@left', tone: 'muted' }),
            S.arrow({ key: 'aco', from: 'cw@right', to: 'out@left', tone: 'green' }),
            note('From here on, pink = head 1 and teal = head 2.', 530)
          ];
        }
      },

      /* ============ chapter 2: splitting d_model into heads ============ */
      {
        chapter: 'Splitting into heads',
        title: 'How wide is each head?',
        text: '<p>Our <span class="term">d_model</span> is 4. With <b>h = 2</b> heads, each head gets ' +
          '<span class="term">d_k</span> = d_model / h = 4 / 2 = <b>2</b> dimensions — exactly the <code>d_k = 2</code> from lesson 05.</p>' +
          '<p>So each head has its own <span class="c-purple">Wq</span> of shape <code>(4, 2)</code>. Put the two side by side and you get one ' +
          '<code>(4, 4)</code> matrix: columns 0–1 belong to <span class="c-pink">head 1</span>, columns 2–3 to <span class="c-teal">head 2</span>.</p>' +
          '<div class="formula">d_k = d_model / h</div>',
        scene: function (S) {
          return [
            title('Two (4 × 2) query matrices = one (4 × 4)'),
            M('Wq1', W1.q, 90, 160, { tone: 'pink', label: 'Wq₁  (head 1)', digits: 1 }),
            M('Wq2', W2.q, 300, 160, { tone: 'teal', label: 'Wq₂  (head 2)', digits: 1 }),
            op('opA', 250, 255, '|'),
            op('opB', 485, 255, '='),
            M('WQ', WQ, 560, 160, { tone: 'purple', label: 'Wq = [ Wq₁ | Wq₂ ]', digits: 1, colLabels: ['h1', 'h1', 'h2', 'h2'], hl: [{ cols: [0, 1], tone: 'pink' }, { cols: [2, 3], tone: 'teal' }] }),
            note('The total width stays d_model = 4. Two heads of 2, not two heads of 4.', 440)
          ];
        }
      },
      {
        chapter: 'Splitting into heads',
        title: 'One multiply makes every head\'s queries',
        text: '<p>Now multiply: <code>X · Wq</code> is <code>(3, 4) · (4, 4) → (3, 4)</code>.</p>' +
          '<p>Because the columns of Wq were grouped by head, the columns of the result are too: columns 0–1 are <span class="c-pink">Q₁</span> ' +
          '(<code>[0.20, 0.60]</code> for "the", the same as lesson 05), columns 2–3 are <span class="c-teal">Q₂</span>.</p>' +
          '<p>This is how real code does it: <b>one big matrix multiply</b> for all heads, which GPUs love, instead of h small ones.</p>',
        code: 'Q = X @ Wq              # (3, 4) @ (4, 4) -> (3, 4)\nQ1, Q2 = Q[:, :2], Q[:, 2:]   # split the columns per head',
        scene: function (S) {
          return [
            title('X · Wq  →  every head\'s queries at once'),
            M('X', X, 20, 170, tokRows({ tone: 'accent', label: 'X' })),
            op('opA', 316, 250, '·'),
            M('WQ', WQ, 336, 150, { tone: 'purple', label: 'Wq', digits: 1, colLabels: ['h1', 'h1', 'h2', 'h2'], hl: [{ cols: [0, 1], tone: 'pink' }, { cols: [2, 3], tone: 'teal' }] }),
            op('opB', 574, 250, '='),
            M('QF', QF, 594, 170, tokRows({ label: 'Q = X · Wq', hl: [{ cols: [0, 1], tone: 'pink' }, { cols: [2, 3], tone: 'teal' }] })),
            note('Row "the", column 2: 0.2×0 + 0.2×1 + 0.0×0 + 0.4×1 = 0.60 — the first query number of head 2.', 450)
          ];
        }
      },
      {
        chapter: 'Splitting into heads',
        title: 'Cut the columns into heads',
        text: '<p>Slice the <code>(3, 4)</code> query matrix down the middle and you have two <code>(3, 2)</code> query matrices, one per head. ' +
          'Keys and values are split the same way.</p>' +
          '<div class="note warn">Heads split the <b>feature</b> dimension, not the tokens. Both heads see <b>all three tokens</b>. ' +
          'What differs is which 2-number view of each token they work with: each head lives in its own <span class="term">subspace</span>.</div>' +
          '<p>From here on, each head runs lesson 05\'s recipe on its own, completely independently.</p>',
        scene: function (S) {
          return [
            title('Split the columns, not the tokens'),
            M('X', X, 20, 170, tokRows({ tone: 'accent', label: 'X', dim: true })),
            op('opA', 316, 250, '·'),
            M('WQ', WQ, 336, 150, { tone: 'purple', label: 'Wq', digits: 1, colLabels: ['h1', 'h1', 'h2', 'h2'], dim: true, hl: [{ cols: [0, 1], tone: 'pink' }, { cols: [2, 3], tone: 'teal' }] }),
            op('opB', 574, 250, '='),
            M('Q1', H1.Q, 594, 110, tokRows({ tone: 'pink', label: 'Q₁ = Q[:, 0:2]' })),
            M('Q2', H2.Q, 594, 310, tokRows({ tone: 'teal', label: 'Q₂ = Q[:, 2:4]' })),
            S.text({ key: 'side', x: 820, y: 250, anchor: 'left', w: 150, cls: 'wrap neutraltext', size: 13.5, text: 'Both heads still have a row for the, cat and sat.' })
          ];
        }
      },
      {
        chapter: 'Splitting into heads',
        title: 'Head 1 is lesson 05, unchanged',
        text: '<p>Head 1\'s three projections are exactly lesson 05\'s: <code>(3, 4) · (4, 2) → (3, 2)</code> each.</p>' +
          '<p>Its scores gave the pattern <span class="c-pink">A₁</span> we saw at the start, and its output is <span class="c-pink">O₁</span>. ' +
          'Nothing about head 1 changes because head 2 exists — they never talk to each other until the very end.</p>' +
          '<p>So the only new work is head 2. That is the next chapter.</p>',
        scene: function (S) {
          return [
            title('Head 1: Q₁, K₁, V₁ (from lesson 05)', 'pink'),
            M('Q1', H1.Q, 40, 150, tokRows({ tone: 'pink', label: 'Q₁ = X · Wq₁' })),
            M('K1', H1.K, 300, 150, tokRows({ tone: 'pink', label: 'K₁ = X · Wk₁' })),
            M('V1', H1.V, 560, 150, tokRows({ tone: 'pink', label: 'V₁ = X · Wv₁' })),
            M('A1', H1.A, 40, 340, attn({ tone: 'pink', label: 'A₁ = softmax(Q₁K₁ᵀ/√2)' })),
            M('O1', H1.O, 560, 350, tokRows({ tone: 'pink', label: 'O₁ = A₁ · V₁' })),
            S.arrow({ key: 'aAO', from: 'A1@right', to: 'O1@left', tone: 'pink', flow: true }),
            S.text({ key: 'side', x: 830, y: 160, anchor: 'tl', w: 140, cls: 'wrap neutraltext', size: 13, text: 'All shapes: (3 × 2) for Q, K, V and O; (3 × 3) for the pattern.' })
          ];
        }
      },

      /* ============ chapter 3: head 2 by the numbers ============ */
      {
        chapter: 'Head 2, every number',
        title: 'Head 2 has its own weights',
        text: '<p>Head 2 gets three fresh <code>(4, 2)</code> matrices: <span class="c-teal">Wq₂, Wk₂, Wv₂</span>. ' +
          'In a real model these are learned by gradient descent; here they are toy values chosen so head 2 learns a <i>different</i> habit from head 1.</p>' +
          '<p>Training starts every head from different random numbers, so each one drifts toward a different job. Nothing forces them to differ — it just tends to happen, because duplicating a head wastes capacity and the loss rewards variety.</p>',
        scene: function (S) {
          return [
            title('Head 2\'s learned weights (4 × 2 each)', 'teal'),
            M('Wq2', W2.q, 150, 170, { tone: 'teal', label: 'Wq₂', digits: 1 }),
            M('Wk2', W2.k, 440, 170, { tone: 'teal', label: 'Wk₂', digits: 1 }),
            M('Wv2', W2.v, 730, 170, { tone: 'teal', label: 'Wv₂', digits: 1 }),
            note('Same shapes as head 1\'s weights, different numbers. Different numbers → a different attention pattern.', 430)
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Head 2\'s queries: Q₂ = X · Wq₂',
        text: '<p><code>(3, 4) · (4, 2) → (3, 2)</code>. Each token\'s 4-number vector is projected down to 2 numbers in head 2\'s own subspace.</p>' +
          '<p>Row "the", column 0 uses row 0 of <span class="c-accent">X</span> and column 0 of <span class="c-teal">Wq₂</span> — the dot product from lesson 1.</p>' +
          '<p>These are the same numbers as columns 2–3 of the big Q from the previous chapter. Same thing, computed per head.</p>',
        scene: function (S) {
          return [
            title('Q₂ = X · Wq₂', 'teal'),
            M('X', X, 30, 170, tokRows({ tone: 'accent', label: 'X', hl: { rows: [0], tone: 'orange' }, focus: true })),
            op('opA', 340, 250, '·'),
            M('Wq2', W2.q, 370, 150, { tone: 'teal', label: 'Wq₂', digits: 1, hl: { cols: [0], tone: 'orange' }, focus: true }),
            op('opB', 530, 250, '='),
            M('Q2', H2.Q, 570, 170, tokRows({ tone: 'teal', label: 'Q₂', hl: { cells: [[0, 0]], tone: 'orange' } })),
            work('0.2×0 + 0.2×1 + 0.0×0 + 0.4×1  =  ' + f2(H2.Q[0][0]))
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Keys and values the same way',
        text: '<p><span class="c-teal">K₂ = X · Wk₂</span> and <span class="c-teal">V₂ = X · Wv₂</span>, both <code>(3, 4) · (4, 2) → (3, 2)</code>.</p>' +
          '<p>Notice that Q₂ and K₂ come out similar here — head 2\'s query and key matrices point in similar directions. ' +
          'That means a token\'s query will match its <b>own</b> key well. Remember that; it decides head 2\'s habit.</p>',
        scene: function (S) {
          return [
            title('Q₂, K₂ and V₂  (3 × 2 each)', 'teal'),
            M('Q2', H2.Q, 70, 170, tokRows({ tone: 'teal', label: 'Q₂ = X · Wq₂' })),
            M('K2', H2.K, 380, 170, tokRows({ tone: 'teal', label: 'K₂ = X · Wk₂' })),
            M('V2', H2.V, 690, 170, tokRows({ tone: 'teal', label: 'V₂ = X · Wv₂' })),
            work('K₂ row cat:  1.0×0 + 0.1×1 + 0.9×0 + 0.2×1 = ' + f2(H2.K[1][0]) + '     1.0×1 + 0.1×0 + 0.9×1 + 0.2×0.5 = ' + f2(H2.K[1][1]), { w: 860, size: 13 })
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Scores: Q₂ · K₂ᵀ / √2',
        text: '<p>Each query is dotted with each key: <code>(3, 2) · (2, 3) → (3, 3)</code>, then divided by <code>√d_k = √2 ≈ 1.414</code> exactly as in lesson 05.</p>' +
          '<p>The highlighted cell is "cat looks at cat": <code>0.3×0.3 + 1.9×2.0 = 3.89</code>, and <code>3.89 / 1.414 = 2.75</code> — by far the largest score in its row.</p>' +
          '<p>Each score is a <span class="term">logit</span>: not yet a probability, just "how well does this query match this key".</p>',
        scene: function (S) {
          return [
            title('S₂ = Q₂ · K₂ᵀ / √2', 'teal'),
            M('Q2', H2.Q, 30, 170, tokRows({ tone: 'teal', label: 'Q₂  (3 × 2)', showShape: false, hl: { rows: [1], tone: 'orange' } })),
            op('opA', 220, 238, '·'),
            M('K2T', T(H2.K), 250, 180, { tone: 'teal', label: 'K₂ᵀ  (2 × 3)', showShape: false, colLabels: TOK, hl: { cols: [1], tone: 'orange' } }),
            op('opB', 450, 238, '='),
            M('S2', H2.S, 490, 160, attn({ tone: 'neutral', label: 'S₂  scores (3 × 3)', hl: { cells: [[1, 1]], tone: 'orange' } })),
            S.text({ key: 'side', x: 760, y: 200, anchor: 'tl', w: 210, cls: 'wrap neutraltext', size: 13, text: 'Rows = whose query.\nColumns = whose key.' }),
            work('(0.3×0.3 + 1.9×2.0) / √2  =  3.89 / 1.414  =  ' + f2(H2.S[1][1]))
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Softmax each row',
        text: '<p><span class="term">softmax</span> each row of scores independently, so every row of <span class="c-teal">A₂</span> is positive and sums to 1. Shape stays <code>(3, 3)</code>.</p>' +
          '<p>Row "cat": scores <code>[0.66, 2.75, 1.10]</code> become weights <code>[' + H2.A[1].map(f2).join(', ') + ']</code>. ' +
          'The big score 2.75 grabs 76% of the attention, because softmax exaggerates gaps (lesson 4).</p>',
        code: 'A2 = np.exp(S2) / np.exp(S2).sum(axis=-1, keepdims=True)   # row-wise softmax',
        scene: function (S) {
          return [
            title('A₂ = softmax(S₂) row by row', 'teal'),
            M('S2', H2.S, 30, 160, attn({ tone: 'neutral', label: 'S₂  scores', hl: { rows: [1], tone: 'orange' } })),
            S.arrow({ key: 'aSA', from: 'S2@right', to: 'A2@left', tone: 'orange', label: 'softmax', labelDy: -12 }),
            M('A2', H2.A, 380, 160, attn({ tone: 'teal', label: 'A₂  attention weights', hl: { rows: [1], tone: 'orange' } })),
            S.bars({ key: 'b', x: 700, y: 140, w: 250, h: 190, values: H2.A[1], labels: TOK, max: 1, tone: 'teal', hl: 1, digits: 2, label: 'cat → (sums to 1)' }),
            note('Each row is its own little probability distribution over the three tokens.', 450)
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Two heads, two different habits',
        text: '<p>Put the two patterns side by side. <span class="c-pink">Head 1</span>: every token leans toward <b>cat</b> (the column is dark). ' +
          '<span class="c-teal">Head 2</span>: every token leans toward <b>itself</b> (the diagonal is dark: cat 0.76, sat 0.53).</p>' +
          '<p>This is the payoff. The <span class="c-orange">sat</span> row now has two independent budgets: head 1 spends 48% on cat (job 1, "who sat?"), ' +
          'head 2 spends 53% on sat itself (job 2, "what am I?"). Neither had to compromise.</p>',
        scene: function (S) {
          return [
            title('Same tokens, two attention patterns'),
            M('A1', H1.A, 80, 150, attn({ tone: 'pink', label: 'head 1: look at "cat"', hl: [{ cols: [1], tone: 'pink' }, { rows: [2], tone: 'orange' }] })),
            M('A2', H2.A, 560, 150, attn({ tone: 'teal', label: 'head 2: look at yourself', hl: [{ cells: [[0, 0], [1, 1]], tone: 'teal' }, { rows: [2], tone: 'orange' }] })),
            S.text({ key: 'vs', x: 500, y: 255, anchor: 'center', text: 'vs', size: 22, bold: true, tone: 'muted' }),
            note('Real heads learn habits like "look at the previous token", "look at the subject of this verb", or "look at the matching bracket". Nobody programs them — they emerge in training.', 440)
          ];
        }
      },
      {
        chapter: 'Head 2, every number',
        title: 'Head 2\'s output: O₂ = A₂ · V₂',
        text: '<p>Last step inside head 2: weight the value vectors. <code>(3, 3) · (3, 2) → (3, 2)</code>.</p>' +
          '<p>Row "sat" = <code>0.23 × V₂[the] + 0.24 × V₂[cat] + 0.53 × V₂[sat]</code>, worked out below for the first column.</p>' +
          '<p>Head 2 is done. Its output <span class="c-teal">O₂</span> has the same shape as head 1\'s <span class="c-pink">O₁</span>.</p>',
        scene: function (S) {
          var a = H2.A[2], v = H2.V;
          return [
            title('O₂ = A₂ · V₂', 'teal'),
            M('A2', H2.A, 20, 170, attn({ tone: 'teal', label: 'A₂', hl: { rows: [2], tone: 'orange' }, focus: true })),
            op('opA', 290, 260, '·'),
            M('V2', H2.V, 320, 170, tokRows({ tone: 'teal', label: 'V₂', hl: { cols: [0], tone: 'orange' }, focus: true })),
            op('opB', 530, 260, '='),
            M('O2', H2.O, 570, 170, tokRows({ tone: 'teal', label: 'O₂  (head 2 output)', hl: { cells: [[2, 0]], tone: 'orange' } })),
            work(f2(a[0]) + '×' + v[0][0].toFixed(1) + ' + ' + f2(a[1]) + '×' + v[1][0].toFixed(1) + ' + ' + f2(a[2]) + '×' + v[2][0].toFixed(1) + '  =  ' + f2(H2.O[2][0]))
          ];
        }
      },

      /* ============ chapter 4: combining the heads ============ */
      {
        chapter: 'Combining the heads',
        title: 'Two outputs, side by side',
        text: '<p>We now have <span class="c-pink">O₁</span> and <span class="c-teal">O₂</span>, each <code>(3, 2)</code>. ' +
          'Each one is a 2-number summary per token, written from a different point of view.</p>' +
          '<p>The next layer of the model expects <code>(3, 4)</code> — <span class="term">d_model</span> wide — so we need to put them back together.</p>',
        scene: function (S) {
          return [
            title('Two (3 × 2) head outputs'),
            M('O1', H1.O, 160, 190, tokRows({ tone: 'pink', label: 'O₁  (head 1)' })),
            M('O2', H2.O, 600, 190, tokRows({ tone: 'teal', label: 'O₂  (head 2)' })),
            note('Every head, whatever it attended to, produces a (tokens × d_k) block like these.', 440)
          ];
        }
      },
      {
        chapter: 'Combining the heads',
        title: 'Concatenate them',
        text: '<p><span class="term">concatenate</span> along the columns: <code>[O₁ | O₂]</code> is <code>(3, 2) + (3, 2) → (3, 4)</code>.</p>' +
          '<p>No arithmetic happens — the numbers just slide next to each other. Columns 0–1 still hold head 1\'s view and columns 2–3 head 2\'s.</p>' +
          '<p>This is the reverse of the split in chapter 2: 2 heads × d_k 2 = d_model 4 again.</p>',
        code: 'concat = np.concatenate([O1, O2], axis=-1)   # (3, 2) + (3, 2) -> (3, 4)',
        scene: function (S) {
          return [
            title('concat = [ O₁ | O₂ ]   →   (3 × 4)'),
            M('O1', H1.O, 300, 190, tokRows({ tone: 'pink', label: 'O₁', showShape: false })),
            M('O2', H2.O, 474, 190, { tone: 'teal', label: 'O₂', showShape: false }),
            S.text({ key: 'side', x: 440, y: 360, anchor: 'top', text: 'concat  (3 × 4)', size: 14, bold: true, tone: 'neutral' }),
            note('The two blocks are now one matrix, one row per token, 4 numbers wide.', 440)
          ];
        }
      },
      {
        chapter: 'Combining the heads',
        title: 'The output projection W_O',
        text: '<p>Concatenating leaves the heads in separate columns that never touched. The <span class="term">output projection</span> ' +
          '<span class="c-purple">W_O</span>, a learned <code>(4, 4)</code> matrix, mixes them.</p>' +
          '<p>Each output column of W_O reads from <b>both</b> heads\' columns — look at column 0: it takes 1.0 of head 1\'s first number and 0.5 of head 2\'s first number.</p>' +
          '<p>That is how what head 1 found and what head 2 found get combined into one vector the rest of the model can use.</p>',
        scene: function (S) {
          return [
            title('W_O mixes the heads together'),
            M('O1', H1.O, 30, 190, tokRows({ tone: 'pink', label: 'O₁', showShape: false })),
            M('O2', H2.O, 204, 190, { tone: 'teal', label: 'O₂', showShape: false }),
            S.text({ key: 'side', x: 170, y: 360, anchor: 'top', text: 'concat  (3 × 4)', size: 14, bold: true, tone: 'neutral' }),
            op('opA', 340, 258, '·'),
            M('Wo', WO, 370, 170, { tone: 'purple', label: 'W_O  (4 × 4)', digits: 1, rowLabels: ['h1', 'h1', 'h2', 'h2'], rowLabelW: 30, hl: { cols: [0], tone: 'orange' } }),
            note('Rows of W_O = which head the input came from. Column 0 has weight in both a head-1 row and a head-2 row.', 450)
          ];
        }
      },
      {
        chapter: 'Combining the heads',
        title: 'The multi-head output',
        text: '<p><code>concat · W_O</code> is <code>(3, 4) · (4, 4) → (3, 4)</code>. That is the output of multi-head attention.</p>' +
          '<p>Every cell now blends both heads. The highlighted cell (row "the", column 0) is worked out below: head 1\'s first number plus half of head 2\'s first number.</p>',
        scene: function (S) {
          var c = CC[0], w = WO.map(function (r) { return r[0]; });
          return [
            title('MultiHead(X) = concat · W_O'),
            M('O1', H1.O, 30, 190, tokRows({ tone: 'pink', label: 'O₁', showShape: false, hl: { rows: [0], tone: 'orange' }, focus: true })),
            M('O2', H2.O, 204, 190, { tone: 'teal', label: 'O₂', showShape: false, hl: { rows: [0], tone: 'orange' }, focus: true }),
            S.text({ key: 'side', x: 170, y: 360, anchor: 'top', text: 'concat  (3 × 4)', size: 14, bold: true, tone: 'neutral' }),
            op('opA', 340, 258, '·'),
            M('Wo', WO, 370, 170, { tone: 'purple', label: 'W_O  (4 × 4)', digits: 1, rowLabels: ['h1', 'h1', 'h2', 'h2'], rowLabelW: 30, hl: { cols: [0], tone: 'orange' }, focus: true }),
            op('opB', 640, 258, '='),
            M('MH', MH, 680, 190, { tone: 'green', label: 'output  (3 × 4)', hl: { cells: [[0, 0]], tone: 'orange' }, cell: 66 }),
            work(c.map(function (v, i) { return f2(v) + '×' + w[i].toFixed(1); }).join(' + ') + '  =  ' + f2(MH[0][0]))
          ];
        }
      },
      {
        chapter: 'Combining the heads',
        title: 'Shape in = shape out',
        text: '<p>Step back and check the shapes. In: <code>(3, 4)</code>. Out: <code>(3, 4)</code>. Multi-head attention keeps the shape, which is what lets the ' +
          'transformer stack it dozens of times (next lesson).</p>' +
          '<div class="formula">MultiHead(X) = Concat(head₁, …, head_h) · W_O<br>head_i = softmax(X·Wq_i · (X·Wk_i)ᵀ / √d_k) · X·Wv_i</div>' +
          '<div class="note scale">GPT-2 small: d_model 768, <b>12 heads</b> of d_k = 64. Llama-3-8B: d_model 4096, <b>32 heads</b> of 128. ' +
          'GPT-3: 12,288 wide, 96 heads of 128. The cost of h heads of width d_model/h is about the same as one wide head — you get several patterns for free.</div>',
        deeper: '<p>Many modern models (Llama 2 70B, Llama 3, Mistral) use <b>grouped-query attention</b>: 32 query heads but only 8 key/value heads, with groups of 4 query heads sharing one K and V. ' +
          'It shrinks the KV cache (lesson 09) by 4× with little loss in quality. The query side is still fully multi-head.</p>',
        scene: function (S) {
          return [
            title('(3 × 4) in   →   (3 × 4) out'),
            M('X', X, 40, 200, tokRows({ tone: 'accent', label: 'X  input' })),
            S.box({ key: 'cw', x: 400, y: 232, w: 200, h: 76, text: 'multi-head\nattention', tone: 'purple', bold: true, size: 16 }),
            M('MH', MH, 650, 200, tokRows({ tone: 'green', label: 'output' })),
            S.arrow({ key: 'aX1', from: 'X@right', to: 'cw@left', tone: 'muted' }),
            S.arrow({ key: 'aco', from: 'cw@right', to: 'MH@left', tone: 'green', flow: true }),
            note('Same shape as the input, so the next block can take it directly.', 450)
          ];
        }
      },
      {
        chapter: 'Combining the heads',
        title: 'How real code splits heads',
        text: '<p>Real implementations never loop over heads. They do <b>one</b> big projection, then <code>reshape</code> the last dimension ' +
          '<code>4 → (2 heads, 2)</code> and move the head axis forward, so every head is computed in one batched matrix multiply.</p>' +
          '<p>Line 6 is the split from chapter 2; line 11 is the concat from this chapter.</p>',
        scene: function (S) {
          return [
            title('Multi-head attention in PyTorch'),
            S.code({
              key: 'cd', x: 60, y: 80, w: 880, h: 360, title: 'mha.py', lang: 'py', hl: [6, 11],
              code: 'B, T, d_model = x.shape            # (1, 3, 4)\nh = 2; d_k = d_model // h          # 2 heads of width 2\n\n' +
                'q = x @ Wq                         # (1, 3, 4)   all heads at once\n' +
                'k = x @ Wk;  v = x @ Wv\n' +
                'q = q.view(B, T, h, d_k).transpose(1, 2)    # (1, 2, 3, 2)  split heads\n' +
                'k = k.view(B, T, h, d_k).transpose(1, 2)\nv = v.view(B, T, h, d_k).transpose(1, 2)\n\n' +
                'out = F.softmax(q @ k.transpose(-2, -1) / d_k**0.5, dim=-1) @ v   # (1, 2, 3, 2)\n' +
                'out = out.transpose(1, 2).reshape(B, T, d_model)  # (1, 3, 4)  concat heads\n' +
                'out = out @ Wo                                     # (1, 3, 4)'
            }),
            note('The head axis is just one more batch dimension. 2 heads or 96, the code is the same.', 470)
          ];
        }
      },

      /* ============ chapter 5: the causal mask ============ */
      {
        chapter: 'The causal mask',
        title: 'A language model trains on every position at once',
        text: '<p>New problem. An LLM is trained to predict the <b>next</b> token. From the one sentence <code>the cat sat on the mat</code>, ' +
          'it gets five training examples at once: after "the" comes "cat", after "the cat" comes "sat", and so on.</p>' +
          '<p>This is called <span class="term">teacher forcing</span>: the whole sentence goes in once and <b>every position</b> makes its prediction in parallel.</p>' +
          '<p>But the whole sentence is in the input. What stops position 0 from simply looking at position 1 and copying "cat"?</p>',
        scene: function (S) {
          var words = ['the', 'cat', 'sat', 'on', 'the'], next = ['cat', 'sat', 'on', 'the', 'mat'], out = [title('One sentence, five predictions')];
          words.forEach(function (w, i) {
            var x = 140 + i * 180;
            out.push(S.token({ key: 'w' + i, x: x, y: 190, anchor: 'center', text: w, tone: 'accent', size: 17 }));
            out.push(S.token({ key: 't' + i, x: x, y: 330, anchor: 'center', text: next[i], tone: 'green', size: 17 }));
            out.push(S.arrow({ key: 'p' + i, from: 'w' + i + '@bottom', to: 't' + i + '@top', tone: 'muted', gap: 8 }));
          });
          out.push(S.text({ key: 'lin', x: 30, y: 190, anchor: 'left', text: 'input', size: 13, tone: 'muted' }));
          out.push(S.text({ key: 'lout', x: 30, y: 330, anchor: 'left', text: 'target', size: 13, tone: 'muted' }));
          out.push(note('Each green token is the right answer for the position above it — and it is also sitting right there in the input, one place to the right.', 440));
          return out;
        }
      },
      {
        chapter: 'The causal mask',
        title: 'Without a mask, attention cheats',
        text: '<p>Back to our three tokens. Look at head 1\'s pattern <span class="c-pink">A₁</span>. Row "the" puts <b>0.40 on cat</b> and 0.32 on sat — tokens that come <b>after</b> it.</p>' +
          '<p>During training, "the" is supposed to predict "cat". If it may attend to "cat", it just reads the answer. The model would learn to copy, ' +
          'score perfectly in training, and be useless when generating, because at generation time the future does not exist yet.</p>' +
          '<p>The red cells — everything above the diagonal — are the cheating.</p>',
        scene: function (S) {
          return [
            title('Above the diagonal = looking into the future', 'red'),
            M('A1', H1.A, 140, 160, attn({ tone: 'pink', label: 'A₁  (no mask)', hl: { cells: upper(), tone: 'red' } })),
            S.text({ key: 'side', x: 480, y: 180, anchor: 'tl', w: 460, cls: 'wrap neutraltext', size: 14, text: 'Row = the token doing the looking.\nColumn = the token being looked at.\n\nRow "the", column "cat": the first word is reading the second word — the very word it is supposed to predict.' }),
            note('In generation the model sees only the tokens so far. Training must see exactly the same thing.', 450)
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'The rule: only look backwards',
        text: '<p>The rule: <b>token i may attend to token j only if j ≤ i</b> — itself and everything before it. This is what makes the model <span class="term">autoregressive</span>.</p>' +
          '<p>Written as a matrix, it is a triangle. The <span class="c-green">lower triangle and diagonal</span> are allowed; the <span class="c-red">upper triangle</span> is blocked.</p>' +
          '<p>This matrix is the <span class="term">causal mask</span>: 0 where allowed, −∞ where blocked. Shape <code>(3, 3)</code>, one cell per score.</p>',
        scene: function (S) {
          return [
            title('The causal mask: a triangle'),
            M('MK', MASK, 340, 150, attn({ heat: false, digits: 0, tone: 'neutral', label: 'mask  (3 × 3)', cell: 70, cellH: 44, hl: [{ cells: lower(), tone: 'green' }, { cells: upper(), tone: 'red' }] })),
            S.text({ key: 'side', x: 660, y: 200, anchor: 'tl', w: 300, cls: 'wrap neutraltext', size: 14, text: 'the → sees: the\ncat → sees: the, cat\nsat → sees: the, cat, sat' }),
            note('Row by row, each token sees one more token than the row above it.', 450)
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'Add the mask to the scores',
        text: '<p>The mask is <b>added</b> to the scaled scores, before softmax. <code>(3, 3) + (3, 3) → (3, 3)</code>.</p>' +
          '<p>Allowed cells get <code>+ 0</code> and keep their score. Blocked cells get <code>+ (−∞)</code>, and anything plus −∞ is −∞.</p>' +
          '<p>The scores <span class="c-pink">S₁</span> are lesson 05\'s <code>QKᵀ / √2</code> for head 1.</p>',
        code: 'mask = np.triu(np.full((3, 3), -np.inf), k=1)  # -inf above diag\nS1_masked = S1 + mask',
        scene: function (S) {
          return [
            title('S₁ + mask'),
            M('S1', H1.S, 20, 170, attn({ heat: false, tone: 'pink', label: 'S₁ = Q₁K₁ᵀ/√2', hl: { cells: upper(), tone: 'red' } })),
            op('opA', 290, 260, '+'),
            M('MK', MASK, 320, 170, attn({ heat: false, digits: 0, tone: 'neutral', label: 'mask', hl: [{ cells: lower(), tone: 'green' }, { cells: upper(), tone: 'red' }] })),
            op('opB', 590, 260, '='),
            M('S1m', H1.Sm, 620, 170, attn({ heat: false, tone: 'pink', label: 'masked scores', hl: { cells: upper(), tone: 'red' } })),
            note('The upper triangle of the scores is now -∞. The lower triangle is untouched.', 450)
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'Why −∞ and not 0?',
        text: '<p>Follow row "the" through softmax. Scores <code>[0.28, −∞, −∞]</code>. Exponentiate: <code>e^0.28 = 1.33</code>, and <code>e^−∞ = 0</code>. ' +
          'Divide by the total 1.33: <code>[1, 0, 0]</code>. The blocked tokens get <b>exactly zero</b> weight, and the row still sums to 1.</p>' +
          '<div class="note warn">Setting a blocked <b>score</b> to 0 does not block anything: <code>e^0 = 1</code>, so that token still gets a share. ' +
          'And zeroing <b>weights</b> after softmax would leave a row that no longer sums to 1. Adding −∞ before softmax is the one place where both come out right. ' +
          '(In practice code uses a very large negative number like −1e9 or the dtype\'s minimum, which behaves the same.)</div>',
        scene: function (S) {
          var s = H1.Sm[0], e = s.map(Math.exp);
          return [
            title('Row "the" through softmax'),
            M('r0', [s], 60, 190, { heat: false, tone: 'pink', label: 'masked scores', colLabels: TOK, showShape: false, hl: { cells: [[0, 1], [0, 2]], tone: 'red' }, cell: 66 }),
            S.arrow({ key: 'ar1', from: 'r0@right', to: 'r1@left', tone: 'orange', label: 'exp', labelDy: -12 }),
            M('r1', [e], 380, 190, { tone: 'neutral', label: 'e^score', colLabels: TOK, showShape: false, hl: { cells: [[0, 1], [0, 2]], tone: 'red' }, cell: 66 }),
            S.arrow({ key: 'ar2', from: 'r1@right', to: 'r2@left', tone: 'orange', label: '÷ ' + f2(e[0]), labelDy: -12 }),
            M('r2', [H1.Am[0]], 700, 190, { tone: 'green', label: 'weights (sum = 1)', colLabels: TOK, showShape: false, hl: { cells: [[0, 1], [0, 2]], tone: 'red' }, cell: 66 }),
            S.box({ key: 'wrong', x: 500, y: 350, anchor: 'top', w: 880, h: 56, text: 'if the blocked scores were 0 instead:  weights = [' + softmax([s[0], 0, 0]).map(f2).join(', ') + ']  — still looking ahead', tone: 'red', size: 13, mono: true })
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'The masked attention pattern',
        text: '<p>Softmax every row of the masked scores. The result <span class="c-pink">A₁ (causal)</span> is <b>lower-triangular</b>.</p>' +
          '<ul><li>Row "the": only itself → <code>[1, 0, 0]</code>.</li>' +
          '<li>Row "cat": the old weights on the and cat were 0.14 and 0.45; the 0.41 that sat had is gone, so they are re-normalised to <code>[' + H1.Am[1].map(f2).join(', ') + ', 0]</code>.</li>' +
          '<li>Row "sat": already the last token, nothing to block — unchanged.</li></ul>' +
          '<p>These match the "causal softmax" numbers in the course\'s toy sheet.</p>',
        scene: function (S) {
          return [
            title('Causal A₁: every row looks only backwards', 'pink'),
            M('S1m', H1.Sm, 20, 160, attn({ heat: false, tone: 'pink', label: 'masked scores', hl: { cells: upper(), tone: 'red' } })),
            S.arrow({ key: 'aSA', from: 'S1m@right', to: 'A1c@left', tone: 'orange', label: 'softmax', labelDy: -12 }),
            M('A1c', H1.Am, 370, 160, attn({ tone: 'pink', label: 'A₁ causal', hl: [{ cells: upper(), tone: 'red' }, { rows: [1], tone: 'orange' }] })),
            S.bars({ key: 'b', x: 700, y: 140, w: 250, h: 190, values: H1.Am[1], labels: TOK, max: 1, tone: 'pink', hl: 1, digits: 2, label: 'cat → (sums to 1)' }),
            note('Zeros above the diagonal — nobody gets any information from the future.', 450)
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'The causal output',
        text: '<p>Multiply by the values exactly as before: <code>(3, 3) · (3, 2) → (3, 2)</code>.</p>' +
          '<p>Row "the" is now <b>exactly V₁[the]</b> = <code>[0.20, 0.60]</code>: with only itself to look at, it gets itself. ' +
          'Row "cat" blends the and cat only. Row "sat" is the same as without the mask.</p>' +
          '<p>Compare with the unmasked O₁ from chapter 1: rows 0 and 1 changed, row 2 did not.</p>',
        scene: function (S) {
          var a = H1.Am[1], v = H1.V;
          return [
            title('O₁ causal = A₁ causal · V₁', 'pink'),
            M('A1c', H1.Am, 20, 170, attn({ tone: 'pink', label: 'A₁ causal', hl: { rows: [1], tone: 'orange' }, focus: true })),
            op('opA', 290, 260, '·'),
            M('V1', H1.V, 320, 170, tokRows({ tone: 'pink', label: 'V₁', hl: { cols: [0], tone: 'orange' }, focus: true })),
            op('opB', 530, 260, '='),
            M('O1c', H1.Om, 570, 170, tokRows({ tone: 'pink', label: 'O₁ causal', hl: { cells: [[1, 0]], tone: 'orange' } })),
            S.text({ key: 'side', x: 850, y: 230, anchor: 'tl', w: 130, cls: 'wrap neutraltext', size: 12.5, text: 'unmasked was\n' + H1.O.map(function (r) { return '[' + r.map(f2).join(', ') + ']'; }).join('\n') }),
            work(f2(a[0]) + '×' + f2(v[0][0]) + ' + ' + f2(a[1]) + '×' + f2(v[1][0]) + ' + 0×' + f2(v[2][0]) + '  =  ' + f2(H1.Om[1][0]))
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'Every head uses the same mask',
        text: '<p>The mask is about <b>time</b>, not about any one head, so it is applied to <b>every</b> head. Here is head 2 masked as well.</p>' +
          '<p>Head 2\'s habit survives: "cat" still looks mostly at itself (now ' + f2(H2.Am[1][1]) + '). It just can no longer peek at "sat".</p>' +
          '<p>Notice the bottom row of both is unchanged: the <b>last</b> token already sees everything there is. It is the one whose output is used to predict the next word during generation (lesson 08).</p>',
        scene: function (S) {
          return [
            title('One mask, applied to every head'),
            M('A1c', H1.Am, 80, 150, attn({ tone: 'pink', label: 'head 1, causal', hl: [{ cells: upper(), tone: 'red' }, { rows: [2], tone: 'green' }] })),
            M('A2c', H2.Am, 560, 150, attn({ tone: 'teal', label: 'head 2, causal', hl: [{ cells: upper(), tone: 'red' }, { rows: [2], tone: 'green' }] })),
            S.text({ key: 'vs', x: 500, y: 255, anchor: 'center', text: '+', size: 24, bold: true, tone: 'muted' }),
            note('Red = blocked (always 0). Green = the last token, untouched by the mask.', 440)
          ];
        }
      },
      {
        chapter: 'The causal mask',
        title: 'The full sentence: a 5 × 5 triangle',
        text: '<p>For the full training sentence <code>the cat sat on the</code>, the mask is <code>(5, 5)</code>. ' +
          'Row <i>i</i> can see the first <i>i + 1</i> tokens. Each row is a separate, honest training example — all computed in <b>one</b> forward pass.</p>' +
          '<p>That is the trick that makes LLM training efficient: a sequence of length T gives T next-token examples for the price of one.</p>' +
          '<div class="note scale">The mask is T × T. For an 8,192-token context that is 67 million cells per head per layer, half of them blocked. ' +
          'Fast kernels like FlashAttention never build it: they simply skip the blocked tiles, roughly halving the work.</div>',
        scene: function (S) {
          var w = ['the', 'cat', 'sat', 'on', 'the'], d = [], hlA = [], hlB = [];
          for (var r = 0; r < 5; r++) {
            d.push([]);
            for (var c = 0; c < 5; c++) { d[r].push(c <= r ? '✓' : '✗'); (c <= r ? hlA : hlB).push([r, c]); }
          }
          return [
            title('5 tokens → 5 masked rows → 5 training examples'),
            M('M5', d, 230, 120, { rowLabels: w, colLabels: w, tone: 'neutral', label: 'may row attend to column?', cell: 56, cellH: 40, showShape: '5 × 5', hl: [{ cells: hlA, tone: 'green' }, { cells: hlB, tone: 'red' }] }),
            S.text({ key: 'side', x: 640, y: 170, anchor: 'tl', w: 330, cls: 'wrap neutraltext', size: 13.5, mono: true, text: 'the            → cat\nthe cat        → sat\nthe cat sat    → on\nthe cat sat on → the\n… on the       → mat' })
          ];
        }
      },

      /* ============ chapter 6: putting it together ============ */
      {
        chapter: 'Putting it together',
        title: 'Causal multi-head output',
        text: '<p>Combine both chapters: each head computes its causal output, concatenate, multiply by <span class="c-purple">W_O</span>. ' +
          '<code>(3, 4) · (4, 4) → (3, 4)</code>.</p>' +
          '<p>Row "the" is <code>[' + MHm[0].map(f2).join(', ') + ']</code> and depends on <b>nothing but "the"</b>. ' +
          'You could change "cat" and "sat" to anything and row 0 would not move. This is the attention layer used in every GPT-style model.</p>',
        scene: function (S) {
          return [
            title('Causal multi-head attention, finished'),
            M('O1c', H1.Om, 30, 190, tokRows({ tone: 'pink', label: 'O₁ causal', showShape: false })),
            M('O2c', H2.Om, 204, 190, { tone: 'teal', label: 'O₂ causal', showShape: false }),
            S.text({ key: 'side', x: 170, y: 360, anchor: 'top', text: 'concat  (3 × 4)', size: 14, bold: true, tone: 'neutral' }),
            op('opA', 340, 258, '·'),
            M('Wo', WO, 370, 170, { tone: 'purple', label: 'W_O  (4 × 4)', digits: 1, rowLabels: ['h1', 'h1', 'h2', 'h2'], rowLabelW: 30 }),
            op('opB', 640, 258, '='),
            M('MHm', MHm, 680, 190, { tone: 'green', label: 'output  (3 × 4)', hl: { rows: [0], tone: 'orange' }, cell: 66 }),
            note('Bottom row equals the unmasked output: [' + MH[2].map(f2).join(', ') + ']. The last token saw everything either way.', 450)
          ];
        }
      },
      {
        chapter: 'Putting it together',
        title: 'Explore: heads and the mask',
        text: '<p>Your turn. Pick a head and switch the mask on and off. The pattern, the row "cat" bars and the head\'s output are all recomputed from the real numbers.</p>' +
          '<ul><li>Turn the mask <b>on</b>: the upper triangle goes to zero and row "the" collapses to <code>[1, 0, 0]</code>.</li>' +
          '<li>Switch heads: the dark column (head 1) becomes a dark diagonal (head 2).</li>' +
          '<li>The bottom row never changes when you toggle the mask. Why? (Answer: it is the last token.)</li></ul>',
        scene: function (S, ctx) {
          var hd = ctx.state.hd || 1, mk = !!ctx.state.mk;
          var H = hd === 1 ? H1 : H2, tone = hd === 1 ? 'pink' : 'teal';
          var A = mk ? H.Am : H.A, O = mk ? H.Om : H.O;
          return [
            title('Head ' + hd + (mk ? ', causal mask ON' : ', no mask'), tone),
            S.html({
              key: 'ui', x: 30, y: 80, w: 940, h: 44,
              html: '<div style="display:flex;gap:10px;align-items:center;justify-content:center">' +
                '<button data-hd="1">head 1</button><button data-hd="2">head 2</button>' +
                '<span style="width:30px"></span><button data-mk="1">causal mask</button></div>'
            }),
            M('AX', A, 30, 170, attn({ tone: tone, label: 'attention weights', hl: mk ? { cells: upper(), tone: 'red' } : null })),
            S.bars({ key: 'b', x: 330, y: 160, w: 240, h: 180, values: A[1], labels: TOK, max: 1, tone: tone, digits: 2, label: 'row "cat"' }),
            M('OX', O, 640, 170, tokRows({ tone: 'green', label: 'head ' + hd + ' output', cell: 60 })),
            note(mk ? 'Upper triangle forced to 0. Row "the" only sees itself; its output equals its own value vector.' : 'No mask: every token sees every token, including the future.', 460)
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var hd = ctx.state.hd || 1, mk = !!ctx.state.mk;
          var btns = el.querySelectorAll('button');
          Array.prototype.forEach.call(btns, function (b) {
            if (b.getAttribute('data-hd')) b.classList.toggle('on', +b.getAttribute('data-hd') === hd);
            else b.classList.toggle('on', mk);
          });
          function onClick(e) {
            var b = e.target.closest('button');
            if (!b) return;
            if (b.getAttribute('data-hd')) ctx.state.hd = +b.getAttribute('data-hd');
            else ctx.state.mk = !ctx.state.mk;
            ctx.refresh();
          }
          el.addEventListener('click', onClick);
          return function () { el.removeEventListener('click', onClick); };
        }
      },
      {
        chapter: 'Putting it together',
        title: 'The whole thing in numpy',
        text: '<p>Everything in this lesson, in about a dozen lines. Run it with the toy X, the two heads\' weights and W_O and you get the output matrix from two steps ago.</p>' +
          '<p>The highlighted line is the causal mask — the only difference between this and an encoder\'s (e.g. BERT\'s) attention, which lets every token see every other token.</p>',
        scene: function (S) {
          return [
            title('Causal multi-head attention in numpy'),
            S.code({
              key: 'cd', x: 60, y: 80, w: 880, h: 420, title: 'causal_mha.py', lang: 'py', hl: [7],
              code: 'import numpy as np\n\n' +
                'def softmax(s):\n    e = np.exp(s - s.max(axis=-1, keepdims=True))\n    return e / e.sum(axis=-1, keepdims=True)\n\n' +
                'def head(X, Wq, Wk, Wv, mask):\n' +
                '    Q, K, V = X @ Wq, X @ Wk, X @ Wv           # (T, d_k) each\n' +
                '    S = Q @ K.T / np.sqrt(Q.shape[-1]) + mask  # (T, T), -inf above diag\n' +
                '    return softmax(S) @ V                      # (T, d_k)\n\n' +
                'T = X.shape[0]\n' +
                'mask = np.triu(np.full((T, T), -np.inf), k=1)\n' +
                'heads = [head(X, *W, mask) for W in [(Wq1, Wk1, Wv1), (Wq2, Wk2, Wv2)]]\n' +
                'out = np.concatenate(heads, axis=-1) @ Wo     # (T, d_model)'
            })
          ];
        }
      },
      {
        chapter: 'Putting it together',
        title: 'What real heads learn',
        text: '<p>Researchers who open trained models find heads with recognisable jobs:</p>' +
          '<ul><li><b>Previous-token heads</b>: always attend to position i − 1.</li>' +
          '<li><b>Induction heads</b>: find an earlier copy of the current token and attend to what came after it — the core of in-context copying.</li>' +
          '<li><b>Syntactic heads</b>: verb → subject, pronoun → the noun it refers to.</li></ul>' +
          '<p>Many heads do nothing clear at all, and pruning some of them barely hurts. Multi-head attention gives the model room to try many patterns; training keeps the useful ones.</p>' +
          '<div class="note key">Several heads = several independent attention patterns per token, at the cost of one. The causal mask = the same patterns, restricted to the past, so that training matches generation.</div>',
        scene: function (S) {
          return [
            title('Heads found in trained models'),
            S.box({ key: 'k1', x: 60, y: 150, w: 270, h: 120, text: 'previous-token head\n"sat" → "cat"', tone: 'pink', size: 15, bold: true }),
            S.box({ key: 'k2', x: 365, y: 150, w: 270, h: 120, text: 'induction head\n…A B … A → B', tone: 'teal', size: 15, bold: true }),
            S.box({ key: 'k3', x: 670, y: 150, w: 270, h: 120, text: 'syntax head\nverb → its subject', tone: 'purple', size: 15, bold: true }),
            S.box({ key: 'k4', x: 210, y: 320, w: 580, h: 70, text: 'all of them causal: row i only ever sees tokens 0 … i', tone: 'red', size: 15 }),
            note('Next lesson: wrap multi-head attention with a feed-forward network, residual connections and layer norm — the transformer block.', 450)
          ];
        }
      }
    ],

    summary: [
      '<b>Multi-head attention</b> runs h attention heads side by side, each with its own Wq, Wk, Wv, so each token gets h independent attention patterns instead of one compromise.',
      'Heads split the <b>feature</b> dimension, not the tokens: d_k = d_model / h (4 / 2 = 2 here; 768 / 12 = 64 in GPT-2). In code it is one big projection plus a reshape.',
      'Head outputs are <b>concatenated</b> back to d_model wide and mixed by the output projection <b>W_O</b>: (3, 4) in, (3, 4) out.',
      'The <b>causal mask</b> adds −∞ above the diagonal of the scores before softmax, so token i attends only to tokens 0…i and the blocked weights are exactly 0.',
      'Masking lets one forward pass train on every position at once without cheating, and makes training match generation, where the future does not exist yet.',
      'The last token is never affected by the mask; its output is the one used to predict the next token.'
    ],

    quiz: [
      {
        q: 'A model has d_model = 768 and 12 attention heads. What is d_k, the width of each head\'s queries and keys?',
        options: ['768', '12', '64', '9216'],
        answer: 2,
        why: 'The heads split the feature dimension: d_k = d_model / h = 768 / 12 = 64. Concatenating the 12 head outputs gives 12 × 64 = 768 again.'
      },
      {
        q: 'Why use several heads instead of one head with the same total width?',
        options: ['Several heads are much cheaper to compute', 'Each head has its own softmax, so a token can attend strongly to different tokens for different purposes at the same time', 'Each head sees a different subset of the tokens', 'It removes the need for W_O'],
        answer: 1,
        why: 'One head has one row of weights per token that must sum to 1, so it can only form one blend. h heads give h separate budgets. The cost is about the same, every head sees all tokens, and W_O is needed to mix them.'
      },
      {
        q: 'In the causal mask, why are blocked scores set to −∞ rather than 0?',
        options: ['Because e^(−∞) = 0, so the blocked tokens get exactly zero weight while the row still sums to 1', 'Because 0 would make softmax divide by zero', 'Because −∞ makes the gradient larger', 'It does not matter; 0 works just as well'],
        answer: 0,
        why: 'A score of 0 becomes e^0 = 1 in softmax, so that future token would still receive weight. −∞ becomes exactly 0, and the remaining allowed weights renormalise to sum to 1.'
      },
      {
        q: 'With the causal mask on, which token\'s attention row is identical to the unmasked one?',
        options: ['The first token', 'The middle token', 'The last token', 'None of them'],
        answer: 2,
        why: 'The last token is only blocked from tokens after it, and there are none. That is why its row ([0.22, 0.48, 0.29] for head 1) is the same with or without the mask.'
      },
      {
        q: 'What would go wrong if you trained a GPT-style model without the causal mask?',
        options: ['Training would be slower but the model would be fine', 'Each position could read the token it is supposed to predict, so the model learns to copy and fails at generation', 'The output shape would change', 'The heads would all learn the same pattern'],
        answer: 1,
        why: 'With teacher forcing the whole sentence is in the input. Without the mask, position i can attend to position i + 1 — the answer. Training loss looks great, but at generation the future is not there to copy.'
      }
    ]
  });
})();
