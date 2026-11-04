/* 02-llm / 04 — Positional Encoding
   Attention cannot see order. We add position vectors (the shared toy P, giving the
   shared toy X), then build sinusoidal encodings, learned position tables and RoPE,
   all with real numbers computed here. */

(function () {
  'use strict';

  /* ---------------- shared toy numbers ---------------- */
  var EMB = {
    'the': [0.2, 0.1, 0.0, 0.3],
    'cat': [0.9, 0.1, 0.8, 0.2],
    'sat': [0.1, 0.9, 0.2, 0.7],
    'on': [0.3, 0.2, 0.1, 0.6],
    'mat': [0.8, 0.0, 0.9, 0.1]
  };
  var P = [[0.0, 0.1, 0.0, 0.1], [0.1, 0.0, 0.1, 0.0], [0.0, -0.1, 0.0, -0.1]];
  var Wq = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var Wk = [[0, 1], [1, 0], [1, 0], [0, 1]];
  var Wv = [[1, 0], [0, 1], [0.5, 0.5], [0, 1]];

  function r(x, d) { var m = Math.pow(10, d == null ? 4 : d); return Math.round(x * m) / m; }
  function add(a, b) { return a.map(function (v, i) { return r(v + b[i], 6); }); }
  function mv(x, W) { return W[0].map(function (_, j) { return x.reduce(function (s, v, k) { return s + v * W[k][j]; }, 0); }); }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function fx(x, d) { return x.toFixed(d == null ? 2 : d); }
  function vecStr(v, d) { return '[' + v.map(function (x) { return fx(x, d == null ? 1 : d); }).join(', ') + ']'; }

  /* attention of the token "cat" over a 3-token sentence, optional positions */
  function attendCat(words, usePos) {
    var X = words.map(function (w, i) { return usePos ? add(EMB[w], P[i]) : EMB[w].slice(); });
    var Q = X.map(function (x) { return mv(x, Wq); });
    var K = X.map(function (x) { return mv(x, Wk); });
    var Vv = X.map(function (x) { return mv(x, Wv); });
    var ci = words.indexOf('cat');
    var s = K.map(function (k) { return dot(Q[ci], k) / Math.SQRT2; });
    var m = Math.max.apply(null, s);
    var e = s.map(function (v) { return Math.exp(v - m); });
    var z = e.reduce(function (a, b) { return a + b; }, 0);
    var p = e.map(function (v) { return v / z; });
    var o = [0, 1].map(function (j) { return p.reduce(function (a, pp, i) { return a + pp * Vv[i][j]; }, 0); });
    return { X: X, w: p.map(function (v) { return r(v, 3); }), out: o };
  }
  var S1 = ['the', 'cat', 'sat'], S2 = ['sat', 'the', 'cat'];
  var A1 = attendCat(S1, false), A2 = attendCat(S2, false);
  var B1 = attendCat(S1, true), B2 = attendCat(S2, true);

  var EIDS = S1.map(function (w) { return EMB[w]; });
  var X = EIDS.map(function (row, i) { return add(row, P[i]); });

  /* sinusoidal PE for d_model = 4: frequencies 1 and 1/100 */
  var D = 4;
  function pe(pos, d) {
    d = d || D;
    var out = [];
    for (var i = 0; i < d / 2; i++) {
      var w = Math.pow(10000, -2 * i / d);
      out.push(Math.sin(pos * w), Math.cos(pos * w));
    }
    return out;
  }
  var PE8 = []; for (var p = 0; p < 8; p++) PE8.push(pe(p).map(function (v) { return r(v, 3); }));
  var PEDOT = []; for (var a = 0; a < 8; a++) { PEDOT.push([]); for (var b = 0; b < 8; b++) PEDOT[a].push(r(dot(pe(a), pe(b)), 2)); }

  /* RoPE in 2-D with theta = 1 rad per position (the RoPE formula for d_k = 2) */
  var THETA = 1;
  function rot(v, ang) { var c = Math.cos(ang), s = Math.sin(ang); return [v[0] * c - v[1] * s, v[0] * s + v[1] * c]; }
  var QC = mv(EMB.cat, Wq);   /* [1.7, 0.3] */
  var KT = mv(EMB.the, Wk);   /* [0.1, 0.5] */
  function ropeScore(m, n) { return dot(rot(QC, m * THETA), rot(KT, n * THETA)); }

  /* ---------------- helpers ---------------- */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w, x) {
    return LV.S.text({ key: 'note', x: x == null ? 500 : x, y: y, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function M(key, x, y, data, tone, label, rowLabels, extra) {
    var s = { key: key, x: x, y: y, data: data, cell: 48, cellH: 34, gap: 4, tone: tone, label: label, rowLabels: rowLabels, rowLabelW: 50, colLabels: ['d0', 'd1', 'd2', 'd3'], digits: 1, showShape: true };
    for (var k in extra) s[k] = extra[k];
    return s;
  }
  var POSL = ['pos 0', 'pos 1', 'pos 2'];

  /* chapter 2 layout: E[ids] + P = X */
  function addScene(S, rowsDone, hlRow) {
    var Xd = X.map(function (row, i) { return i < rowsDone ? row : ['', '', '', '']; });
    var hl = hlRow == null ? null : { rows: [hlRow], tone: 'orange' };
    return [
      S.matrix(M('Ei', 40, 130, EIDS, 'green', 'E[ids]  (tokens)', S1, { hl: hl, focus: hl != null })),
      S.text({ key: 'plus', x: 343, y: 225, anchor: 'center', text: '+', size: 30, bold: true, tone: 'muted' }),
      S.matrix(M('P', 370, 130, P, 'purple', 'P  (positions)', POSL, { hl: hl, focus: hl != null })),
      S.text({ key: 'eq', x: 673, y: 225, anchor: 'center', text: '=', size: 28, bold: true, tone: 'muted' }),
      S.matrix(M('X', 700, 130, Xd, 'accent', 'X  (model input)', ['0', '1', '2'], { rowLabelW: 22, hl: hl, cellFrom: 'work' }))
    ];
  }
  function addLine(i) { return vecStr(EIDS[i]) + ' + ' + vecStr(P[i]) + ' = ' + vecStr(X[i]); }

  /* attention bars for "cat", two orders side by side */
  function orderScene(S, A, B, words2, withPos) {
    var same = Math.abs(A.out[0] - B.out[0]) < 1e-9 && Math.abs(A.out[1] - B.out[1]) < 1e-9;
    return [
      S.bars({ key: 'b1', x: 70, y: 130, w: 330, h: 220, values: A.w, labels: S1, max: 0.6, tone: 'orange', hl: 1, digits: 3, label: '"the cat sat": cat attends to…' }),
      S.bars({ key: 'b2', x: 600, y: 130, w: 330, h: 220, values: B.w, labels: words2, max: 0.6, tone: 'orange', hl: 2, digits: 3, label: '"sat the cat": cat attends to…' }),
      S.vector({ key: 'o1', x: 235, y: 430, anchor: 'top', values: A.out.map(function (v) { return r(v, 3); }), cell: 70, cellH: 36, digits: 3, tone: 'green', label: 'output for cat', showShape: '(2,)' }),
      S.vector({ key: 'o2', x: 765, y: 430, anchor: 'top', values: B.out.map(function (v) { return r(v, 3); }), cell: 70, cellH: 36, digits: 3, tone: same ? 'green' : 'red', label: 'output for cat', showShape: '(2,)' }),
      S.text({ key: 'cmp', x: 500, y: 465, anchor: 'center', text: same ? '=' : '≠', size: 34, bold: true, tone: same ? 'red' : 'green' }),
      S.text({ key: 'cmpt', x: 500, y: 515, anchor: 'top', text: same ? 'identical — order is invisible' : 'different — order now matters', size: 14, bold: true, tone: same ? 'red' : 'green', cls: 'center' }),
      withPos ? S.text({ key: 'wp', x: 500, y: 240, anchor: 'center', w: 150, cls: 'wrap center', text: 'with positions added', size: 13, tone: 'purple', bold: true }) : null
    ];
  }

  /* SVG for the sine/cosine waves of the d=4 encoding */
  function wavesSvg(W, H) {
    var maxPos = 20, pad = 30;
    function X0(pp) { return pad + pp / maxPos * (W - pad - 10); }
    function Y0(v, row) { var rowH = H / 4; return row * rowH + rowH / 2 - v * (rowH / 2 - 8); }
    var cols = ['var(--t-orange)', 'var(--t-accent)', 'var(--t-purple)', 'var(--t-green)'];
    var names = ['d0 = sin(pos)', 'd1 = cos(pos)', 'd2 = sin(pos/100)', 'd3 = cos(pos/100)'];
    var s = '<svg width="' + W + '" height="' + H + '" viewBox="0 0 ' + W + ' ' + H + '">';
    for (var d = 0; d < 4; d++) {
      var pts = [];
      for (var k = 0; k <= 200; k++) { var pp = k / 10; pts.push(X0(pp).toFixed(1) + ',' + Y0(pe(pp)[d], d).toFixed(1)); }
      s += '<line x1="' + pad + '" x2="' + (W - 10) + '" y1="' + Y0(0, d) + '" y2="' + Y0(0, d) + '" stroke="var(--border)" stroke-width="1"/>';
      s += '<polyline fill="none" stroke="' + cols[d] + '" stroke-width="2.2" points="' + pts.join(' ') + '"/>';
      for (var q = 0; q <= maxPos; q++) s += '<circle cx="' + X0(q).toFixed(1) + '" cy="' + Y0(pe(q)[d], d).toFixed(1) + '" r="2.6" fill="' + cols[d] + '"/>';
      s += '<text x="' + (pad + 4) + '" y="' + (d * H / 4 + 14) + '" font-size="12.5" font-family="JetBrains Mono, monospace" fill="' + cols[d] + '" font-weight="700">' + names[d] + '</text>';
    }
    for (var t = 0; t <= maxPos; t += 5) s += '<text x="' + X0(t) + '" y="' + (H + 14) + '" font-size="12" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">' + t + '</text>';
    s += '<text x="' + (W - 10) + '" y="' + (H + 30) + '" font-size="12" text-anchor="end" fill="var(--muted)">position →</text>';
    return s + '</svg>';
  }

  /* SVG heatmap of a realistic sinusoidal encoding */
  function bigHeatSvg(W, H, nPos, d) {
    var cw = W / d, ch = H / nPos, s = '<svg width="' + W + '" height="' + (H + 34) + '" viewBox="0 0 ' + W + ' ' + (H + 34) + '">';
    for (var pp = 0; pp < nPos; pp++) {
      var v = pe(pp, d);
      for (var j = 0; j < d; j++) {
        var x = v[j];
        s += '<rect x="' + (j * cw).toFixed(2) + '" y="' + (pp * ch).toFixed(2) + '" width="' + (cw + 0.3).toFixed(2) + '" height="' + (ch + 0.3).toFixed(2) + '" fill="' + (x >= 0 ? 'var(--t-purple)' : 'var(--t-orange)') + '" fill-opacity="' + Math.abs(x).toFixed(2) + '"/>';
      }
    }
    s += '<text x="0" y="' + (H + 16) + '" font-size="12" fill="var(--muted)" font-family="JetBrains Mono, monospace">dim 0 (fast)</text>';
    s += '<text x="' + W + '" y="' + (H + 16) + '" font-size="12" text-anchor="end" fill="var(--muted)" font-family="JetBrains Mono, monospace">dim ' + (d - 1) + ' (slow)</text>';
    s += '<text x="' + (W / 2) + '" y="' + (H + 31) + '" font-size="12" text-anchor="middle" fill="var(--muted)">purple = positive, orange = negative</text>';
    return s + '</svg>';
  }

  /* SVG plane for RoPE; drawn vectors are given as [x, y, colour, label] */
  function planeSvg(W, vecs, scale, id) {
    var c = W / 2, s = '<svg width="' + W + '" height="' + W + '" viewBox="0 0 ' + W + ' ' + W + '">';
    s += '<defs><marker id="' + id + '" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>';
    s += '<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (W - 1) + '" rx="10" fill="none" stroke="var(--border)"/>';
    s += '<line x1="10" y1="' + c + '" x2="' + (W - 10) + '" y2="' + c + '" stroke="var(--t-muted)"/><line x1="' + c + '" y1="10" x2="' + c + '" y2="' + (W - 10) + '" stroke="var(--t-muted)"/>';
    s += '<circle cx="' + c + '" cy="' + c + '" r="' + (1.7 * scale).toFixed(1) + '" fill="none" stroke="var(--border)" stroke-dasharray="4 4"/>';
    vecs.forEach(function (v, i) {
      var x2 = c + v[0] * scale, y2 = c - v[1] * scale;
      s += '<line data-v="' + i + '" x1="' + c + '" y1="' + c + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" stroke="' + v[2] + '" stroke-width="' + (v[4] || 3) + '" marker-end="url(#' + id + ')" opacity="' + (v[5] == null ? 1 : v[5]) + '"/>';
      s += '<text data-t="' + i + '" x="' + (c + v[0] * scale * 1.12).toFixed(1) + '" y="' + (c - v[1] * scale * 1.12 + 4).toFixed(1) + '" font-size="13" text-anchor="middle" font-weight="700" font-family="JetBrains Mono, monospace" fill="' + v[2] + '" opacity="' + (v[5] == null ? 1 : v[5]) + '">' + v[3] + '</text>';
    });
    return s + '</svg>';
  }

  LV.create({
    glossary: {
      'embedding': 'The learned vector for a token, read from row id of the embedding matrix E (previous lesson).',
      'permutation invariant': 'Unchanged when the inputs are shuffled. Plain attention treats its inputs as a set: shuffle the tokens and each token\'s output is exactly the same.',
      'positional encoding': 'A vector that depends only on a token\'s position (0, 1, 2, …), combined with the token embedding so the model can tell positions apart.',
      'attention': 'The transformer operation where each token scores every other token with dot products and takes a weighted mix of their values. Covered in Self-Attention (Q, K, V).',
      'sinusoidal encoding': 'The fixed positional encoding from "Attention Is All You Need" (2017): sines and cosines of the position at many different frequencies. Nothing is learned.',
      'frequency': 'How fast a wave repeats. A high-frequency dimension changes a lot from one position to the next; a low-frequency one changes slowly over hundreds of positions.',
      'learned positional embedding': 'A trainable table P of shape (max_len, d_model) — one learned row per position, exactly like the token table E but indexed by position. Used by GPT-2.',
      'context length': 'The maximum number of tokens a model can take at once. With a learned position table, it is fixed by the number of rows in P.',
      'RoPE': 'Rotary Position Embedding (Su et al., 2021): instead of adding a vector to x, rotate each pair of dimensions of every query and key by an angle proportional to the position.',
      'query': 'In attention, the vector a token uses to ask "what am I looking for?". q = x · Wq.',
      'key': 'In attention, the vector a token uses to advertise "what do I contain?". k = x · Wk. A query and key are compared with a dot product.',
      'relative position': 'The distance between two tokens (m − n), as opposed to their absolute positions m and n. Meaning usually depends on relative position.'
    },

    steps: [
      /* ======================= 1. The problem ======================= */
      {
        chapter: 'The problem',
        title: 'Embeddings carry no position',
        text: '<p>From the <i>Token Embeddings</i> lesson: each token id is swapped for its row of E. For the first three tokens of our running sentence, <span class="c-green">"the cat sat"</span>, that gives a <code>(3, 4)</code> matrix — one row per token, d_model = 4 columns.</p>' +
          '<p>Look at what is <i>not</i> in it: anything about where each token sits. Row 1 is cat\'s vector because the token is "cat", not because it is second. Put cat first or last and its row would be identical.</p>',
        scene: function (S) {
          return [
            title('E[ids] for "the cat sat" — (3, 4)'),
            S.matrix(M('Ei', 330, 150, EIDS, 'green', 'E[ids]', S1, { cell: 60, cellH: 40, rowLabelW: 50 })),
            note('Each row depends only on which token it is. Nothing here says "first", "second" or "third".', 420, 640)
          ];
        }
      },
      {
        chapter: 'The problem',
        title: 'Shuffle the words, get the same rows',
        text: '<p>Reorder the sentence to <span class="c-orange">"sat the cat"</span>. The matrix on the right has exactly the same three rows — just in a different order.</p>' +
          '<p>That alone would be fine if the next stage cared about row order. It does not, as the next step shows.</p>',
        scene: function (S) {
          var EI2 = S2.map(function (w) { return EMB[w]; });
          return [
            title('"the cat sat"  vs  "sat the cat"'),
            S.matrix(M('Ei', 60, 150, EIDS, 'green', 'the cat sat', S1, { cell: 50 })),
            S.matrix(M('Ei2', 620, 150, EI2, 'orange', 'sat the cat', S2, { cell: 50 })),
            S.arrow({ key: 'sw0', from: 'Ei[0][3]@right', to: 'Ei2[1][0]@left', tone: 'muted', gap: 8 }),
            S.arrow({ key: 'sw1', from: 'Ei[1][3]@right', to: 'Ei2[2][0]@left', tone: 'orange', gap: 8, width: 2.5 }),
            S.arrow({ key: 'sw2', from: 'Ei[2][3]@right', to: 'Ei2[0][0]@left', tone: 'muted', gap: 8 }),
            note('Same three vectors, different order. cat\'s row is [0.9, 0.1, 0.8, 0.2] in both.', 420, 640)
          ];
        }
      },
      {
        chapter: 'The problem',
        title: 'Attention cannot tell the difference',
        text: '<p><span class="term">attention</span> (built in full in <i>Self-Attention (Q, K, V)</i>) lets each token score every token with a dot product, softmax the scores, and mix. Here is what the token <span class="c-orange">cat</span> does in both orders, using the course\'s toy Wq, Wk, Wv.</p>' +
          '<p>The weights are the same numbers — ' + A1.w.join(', ') + ' — attached to the same words, just drawn in a different order. So cat\'s output is <b>identical</b>: <code>[' + fx(A1.out[0], 3) + ', ' + fx(A1.out[1], 3) + ']</code> both times.</p>' +
          '<p>Attention is <span class="term">permutation invariant</span>: it treats its input as a bag of vectors, not a sequence.</p>',
        scene: function (S) {
          return [title('Without positions: same weights, same output', 'red'), orderScene(S, A1, A2, S2, false)];
        }
      },
      {
        chapter: 'The problem',
        title: 'Why that is a disaster',
        text: '<p>Take the full sentence and swap two words: <span class="c-accent">"the cat sat on the mat"</span> versus <span class="c-red">"the mat sat on the cat"</span>. Same six tokens, opposite meaning.</p>' +
          '<p>Without position information the model sees two identical bags of vectors and must give both sentences the same internal representation. It literally cannot know who sat on whom.</p>',
        scene: function (S) {
          var a = ['the', 'cat', 'sat', 'on', 'the', 'mat'], b = ['the', 'mat', 'sat', 'on', 'the', 'cat'];
          var out = [title('Same bag of tokens, opposite meanings')];
          a.forEach(function (w, i) { out.push(S.token({ key: 'sa' + i, x: 230 + i * 108, y: 170, anchor: 'center', text: w, tone: (i === 1 || i === 5) ? 'orange' : 'accent', size: 17 })); });
          b.forEach(function (w, i) { out.push(S.token({ key: 'sb' + i, x: 230 + i * 108, y: 290, anchor: 'center', text: w, tone: (i === 1 || i === 5) ? 'orange' : 'accent', size: 17 })); });
          out.push(S.text({ key: 'la', x: 150, y: 170, anchor: 'right', text: '🐈 on the mat', size: 14, tone: 'muted' }));
          out.push(S.text({ key: 'lb', x: 150, y: 290, anchor: 'right', text: 'mat on the 🐈', size: 14, tone: 'muted' }));
          out.push(S.box({ key: 'bag', x: 500, y: 390, anchor: 'top', w: 620, h: 60, mono: true, size: 15, bold: true, tone: 'red', text: 'as a bag: {the, the, cat, sat, on, mat} — identical' }));
          return out;
        }
      },
      {
        chapter: 'The problem',
        title: 'The fix: stamp each row with its position',
        text: '<p>The solution is a <span class="term">positional encoding</span>: a vector that depends only on the <b>position</b> 0, 1, 2, …, combined with the token\'s <span class="term">embedding</span> before the first transformer layer.</p>' +
          '<p>Then "cat at position 1" and "cat at position 2" become different vectors, and attention can use the difference.</p>' +
          '<div class="note analogy">Think of numbered seats in a theatre. The audience (tokens) is the same either way, but the ticket stub — "row 1", "row 2" — tells you who sits where. The positional encoding is the ticket stub stapled to every token.</div>' +
          '<p>The rest of the lesson covers the three main ways to make that stub: <b>sinusoidal</b>, <b>learned</b>, and <b>RoPE</b>.</p>',
        scene: function (S) {
          return [
            title('token vector + position vector = input vector'),
            S.box({ key: 'f1', x: 90, y: 230, w: 220, h: 90, text: 'E[id]\nwhat the token is', tone: 'green', bold: true, size: 15 }),
            S.text({ key: 'fp', x: 345, y: 275, anchor: 'center', text: '+', size: 32, bold: true, tone: 'muted' }),
            S.box({ key: 'f2', x: 380, y: 230, w: 220, h: 90, text: 'P[pos]\nwhere it is', tone: 'purple', bold: true, size: 15 }),
            S.text({ key: 'fe', x: 635, y: 275, anchor: 'center', text: '=', size: 30, bold: true, tone: 'muted' }),
            S.box({ key: 'f3', x: 670, y: 230, w: 240, h: 90, text: 'x\nwhat + where', tone: 'accent', bold: true, size: 15, glow: true })
          ];
        }
      },

      /* ======================= 2. Adding positions ======================= */
      {
        chapter: 'Adding positions',
        title: 'Three position vectors',
        text: '<p>The course uses these toy position vectors for positions 0, 1 and 2. Stacked, they form <span class="c-purple">P</span> with shape <code>(3, 4)</code> — the same shape as <span class="c-green">E[ids]</span>, one row per position, d_model columns.</p>' +
          '<p>They are deliberately small (±0.1) so the token meaning still dominates, but different enough to tell the positions apart. We will see shortly where real models get such vectors from.</p>',
        scene: function (S) { return [title('E[ids] (3, 4) + P (3, 4) = X (3, 4)'), addScene(S, 0, null)]; }
      },
      {
        chapter: 'Adding positions',
        title: 'Row 0: "the" at position 0',
        text: '<p>Addition is element by element: the d0 of the token plus the d0 of the position, and so on. Shapes must match exactly: <code>(4,) + (4,) → (4,)</code>.</p>' +
          '<p><code>' + addLine(0) + '</code></p>' +
          '<p>"the" at position 0 is now <code>' + vecStr(X[0]) + '</code>. A "the" at any other position would get a different vector.</p>',
        scene: function (S) {
          return [title('X[0] = E[the] + P[0]'), addScene(S, 1, 0),
            S.box({ key: 'work', x: 500, y: 400, anchor: 'top', w: 820, h: 50, mono: true, bold: true, size: 15, tone: 'orange', text: addLine(0), label: 'row 0, element by element' })];
        }
      },
      {
        chapter: 'Adding positions',
        title: 'Rows 1 and 2, and the X used everywhere after',
        text: '<p>Same for the other rows:</p>' +
          '<p><code>' + addLine(1) + '</code><br><code>' + addLine(2) + '</code></p>' +
          '<p>This <span class="c-accent">X</span> is the exact matrix the <i>Self-Attention</i> lesson starts from. Whenever you see <code>X = [[0.2,0.2,0.0,0.4], …]</code> later in the course, it is token meaning plus position, added here.</p>',
        code: 'X = E[ids] + P          # (3, 4) + (3, 4) -> (3, 4)',
        scene: function (S) {
          return [title('X = E[ids] + P', 'accent'), addScene(S, 3, null),
            S.box({ key: 'work', x: 500, y: 400, anchor: 'top', w: 820, h: 50, mono: true, bold: true, size: 15, tone: 'accent', text: addLine(2), label: 'row 2' })];
        }
      },
      {
        chapter: 'Adding positions',
        title: 'Why add, not glue on extra columns?',
        text: '<p>An obvious alternative is to <b>concatenate</b>: put the 4 position numbers next to the 4 token numbers, making each row 8 wide. That works, but every weight matrix downstream would need to be twice as big.</p>' +
          '<p>Adding keeps the width at d_model. It sounds like it would scramble the two signals, but with hundreds of dimensions there is plenty of room: training learns to keep token information and position information in roughly separate directions.</p>' +
          '<div class="note warn">Adding does lose a little: E[cat] + P[1] could in principle equal E[dog] + P[2]. In practice, with d_model in the thousands, such collisions do not matter.</div>',
        scene: function (S) {
          var cat = X.map(function (row, i) { return EIDS[i].concat(P[i]); });
          return [
            title('concatenate → (3, 8)      add → (3, 4)'),
            S.matrix({ key: 'cc', x: 40, y: 150, data: cat, cell: 42, cellH: 34, gap: 4, tone: 'muted', label: 'concatenate: [E[ids] | P]', rowLabels: S1, rowLabelW: 40, digits: 1, showShape: '3 × 8  — wider everything', hl: { cols: [4, 5, 6, 7], tone: 'purple' } }),
            S.matrix(M('X', 640, 150, X, 'accent', 'add: E[ids] + P', ['0', '1', '2'], { rowLabelW: 22, showShape: '3 × 4  — same width' }))
          ];
        }
      },
      {
        chapter: 'Adding positions',
        title: 'Shuffle again: now attention notices',
        text: '<p>Rerun the shuffle test with positions added. In "sat the cat", cat now sits at position 2 and gets <code>P[2]</code> instead of <code>P[1]</code>; sat gets <code>P[0]</code>.</p>' +
          '<p>The vectors differ, so the scores differ, so the weights differ: cat now gives ' + fx(B1.w[2], 3) + ' to sat in the original order but ' + fx(B2.w[0], 3) + ' after the shuffle. Its output changes from <code>[' + fx(B1.out[0], 3) + ', ' + fx(B1.out[1], 3) + ']</code> to <code>[' + fx(B2.out[0], 3) + ', ' + fx(B2.out[1], 3) + ']</code>.</p>' +
          '<div class="note key">Position information is not a separate input to attention. It rides inside the vectors, and attention sees it through the same dot products as everything else.</div>',
        scene: function (S) {
          return [title('With positions: weights and output change', 'green'), orderScene(S, B1, B2, S2, true)];
        }
      },

      /* ======================= 3. Sinusoidal ======================= */
      {
        chapter: 'Sinusoidal encoding',
        title: 'The original recipe: sines and cosines',
        text: '<p>Where do position vectors come from? The original transformer paper (2017) used a fixed formula, the <span class="term">sinusoidal encoding</span>. Nothing is learned.</p>' +
          '<div class="formula">PE(pos, 2i) = sin(pos / 10000^(2i/d))<br>PE(pos, 2i+1) = cos(pos / 10000^(2i/d))</div>' +
          '<p>Dimensions come in pairs. Pair <i>i</i> is one sine and one cosine of the position, at a <span class="term">frequency</span> that shrinks as <i>i</i> grows. With d = 4 there are two pairs:</p>' +
          '<ul><li>pair 0 (d0, d1): 10000^0 = 1 → <code>sin(pos)</code>, <code>cos(pos)</code></li><li>pair 1 (d2, d3): 10000^(2/4) = 100 → <code>sin(pos/100)</code>, <code>cos(pos/100)</code></li></ul>',
        scene: function (S) {
          return [
            title('PE(pos) for d = 4'),
            S.box({ key: 'pair0', x: 90, y: 160, w: 380, h: 110, tone: 'orange', mono: true, size: 16, bold: true, text: 'pair 0 — fast\nd0 = sin(pos)\nd1 = cos(pos)', label: 'frequency 1' }),
            S.box({ key: 'pair1', x: 530, y: 160, w: 380, h: 110, tone: 'purple', mono: true, size: 16, bold: true, text: 'pair 1 — slow\nd2 = sin(pos / 100)\nd3 = cos(pos / 100)', label: 'frequency 1/100' }),
            S.box({ key: 'pef', x: 500, y: 360, anchor: 'top', w: 700, h: 56, tone: 'neutral', mono: true, size: 17, bold: true, text: 'PE(pos) = [sin(pos), cos(pos), sin(pos/100), cos(pos/100)]' })
          ];
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'Computing PE(1)',
        text: '<p>Plug in pos = 1 (angles in radians):</p>' +
          '<ul><li>d0 = sin(1) = ' + fx(pe(1)[0], 3) + '</li><li>d1 = cos(1) = ' + fx(pe(1)[1], 3) + '</li><li>d2 = sin(0.01) = ' + fx(pe(1)[2], 3) + '</li><li>d3 = cos(0.01) = ' + fx(pe(1)[3], 3) + '</li></ul>' +
          '<p>The fast pair has already swung a long way from PE(0) = [0, 1, 0, 1]; the slow pair has barely moved. That contrast is the whole design.</p>',
        code: 'import numpy as np\npos, d = 1, 4\ni = np.arange(d // 2)\nw = 10000 ** (-2 * i / d)        # [1.0, 0.01]\npe = np.empty(d)\npe[0::2] = np.sin(pos * w)\npe[1::2] = np.cos(pos * w)       # [0.841, 0.540, 0.010, 1.000]',
        scene: function (S) {
          return [
            title('PE(1) = [sin 1, cos 1, sin 0.01, cos 0.01]'),
            S.vector({ key: 'pe0', x: 500, y: 140, anchor: 'top', values: PE8[0], cell: 80, cellH: 40, digits: 3, tone: 'muted', label: 'PE(0)', labels: ['d0', 'd1', 'd2', 'd3'] }),
            S.vector({ key: 'pe1', x: 500, y: 260, anchor: 'top', values: PE8[1], cell: 80, cellH: 40, digits: 3, tone: 'purple', label: 'PE(1)', labels: ['d0', 'd1', 'd2', 'd3'], hl: { cells: [[0, 0], [0, 1]], tone: 'orange' }, showShape: '(4,)' }),
            note('Orange: the fast pair moved a lot between position 0 and 1. The slow pair (d2, d3) changed by only 0.01.', 420, 680)
          ];
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'Positions 0 to 7 as a table',
        text: '<p>Here is PE for positions 0–7, shape <code>(8, 4)</code>, shaded by value.</p>' +
          '<p>Read the columns. <span class="c-orange">d0 and d1</span> flicker up and down — they wrap around every 2π ≈ 6.3 positions. <span class="c-purple">d2 and d3</span> creep: d2 goes 0.00, 0.01, 0.02, … and d3 stays ≈ 1.</p>' +
          '<p>No two rows are equal, so every position has its own fingerprint.</p>',
        scene: function (S) {
          return [
            title('Sinusoidal PE, positions 0–7'),
            S.matrix({ key: 'pet', x: 330, y: 100, data: PE8, cell: 70, cellH: 34, gap: 4, tone: 'purple', heat: true, digits: 3, label: 'PE  (8 × 4)', rowLabels: [0, 1, 2, 3, 4, 5, 6, 7].map(function (i) { return 'pos ' + i; }), rowLabelW: 50, colLabels: ['d0 fast', 'd1 fast', 'd2 slow', 'd3 slow'], showShape: true, hl: { cols: [0, 1], tone: 'orange' } })
          ];
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'Four waves at two speeds',
        text: '<p>Plot each dimension against position (dots are the integer positions a real token can be at). <span class="c-orange">d0</span> and <span class="c-accent">d1</span> oscillate quickly. <span class="c-purple">d2</span> and <span class="c-green">d3</span> are so slow they look like straight lines over 20 positions — they only complete a cycle after 2π × 100 ≈ 628 positions.</p>' +
          '<p>The fast pair tells nearby positions apart; the slow pair tells far-apart positions apart, where the fast pair has wrapped around and repeated itself.</p>',
        scene: function (S) {
          return [
            title('Each pair is a wave of a different frequency'),
            S.html({ key: 'waves', x: 90, y: 90, w: 820, h: 420, html: wavesSvg(820, 380) })
          ];
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'Try it: the position clock',
        text: '<p>Each (sin, cos) pair is a point on a circle — a clock hand. Pair 0 is a fast hand that turns 1 radian (57°) per position. Pair 1 is a slow hand that turns 0.01 radian per position.</p>' +
          '<p>Drag the slider. Near positions differ mostly in the fast hand; to tell position 3 from position 3 + 63 (where the fast hand has nearly lapped itself), you need the slow hand.</p>' +
          '<div class="note analogy">Exactly like the second hand and hour hand of a clock: the second hand alone repeats every minute, but together the hands pin down the time.</div>',
        scene: function (S) {
          function dial(cx, label, col) {
            return '<g transform="translate(' + cx + ',150)"><circle r="110" fill="none" stroke="var(--border)" stroke-width="2"/>' +
              '<line x1="0" y1="-110" x2="0" y2="-98" stroke="var(--t-muted)" stroke-width="2"/>' +
              '<line class="hand" x1="0" y1="0" x2="0" y2="-95" stroke="' + col + '" stroke-width="5" stroke-linecap="round"/>' +
              '<circle r="5" fill="' + col + '"/>' +
              '<text y="140" text-anchor="middle" font-size="13" font-weight="700" fill="' + col + '">' + label + '</text></g>';
          }
          return [
            title('The sinusoidal encoding as two clock hands'),
            S.html({
              key: 'clock', x: 90, y: 80, w: 820, h: 470,
              html: '<div style="font-weight:600;font-size:14px;margin-bottom:6px">position = <span id="pv" style="font-family:JetBrains Mono,monospace">3</span></div>' +
                '<input id="ps" type="range" min="0" max="100" step="1" value="3">' +
                '<svg width="820" height="320" viewBox="0 0 820 320" style="margin-top:12px">' +
                dial(230, 'pair 0: angle = pos × 1 rad', 'var(--t-orange)') +
                dial(590, 'pair 1: angle = pos × 0.01 rad', 'var(--t-purple)') + '</svg>' +
                '<div style="font-family:JetBrains Mono,monospace;font-size:15px;text-align:center;margin-top:2px">PE = <span id="pvec"></span></div>'
            })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('clock');
          if (!el) return;
          var sl = el.querySelector('#ps'), pv = el.querySelector('#pv'), vec = el.querySelector('#pvec');
          var hands = el.querySelectorAll('.hand');
          function upd() {
            var p = parseInt(sl.value, 10);
            ctx.state.pos = p;
            pv.textContent = String(p);
            var v = pe(p);
            [[v[0], v[1]], [v[2], v[3]]].forEach(function (sc, i) {
              hands[i].setAttribute('x2', (sc[0] * 95).toFixed(1));
              hands[i].setAttribute('y2', (-sc[1] * 95).toFixed(1));
            });
            vec.textContent = '[' + v.map(function (x) { return x.toFixed(3); }).join(', ') + ']';
          }
          sl.value = String(ctx.state.pos == null ? 3 : ctx.state.pos);
          upd();
          sl.addEventListener('input', upd);
          return function () { sl.removeEventListener('input', upd); };
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'A hidden bonus: offsets are built in',
        text: '<p>Take the dot product of every pair of position vectors, <code>PE(a) · PE(b)</code>. Each (sin, cos) pair contributes <code>cos((a − b) · ω)</code>, so the result depends only on the <b>gap</b> <code>a − b</code>, never on where you are.</p>' +
          '<p>See it in the table: every diagonal is constant. <code>PE(0)·PE(1) = PE(5)·PE(6) = ' + fx(PEDOT[0][1]) + '</code>, and the main diagonal is always 2 (each vector has length √2).</p>' +
          '<p>This is why the authors chose sines: a fixed offset is the same rotation everywhere, which makes "the token 3 places back" easy to learn. <span class="term">RoPE</span> takes this idea much further.</p>',
        scene: function (S) {
          return [
            title('PE(a) · PE(b) depends only on a − b'),
            S.matrix({ key: 'pdt', x: 500, y: 90, anchor: 'top', data: PEDOT, cell: 56, cellH: 34, gap: 4, tone: 'purple', heat: true, digits: 2, label: 'PE(a) · PE(b)', rowLabels: [0, 1, 2, 3, 4, 5, 6, 7].map(function (i) { return 'a=' + i; }), rowLabelW: 40, colLabels: [0, 1, 2, 3, 4, 5, 6, 7].map(function (i) { return 'b=' + i; }), showShape: '8 × 8', hl: { cells: [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]], tone: 'orange' } })
          ];
        }
      },
      {
        chapter: 'Sinusoidal encoding',
        title: 'At real scale: many frequencies',
        text: '<p>With d = 128, there are 64 pairs, with frequencies spread geometrically from 1 down to 1/10000. The picture shows 64 positions (rows) × 128 dimensions (columns): fast stripes on the left, slow ones on the right, and every row a unique barcode.</p>' +
          '<div class="note warn">In our d = 4 toy, PE values reach ±1 while embeddings are 0–0.9, so PE would swamp the token meaning — that is why the course\'s toy P uses small ±0.1 vectors instead. In real models, d_model is large, and the original transformer also multiplied embeddings by √d_model before adding, keeping the two in balance.</div>',
        scene: function (S) {
          return [
            title('Sinusoidal PE: 64 positions × 128 dims'),
            S.html({ key: 'bigheat', x: 180, y: 80, w: 640, h: 470, html: bigHeatSvg(640, 420, 64, 128) }),
            S.text({ key: 'ax', x: 170, y: 290, anchor: 'right', w: 140, cls: 'wrap neutraltext', size: 13, text: 'position 0 at top, 63 at bottom' })
          ];
        }
      },

      /* ======================= 4. Learned positions ======================= */
      {
        chapter: 'Learned positions',
        title: 'Or just learn a table',
        text: '<p>GPT-2 and BERT skip the formula. They make a second embedding table, <span class="c-purple">P</span>, of shape <code>(max_len, d_model)</code> — one trainable row per position — and train it along with everything else. This is a <span class="term">learned positional embedding</span>.</p>' +
          '<p>It is exactly the lookup from the last lesson, indexed by <b>position</b> instead of token id: <code>P[0]</code>, <code>P[1]</code>, <code>P[2]</code>. Our toy P is such a table with max_len = 3.</p>' +
          '<div class="note scale">GPT-2: 1,024 × 768 = 786,432 position parameters, next to 38.6M for the token table.</div>',
        scene: function (S) {
          return [
            title('Two lookup tables: one by token, one by position'),
            S.matrix({ key: 'Etab', x: 40, y: 120, data: [[0.2, 0.1, 0.0, 0.3], [0.9, 0.1, 0.8, 0.2], [0.1, 0.9, 0.2, 0.7], ['⋮', '⋮', '⋮', '⋮']], cell: 50, cellH: 34, gap: 4, tone: 'green', label: 'E — by token id', rowLabels: ['1 the', '2 cat', '3 sat', '…'], rowLabelW: 50, digits: 1, showShape: '(vocab, d_model)' }),
            S.matrix(M('P', 560, 120, P, 'purple', 'P — by position (learned)', POSL, { cell: 50, showShape: '(max_len, d_model) = 3 × 4' })),
            S.text({ key: 'lq', x: 175, y: 400, anchor: 'top', text: 'E[token_id]', mono: true, size: 16, bold: true, tone: 'green', cls: 'center' }),
            S.text({ key: 'lp', x: 705, y: 400, anchor: 'top', text: 'P[position]', mono: true, size: 16, bold: true, tone: 'purple', cls: 'center' }),
            S.text({ key: 'lplus', x: 440, y: 405, anchor: 'top', text: '+', size: 26, bold: true, tone: 'muted', cls: 'center' })
          ];
        }
      },
      {
        chapter: 'Learned positions',
        title: 'The catch: no row past max_len',
        text: '<p>A learned table only has rows for positions it was built with. Our toy has P[0], P[1], P[2]. A fourth token, at position 3, has <span class="c-red">no row to look up</span> — the model simply cannot accept it.</p>' +
          '<p>That is where GPT-2\'s hard <span class="term">context length</span> of 1,024 tokens comes from. Even if you extended the table, rows beyond 1,024 would be untrained noise.</p>' +
          '<div class="note">Sinusoidal encodings can be <i>computed</i> for any position, so they have no hard limit — but in practice models still get worse on positions much longer than they were trained on.</div>',
        scene: function (S) {
          return [
            title('Position 3 does not exist in P', 'red'),
            S.matrix(M('P', 330, 120, P, 'purple', 'P — by position (learned)', POSL, { cell: 50, showShape: '3 × 4' })),
            S.box({ key: 'p3', x: 330, y: 300, w: 290, h: 44, tone: 'red', mono: true, bold: true, size: 15, text: 'pos 3 → IndexError' }),
            S.token({ key: 'tk3', x: 760, y: 322, anchor: 'center', text: 'on  (4th token)', tone: 'accent', size: 15 }),
            S.arrow({ key: 'a3', from: 'tk3@left', to: 'p3@right', tone: 'red', dashed: true, gap: 8 })
          ];
        }
      },
      {
        chapter: 'Learned positions',
        title: 'The code: two embeddings, one sum',
        text: '<p>This is almost exactly GPT-2\'s input layer. <code>torch.arange(T)</code> produces the positions <code>[0, 1, …, T−1]</code>; both tables are <code>nn.Embedding</code> lookups; the results are added.</p>' +
          '<p>Shapes: <code>tok_emb(ids)</code> is <code>(B, T, d)</code>, <code>pos_emb(pos)</code> is <code>(T, d)</code> and broadcasts across the batch, so the sum is <code>(B, T, d)</code>.</p>',
        scene: function (S) {
          return [
            title('Learned positions in PyTorch (GPT-2 style)'),
            S.code({
              key: 'cd', x: 90, y: 90, w: 820, h: 420, title: 'gpt2_input.py', lang: 'py', hl: [9, 10, 11],
              code: 'import torch, torch.nn as nn\n\nvocab, max_len, d = 50257, 1024, 768\ntok_emb = nn.Embedding(vocab, d)     # E: (50257, 768)\npos_emb = nn.Embedding(max_len, d)   # P: (1024, 768)\n\ndef embed(ids):                      # ids: (B, T)\n    B, T = ids.shape\n    assert T <= max_len, "no row for that position"\n    pos = torch.arange(T)            # [0, 1, ..., T-1]\n    return tok_emb(ids) + pos_emb(pos)   # (B, T, d)'
            })
          ];
        }
      },

      /* ======================= 5. RoPE ======================= */
      {
        chapter: 'RoPE',
        title: 'RoPE: rotate queries and keys instead',
        text: '<p>Most current LLMs (Llama, Mistral, Qwen, Gemma) use <span class="term">RoPE</span>, Rotary Position Embedding. It does <b>not</b> add anything to x. Instead, inside every attention layer, it rotates each <span class="term">query</span> and <span class="term">key</span> by an angle that depends on the token\'s position.</p>' +
          '<p>Values are left alone. Since attention only compares queries with keys (by dot product), that is the only place position needs to show up.</p>',
        scene: function (S) {
          return [
            title('RoPE lives inside attention, on q and k'),
            S.box({ key: 'rx', x: 60, y: 250, w: 140, h: 64, text: 'x = E[id]\nno position', tone: 'green', bold: true, size: 14 }),
            S.box({ key: 'rq', x: 300, y: 140, w: 130, h: 56, text: 'q = x·Wq', tone: 'purple', mono: true, bold: true, size: 14 }),
            S.box({ key: 'rk', x: 300, y: 254, w: 130, h: 56, text: 'k = x·Wk', tone: 'purple', mono: true, bold: true, size: 14 }),
            S.box({ key: 'rv', x: 300, y: 368, w: 130, h: 56, text: 'v = x·Wv', tone: 'purple', mono: true, bold: true, size: 14 }),
            S.box({ key: 'rrq', x: 530, y: 140, w: 160, h: 56, text: 'rotate by pos·θ', tone: 'orange', bold: true, size: 14, glow: true }),
            S.box({ key: 'rrk', x: 530, y: 254, w: 160, h: 56, text: 'rotate by pos·θ', tone: 'orange', bold: true, size: 14, glow: true }),
            S.box({ key: 'ratt', x: 790, y: 230, w: 150, h: 104, text: 'attention\nscores q·k\nmix v', tone: 'purple', bold: true, size: 14 }),
            S.arrow({ key: 'ra1', from: 'rx@right', to: 'rq@left', tone: 'muted', gap: 6 }),
            S.arrow({ key: 'ra2', from: 'rx@right', to: 'rk@left', tone: 'muted', gap: 6 }),
            S.arrow({ key: 'ra3', from: 'rx@right', to: 'rv@left', tone: 'muted', gap: 6 }),
            S.arrow({ key: 'ra4', from: 'rq@right', to: 'rrq@left', tone: 'muted', gap: 6 }),
            S.arrow({ key: 'ra5', from: 'rk@right', to: 'rrk@left', tone: 'muted', gap: 6 }),
            S.arrow({ key: 'ra6', from: 'rrq@right', to: 'ratt@left', tone: 'orange', gap: 6 }),
            S.arrow({ key: 'ra7', from: 'rrk@right', to: 'ratt@left', tone: 'orange', gap: 6 }),
            S.arrow({ key: 'ra8', points: ['rv@right', [740, 396], 'ratt@bottom'], tone: 'muted', gap: 6, label: 'unrotated', labelDy: 14 })
          ];
        }
      },
      {
        chapter: 'RoPE',
        title: 'One query, four positions',
        text: '<p>Take cat\'s query with no position added: <code>q = E[cat] · Wq = ' + vecStr(QC) + '</code>. With d_k = 2 it is a single pair, so we can draw it as an arrow in the plane.</p>' +
          '<p>RoPE turns it by <code>pos × θ</code>. For a 2-d head the RoPE formula gives θ = 10000^0 = <b>1 radian</b> per position. So the same query becomes four different arrows at positions 0, 1, 2, 3 — same length, different direction.</p>',
        scene: function (S) {
          var cols = ['var(--t-muted)', 'var(--t-orange)', 'var(--t-orange)', 'var(--t-orange)'];
          var vecs = [0, 1, 2, 3].map(function (m) { var v = rot(QC, m * THETA); return [v[0], v[1], cols[m], 'pos ' + m, m === 1 ? 3.5 : 2.5, m === 0 ? 1 : 0.4 + m * 0.2]; });
          return [
            title('q rotated by 0, 1, 2, 3 radians'),
            S.html({ key: 'plane', x: 70, y: 90, w: 440, h: 440, html: planeSvg(440, vecs, 110, 'rp1') }),
            S.text({ key: 'pc', x: 560, y: 190, anchor: 'tl', w: 390, cls: 'wrap neutraltext', size: 15, text: 'Grey: q at position 0 (no rotation).\nOrange: the same q at positions 1, 2, 3, each turned a further 1 rad (57°) anticlockwise.\n\nThe length never changes — rotation only encodes "where".' })
          ];
        }
      },
      {
        chapter: 'RoPE',
        title: 'The rotation, computed',
        text: '<p>Rotating a pair (a, b) by angle φ is a 2 × 2 matrix multiply:</p>' +
          '<div class="formula">[a, b] → [a·cos φ − b·sin φ,  a·sin φ + b·cos φ]</div>' +
          '<p>For cat\'s query at position 1 (φ = 1 rad, cos 1 = ' + fx(Math.cos(1), 3) + ', sin 1 = ' + fx(Math.sin(1), 3) + '):</p>' +
          '<p><code>1.7×' + fx(Math.cos(1), 3) + ' − 0.3×' + fx(Math.sin(1), 3) + ' = ' + fx(rot(QC, 1)[0], 3) + '</code><br><code>1.7×' + fx(Math.sin(1), 3) + ' + 0.3×' + fx(Math.cos(1), 3) + ' = ' + fx(rot(QC, 1)[1], 3) + '</code></p>' +
          '<p>Length before: √(1.7² + 0.3²) = ' + fx(Math.hypot(QC[0], QC[1]), 3) + '. After: ' + fx(Math.hypot(rot(QC, 1)[0], rot(QC, 1)[1]), 3) + '. Unchanged, as promised.</p>',
        scene: function (S) {
          var q1 = rot(QC, 1);
          return [
            title('q at position 1 = R(1 rad) · q'),
            S.vector({ key: 'q0', x: 70, y: 220, values: QC, cell: 70, cellH: 40, digits: 3, tone: 'purple', label: 'q  (pos 0)', showShape: '(2,)' }),
            S.matrix({ key: 'R', x: 340, y: 190, data: [[r(Math.cos(1), 3), r(-Math.sin(1), 3)], [r(Math.sin(1), 3), r(Math.cos(1), 3)]], cell: 80, cellH: 40, digits: 3, tone: 'orange', label: 'R(1) rotation', showShape: '2 × 2' }),
            S.arrow({ key: 'ra', from: 'q0@right', to: 'R@left', tone: 'muted', gap: 10 }),
            S.vector({ key: 'q1', x: 720, y: 220, values: q1.map(function (v) { return r(v, 3); }), cell: 80, cellH: 40, digits: 3, tone: 'orange', label: 'q  (pos 1)', showShape: '(2,)', cellFrom: 'R' }),
            S.arrow({ key: 'rb', from: 'R@right', to: 'q1@left', tone: 'orange', gap: 10 }),
            note('A real head with d_k = 128 has 64 such pairs, each rotated by its own angle pos × θᵢ — the same "many frequencies" idea as the sinusoidal encoding.', 400, 720)
          ];
        }
      },
      {
        chapter: 'RoPE',
        title: 'The score depends only on the distance',
        text: '<p>Now the payoff. Put cat\'s query at position m and the\'s key (<code>k = E[the] · Wk = ' + vecStr(KT) + '</code>) at position n, rotate both, and take the dot product.</p>' +
          '<p>Rotating both by the same extra angle does not change the angle <i>between</i> them, so the score only depends on <code>m − n</code>:</p>' +
          '<ul><li>m = 1, n = 0 → ' + fx(ropeScore(1, 0), 4) + '</li><li>m = 4, n = 3 → ' + fx(ropeScore(4, 3), 4) + '</li><li>m = 9, n = 8 → ' + fx(ropeScore(9, 8), 4) + '</li><li>m = 2, n = 0 → ' + fx(ropeScore(2, 0), 4) + ' (distance 2: different)</li></ul>' +
          '<div class="formula">R(m)q · R(n)k = q · R(n − m)k</div>' +
          '<p>RoPE gives attention pure <span class="term">relative position</span>: "the token one place back" scores the same wherever in the text it happens.</p>',
        scene: function (S) {
          var rows = [[1, 0], [4, 3], [9, 8], [2, 0], [5, 3]];
          var out = [title('Same distance → same score')];
          rows.forEach(function (mn, i) {
            var same = mn[0] - mn[1] === 1;
            out.push(S.box({ key: 'rs' + i, x: 140, y: 110 + i * 82, w: 720, h: 60, mono: true, size: 16, bold: true, tone: same ? 'green' : 'muted', text: 'q at m=' + mn[0] + ',  k at n=' + mn[1] + '   (m−n = ' + (mn[0] - mn[1]) + ')   →   score ' + fx(ropeScore(mn[0], mn[1]), 4) }));
          });
          return out;
        }
      },
      {
        chapter: 'RoPE',
        title: 'Try it: move the query and the key',
        text: '<p>Drag the two sliders to place cat\'s query at position m and the\'s key at position n. Both arrows rotate. Watch the score.</p>' +
          '<p>Slide both by the same amount and the score does not move at all. Change the <b>gap</b> and it does. That is the "relative" in relative position.</p>' +
          '<div class="note warn">RoPE does not make the model ignore absolute position entirely, and the score is not simply "bigger when closer" — it depends on the gap through every frequency at once. What it guarantees is that the same gap always produces the same comparison.</div>',
        scene: function (S) {
          var vecs = [[QC[0], QC[1], 'var(--t-orange)', 'q', 3.5], [KT[0] * 2, KT[1] * 2, 'var(--t-accent)', 'k', 3.5]];
          return [
            title('RoPE: the score depends only on m − n'),
            S.html({
              key: 'rope', x: 50, y: 80, w: 900, h: 480,
              html: '<div style="display:flex;gap:30px;align-items:flex-start">' + planeSvg(420, vecs, 110, 'rp2') +
                '<div style="flex:1;padding-top:20px">' +
                '<div style="font-weight:600;font-size:14px;color:var(--t-orange)">query position m = <span id="mv">1</span></div><input id="ms" type="range" min="0" max="10" step="1" value="1" style="margin:6px 0 18px">' +
                '<div style="font-weight:600;font-size:14px;color:var(--t-accent)">key position n = <span id="nv">0</span></div><input id="ns" type="range" min="0" max="10" step="1" value="0" style="margin:6px 0 24px">' +
                '<div style="font-family:JetBrains Mono,monospace;font-size:15px;line-height:1.8">m − n = <b id="gap">1</b><br>score = R(m)q · R(n)k = <b id="sc" style="color:var(--t-green)"></b></div>' +
                '<div style="font-size:12.5px;color:var(--muted);margin-top:14px">k is drawn at 2× length so it is easy to see.</div></div></div>'
            })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('rope');
          if (!el) return;
          var ms = el.querySelector('#ms'), ns = el.querySelector('#ns');
          var lines = el.querySelectorAll('line[data-v]'), texts = el.querySelectorAll('text[data-t]');
          var c = 210, sc = 110;
          function place(i, v) {
            lines[i].setAttribute('x2', (c + v[0] * sc).toFixed(1)); lines[i].setAttribute('y2', (c - v[1] * sc).toFixed(1));
            texts[i].setAttribute('x', (c + v[0] * sc * 1.12).toFixed(1)); texts[i].setAttribute('y', (c - v[1] * sc * 1.12 + 4).toFixed(1));
          }
          function upd() {
            var m = parseInt(ms.value, 10), n = parseInt(ns.value, 10);
            ctx.state.m = m; ctx.state.n = n;
            el.querySelector('#mv').textContent = m; el.querySelector('#nv').textContent = n;
            el.querySelector('#gap').textContent = m - n;
            var q = rot(QC, m * THETA), k = rot(KT, n * THETA);
            place(0, q); place(1, [k[0] * 2, k[1] * 2]);
            el.querySelector('#sc').textContent = dot(q, k).toFixed(4);
          }
          ms.value = String(ctx.state.m == null ? 1 : ctx.state.m);
          ns.value = String(ctx.state.n == null ? 0 : ctx.state.n);
          upd();
          ms.addEventListener('input', upd); ns.addEventListener('input', upd);
          return function () { ms.removeEventListener('input', upd); ns.removeEventListener('input', upd); };
        }
      },
      {
        chapter: 'RoPE',
        title: 'Why RoPE won',
        text: '<p>RoPE combines the good parts of both earlier schemes:</p>' +
          '<ul><li><b>No parameters</b> and no length table, like sinusoidal — any position can be computed.</li>' +
          '<li><b>Relative by construction</b>: q·k depends on m − n exactly, not just approximately.</li>' +
          '<li>Applied <b>in every layer</b> to q and k, so position is not diluted as x flows through the network.</li></ul>' +
          '<div class="note scale">Llama 3 uses RoPE with base 500,000 instead of 10,000, making the slowest frequencies even slower to support a 128K-token context. Tricks such as position interpolation and YaRN stretch a trained model\'s context further by rescaling those angles.</div>',
        scene: function (S) {
          return [
            title('RoPE in today\'s models'),
            S.box({ key: 'w1', x: 80, y: 140, w: 260, h: 110, text: 'no learned\nparameters', tone: 'green', bold: true, size: 17 }),
            S.box({ key: 'w2', x: 370, y: 140, w: 260, h: 110, text: 'exactly relative:\nscore(m − n)', tone: 'green', bold: true, size: 17 }),
            S.box({ key: 'w3', x: 660, y: 140, w: 260, h: 110, text: 'applied in every\nattention layer', tone: 'green', bold: true, size: 17 }),
            S.box({ key: 'w4', x: 500, y: 330, anchor: 'top', w: 700, h: 70, mono: true, size: 15, tone: 'purple', bold: true, text: 'Llama · Mistral · Qwen · Gemma · DeepSeek · GPT-NeoX' })
          ];
        }
      },

      /* ======================= 6. Putting it together ======================= */
      {
        chapter: 'Comparison',
        title: 'Three schemes side by side',
        text: '<p>All three answer the same question — "how does attention know where a token is?" — in different places:</p>' +
          '<ul><li><b>Sinusoidal</b>: a fixed vector added to x once, at the bottom.</li><li><b>Learned</b>: a trained vector added to x once, at the bottom.</li><li><b>RoPE</b>: a rotation of q and k, inside every attention layer.</li></ul>' +
          '<div class="note warn">Our toy P (±0.1) is a stand-in for a learned table, chosen so the numbers in later lessons stay readable. The attention lessons that follow add it to X exactly as shown in chapter 2.</div>',
        scene: function (S) {
          var hd = 'padding:10px 12px;font-weight:700;border-bottom:2px solid var(--border);text-align:left';
          var td = 'padding:11px 12px;border-bottom:1px solid var(--border-2)';
          function row(c) { return '<tr>' + c.map(function (x, i) { return '<td style="' + td + (i === 0 ? ';font-weight:700' : '') + '">' + x + '</td>'; }).join('') + '</tr>'; }
          return [
            title('Sinusoidal vs learned vs RoPE'),
            S.html({
              key: 'tbl', x: 60, y: 100, w: 880, h: 420,
              html: '<table style="width:100%;border-collapse:collapse;font-size:15px">' +
                '<tr><th style="' + hd + '"></th><th style="' + hd + ';color:var(--t-purple)">Sinusoidal</th><th style="' + hd + ';color:var(--t-purple)">Learned</th><th style="' + hd + ';color:var(--t-orange)">RoPE</th></tr>' +
                row(['where', 'added to x', 'added to x', 'rotates q and k']) +
                row(['when', 'once, before layer 1', 'once, before layer 1', 'every attention layer']) +
                row(['parameters', '0', 'max_len × d_model', '0']) +
                row(['longest input', 'any (degrades)', 'max_len, hard limit', 'any (degrades, extendable)']) +
                row(['relative?', 'partly, via dot products', 'only if it learns it', 'exactly']) +
                row(['used by', 'original Transformer', 'GPT-2, BERT', 'Llama, Mistral, Qwen']) +
                '</table>'
            })
          ];
        }
      },
      {
        chapter: 'Comparison',
        title: 'RoPE in code',
        text: '<p>A compact RoPE in PyTorch. Each pair of dimensions gets its own frequency <code>θᵢ = base^(−2i/d)</code>; the angle for position <i>m</i> is <code>m · θᵢ</code>; the pair is rotated with exactly the cos/sin formula from earlier.</p>' +
          '<p>It is applied to <code>q</code> and <code>k</code> right before the scores <code>q @ k.T</code> — and never to <code>v</code>.</p>',
        scene: function (S) {
          return [
            title('Rotary position embedding in PyTorch'),
            S.code({
              key: 'cd', x: 70, y: 80, w: 860, h: 470, title: 'rope.py', lang: 'py', hl: [7, 8, 9],
              code: 'import torch\n\ndef rope(x, base=10000.0):\n    # x: (T, d) queries or keys, d even\n    T, d = x.shape\n    theta = base ** (-torch.arange(0, d, 2) / d)       # (d/2,)\n    ang = torch.arange(T)[:, None] * theta[None, :]     # (T, d/2): m * theta_i\n    cos, sin = ang.cos(), ang.sin()\n    a, b = x[:, 0::2], x[:, 1::2]                       # the pairs\n    out = torch.empty_like(x)\n    out[:, 0::2] = a * cos - b * sin\n    out[:, 1::2] = a * sin + b * cos\n    return out\n\nq, k = rope(x @ Wq), rope(x @ Wk)    # v = x @ Wv is NOT rotated\nscores = q @ k.T / (q.shape[-1] ** 0.5)'
            })
          ];
        }
      },
      {
        chapter: 'Comparison',
        title: 'What attention receives',
        text: '<p>Back to the pipeline. After this lesson, the input to the first transformer layer knows both <b>what</b> each token is and <b>where</b> it is:</p>' +
          '<div class="formula">X = E[ids] + P   (3, 4)</div>' +
          '<p>— or, in a RoPE model, X = E[ids] with the position applied to q and k inside attention. Either way, the next lesson, <b>Self-Attention (Q, K, V)</b>, starts from exactly this X and turns it into queries, keys and values.</p>',
        scene: function (S) {
          var st = [['ids', 'purple'], ['E[ids]', 'green'], ['+ P', 'purple'], ['X', 'accent'], ['attention', 'purple']];
          var out = [title('ids → embeddings → + positions → attention')];
          st.forEach(function (s, i) {
            out.push(S.box({ key: 'pp' + i, x: 60 + i * 180, y: 140, w: 150, h: 64, text: s[0], tone: s[1], bold: true, size: 16, glow: i === 2 || i === 3, dim: i === 4 }));
            if (i > 0) out.push(S.arrow({ key: 'ppa' + i, from: 'pp' + (i - 1) + '@right', to: 'pp' + i + '@left', tone: 'muted', gap: 4, flow: i === 4 }));
          });
          out.push(S.matrix(M('X', 500, 280, X, 'accent', 'X — into Self-Attention', S1, { anchor: 'top', cell: 56 })));
          return out;
        }
      }
    ],

    summary: [
      'Attention compares tokens with dot products and is <b>permutation invariant</b>: without position information, "the cat sat on the mat" and "the mat sat on the cat" look identical.',
      'The fix is to give every position its own vector: <code>X = E[ids] + P</code>, element by element, keeping shape <code>(T, d_model)</code>. In our toy, that gives the X every later lesson uses.',
      '<b>Sinusoidal</b> encodings use sin/cos pairs at many frequencies: fast pairs separate neighbours, slow pairs separate distant positions, and PE(a)·PE(b) depends only on a − b.',
      '<b>Learned</b> position tables (GPT-2, BERT) are a second embedding lookup indexed by position, with a hard limit at max_len.',
      '<b>RoPE</b> rotates each (q, k) pair by pos·θ inside every attention layer, so the score depends exactly on the relative distance m − n. Most modern LLMs use it.'
    ],

    quiz: [
      {
        q: 'Without any positional information, you feed "the cat sat" and "sat the cat" into self-attention. What happens to the output vector for "cat"?',
        options: ['It is different, because cat moved from position 1 to position 2', 'It is identical — attention sees the same set of vectors and gives cat the same weights', 'It becomes zero', 'Attention throws an error'],
        answer: 1,
        why: 'Each weight depends only on the dot product of two vectors, and the vectors are the same in both orders. The same weights get attached to the same words, so the mix — cat\'s output — is identical. Attention is permutation invariant.'
      },
      {
        q: 'E[ids] has shape (5, 768). What must the shape of P be for X = E[ids] + P, and what is the shape of X?',
        options: ['P: (768,), X: (5, 1536)', 'P: (5, 768), X: (5, 768)', 'P: (5, 768), X: (5, 1536)', 'P: (1024, 768), X: (1024, 768)'],
        answer: 1,
        why: 'Addition is element by element, so P needs one d_model-long row per position: (5, 768). The result keeps the same shape. (You would slice the first 5 rows out of a (1024, 768) learned table.) Concatenation, not addition, would give 1536.'
      },
      {
        q: 'In the sinusoidal encoding, why use several frequencies instead of just sin(pos) and cos(pos)?',
        options: ['To make the vectors longer', 'A single fast wave repeats every ~6.3 positions, so far-apart positions would collide; slow waves keep them distinct', 'Because sin and cos alone are not differentiable', 'To save memory'],
        answer: 1,
        why: 'sin(pos), cos(pos) wraps around every 2π positions, so position 0 and position 63 would look almost the same. The slow pairs change gradually over hundreds or thousands of positions, so together the pairs give every position a unique fingerprint — like the hands of a clock.'
      },
      {
        q: 'A GPT-2 style model with a learned position table of 1,024 rows gets a 1,500-token prompt. What happens?',
        options: ['It works, positions beyond 1,024 reuse row 0', 'It cannot embed positions 1,024 and above — there is no row to look up — so the input must be truncated', 'It works but runs slower', 'It switches to sinusoidal encoding automatically'],
        answer: 1,
        why: 'A learned table only has rows for positions 0 … max_len − 1. That is the hard context limit. Sinusoidal and RoPE can compute an encoding for any position (though quality degrades far beyond the training length).'
      },
      {
        q: 'With RoPE, the query of token m and the key of token n are both rotated. The score R(m)q · R(n)k depends on…',
        options: ['m and n separately', 'only m − n, the distance between the tokens', 'only m', 'nothing — rotation cancels position out completely'],
        answer: 1,
        why: 'Rotating both vectors by the same extra angle leaves the angle between them unchanged, so R(m)q · R(n)k = q · R(n − m)k. Shift both tokens along the text and the score stays the same; change their gap and it changes.'
      }
    ]
  });
})();
