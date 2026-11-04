/* 02-llm / 03 — Token Embeddings
   Token id -> row lookup in the embedding matrix E (8 x 4, the shared toy E),
   the running sentence "the cat sat on the", and why similar words end up close. */

(function () {
  'use strict';

  /* ---------------- the shared toy numbers ---------------- */
  var V = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var E = [
    [0.0, 0.0, 0.0, 0.0],
    [0.2, 0.1, 0.0, 0.3],
    [0.9, 0.1, 0.8, 0.2],
    [0.1, 0.9, 0.2, 0.7],
    [0.3, 0.2, 0.1, 0.6],
    [0.8, 0.0, 0.9, 0.1],
    [0.9, 0.2, 0.7, 0.3],
    [0.1, 0.8, 0.3, 0.8]
  ];
  var IDS = [1, 2, 3, 4, 1];
  var IDS2 = [1, 6, 7, 4, 1];               /* "the dog ran on the" */

  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function cos(a, b) { return dot(a, b) / (norm(a) * norm(b)); }
  function r2(x) { return Math.round(x * 100) / 100; }
  function f2(x) { return (Math.round(x * 100) / 100).toFixed(2); }
  function f3(x) { return x.toFixed(3); }
  function oneHot(id) { var o = []; for (var i = 0; i < 8; i++) o.push(i === id ? 1 : 0); return o; }
  function dotLine(a, b) {
    return a.map(function (v, i) { return v.toFixed(1) + '×' + b[i].toFixed(1); }).join(' + ') + ' = ' + f2(dot(a, b));
  }

  /* random initial embeddings: seeded, std ~0.02 like GPT-2's init */
  var seed = 2;
  function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
  function gauss() { var u = rnd() || 1e-9, v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  var E0 = E.map(function (row) { return row.map(function () { return r2(gauss() * 0.02); }); });

  /* an example final hidden vector for the tied-output step */
  var H = [0.7, 0.1, 0.8, 0.2];
  var TIED = E.map(function (row) { return r2(dot(H, row)); });

  /* ---------------- shared geometry ---------------- */
  var ROWLBL = V.map(function (w, i) { return i + ' ' + w; });
  function Espec(x, y, extra) {
    var s = { key: 'E', x: x, y: y, data: E, cell: 52, cellH: 30, gap: 4, tone: 'purple', label: 'E — embedding matrix', showShape: '8 × 4', rowLabels: ROWLBL, rowLabelW: 70, colLabels: ['d0', 'd1', 'd2', 'd3'], digits: 2 };
    for (var k in extra) s[k] = extra[k];
    return s;
  }

  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w, x) {
    return LV.S.text({ key: 'note', x: x == null ? 500 : x, y: y, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* the 2-D "map": x = (d0 + d2)/2, y = (d1 + d3)/2 — a fixed, honest projection */
  function proj(row) { return [(row[0] + row[2]) / 2, (row[1] + row[3]) / 2]; }
  var LBLSIDE = { 0: 'r', 1: 'r', 2: 'r', 3: 'l', 4: 'r', 5: 'r', 6: 'r', 7: 'r' };
  function scatter(S, o) {
    /* o: {x, y, W, M (matrix to plot), hl (index), dimOthers, labels:bool, from} */
    var lo = -0.1, hi = 1.0, W = o.W, out = [];
    function px(v) { return o.x + (v - lo) / (hi - lo) * W; }
    function py(v) { return o.y + W - (v - lo) / (hi - lo) * W; }
    var x0 = px(0), y0 = py(0);
    out.push(S.html({
      key: 'plot', x: o.x, y: o.y, w: W, h: W,
      html: '<svg width="' + W + '" height="' + W + '" viewBox="0 0 ' + W + ' ' + W + '">' +
        '<rect x="0.5" y="0.5" width="' + (W - 1) + '" height="' + (W - 1) + '" rx="10" fill="none" stroke="var(--border)"/>' +
        '<line x1="' + (x0 - o.x) + '" y1="8" x2="' + (x0 - o.x) + '" y2="' + (W - 8) + '" stroke="var(--t-muted)" stroke-width="1.2"/>' +
        '<line x1="8" y1="' + (y0 - o.y) + '" x2="' + (W - 8) + '" y2="' + (y0 - o.y) + '" stroke="var(--t-muted)" stroke-width="1.2"/>' +
        '<text x="' + (W - 10) + '" y="' + (y0 - o.y + 16) + '" text-anchor="end" font-size="12" fill="var(--muted)" font-family="JetBrains Mono, monospace">(d0+d2)/2 →</text>' +
        '<text x="' + (x0 - o.x + 6) + '" y="20" font-size="12" fill="var(--muted)" font-family="JetBrains Mono, monospace">↑ (d1+d3)/2</text>' +
        '</svg>'
    }));
    for (var i = 0; i < 8; i++) {
      var p = proj(o.M[i]);
      var cx = px(p[0]), cy = py(p[1]);
      var isH = o.hl === i;
      var tone = isH ? 'orange' : (i === 2 || i === 5 || i === 6 ? 'accent' : (i === 3 || i === 7 ? 'green' : 'muted'));
      out.push(S.box({ key: 'dot' + i, x: cx, y: cy, w: 12, h: 12, anchor: 'center', text: '', tone: tone, style: { borderRadius: '50%', padding: '0' }, glow: isH, z: 3, allowOverlap: o.labels === false, dim: o.dimOthers && !isH && o.hl != null, tip: V[i] + '  [' + o.M[i].join(', ') + ']' }));
      if (o.labels !== false) {
        var side = LBLSIDE[i];
        out.push(S.text({ key: 'dl' + i, x: side === 'r' ? cx + 10 : cx - 10, y: cy, anchor: side === 'r' ? 'left' : 'right', text: V[i], size: 13, mono: true, bold: isH, tone: tone, z: 3, dim: o.dimOthers && !isH && o.hl != null }));
      }
    }
    return out;
  }

  /* sentence row used in chapter 1 */
  var WORDS = ['the', 'cat', 'sat', 'on', 'the'];
  function sentence(S, y, opts) {
    var out = [];
    opts = opts || {};
    for (var i = 0; i < 5; i++) {
      var x = 300 + i * 100;
      out.push(S.token({ key: 'w' + i, x: x, y: y, anchor: 'center', text: WORDS[i], tone: 'accent', size: 17, dim: opts.dim }));
      if (opts.ids) {
        out.push(S.token({ key: 'id' + i, x: x, y: y + 80, anchor: 'center', text: String(IDS[i]), tone: 'purple', size: 17, dim: opts.dim }));
        out.push(S.arrow({ key: 'wa' + i, from: 'w' + i + '@bottom', to: 'id' + i + '@top', tone: 'muted', gap: 6 }));
      }
    }
    return out;
  }

  /* chapter 2 helpers: E at a fixed place, a lookup on the left, the result on the right */
  var EX = 400, EY = 100;
  function lookupScene(S, id, extraTitle) {
    var g = S.matrixGeom(Espec(EX, EY));
    return [
      title(extraTitle),
      S.matrix(Espec(EX, EY, { hl: { rows: [id], tone: 'orange' }, focus: true })),
      S.token({ key: 'lw', x: 170, y: g.rowY(id) - 50, anchor: 'center', text: '"' + V[id] + '"', tone: 'accent', size: 18 }),
      S.token({ key: 'lid', x: 170, y: g.rowY(id), anchor: 'center', text: 'id ' + id, tone: 'purple', size: 17, glow: true }),
      S.arrow({ key: 'la0', from: 'lw@bottom', to: 'lid@top', tone: 'muted', gap: 5 }),
      S.arrow({ key: 'la1', from: 'lid@right', to: 'E.r[' + id + ']@left', tone: 'orange', gap: 8, label: 'pick row ' + id }),
      S.vector({ key: 'out', x: 770, y: g.rowY(id) - 45, values: E[id], cell: 44, cellH: 34, tone: 'green', digits: 2, label: 'E[' + id + ']  ("' + V[id] + '")', showShape: '(4,)', cellFrom: 'E[' + id + '][0]' }),
      S.arrow({ key: 'la2', from: 'E[' + id + '][3]@right', to: 'out@left', tone: 'green', gap: 8, flow: true })
    ];
  }

  /* chapter 3: the sentence matrix X */
  var GX = { key: 'X', x: 640, y: 120, data: IDS.map(function (i) { return E[i]; }), cell: 52, cellH: 34, gap: 4, tone: 'green', label: 'X — the sentence, embedded', showShape: '5 × 4', rowLabels: ['0 the', '1 cat', '2 sat', '3 on', '4 the'], rowLabelW: 64, colLabels: ['d0', 'd1', 'd2', 'd3'], digits: 2 };
  function Xspec(extra) { var s = {}, k; for (k in GX) s[k] = GX[k]; for (k in extra) s[k] = extra[k]; return s; }

  /* chapter 4: three vectors to compare */
  function vecRow(S, key, id, y, tone, extra) {
    var s = { key: key, x: 90, y: y, values: E[id], cell: 52, cellH: 34, tone: tone, digits: 2, label: V[id] + '  (E[' + id + '])', labels: ['d0', 'd1', 'd2', 'd3'] };
    for (var k in extra) s[k] = extra[k];
    return S.vector(s);
  }

  LV.create({
    glossary: {
      'token id': 'The integer the tokenizer assigns to a token. It is a position in the vocabulary list, nothing more — the number itself carries no meaning.',
      'vocabulary': 'The fixed list of every token the model knows. Our toy vocabulary has 8 tokens; real models have 50,000–260,000.',
      'one-hot vector': 'A vector as long as the vocabulary, all zeros except a single 1 at the token id. It names a token but says nothing about what it means.',
      'embedding': 'A short, dense list of real numbers that stands for one token. Tokens with similar meanings get similar lists.',
      'embedding matrix': 'The learned table E with one row per vocabulary token. Shape (vocab_size, d_model). Looking up row i gives the embedding of token i.',
      'd_model': 'The length of every embedding vector — the width of the model. 4 in our toy, 768 in GPT-2 small, 4096 in Llama 3 8B.',
      'lookup': 'Selecting a row of a matrix by its index: E[2] is row 2. It gives exactly the same answer as multiplying a one-hot vector by E, without the multiplications.',
      'dot product': 'Multiply two vectors position by position and add the results. Large when the vectors point the same way and are long.',
      'cosine similarity': 'The dot product divided by both lengths: a·b / (|a| |b|). It ignores length and measures only direction: 1 = same direction, 0 = unrelated, −1 = opposite.',
      'batch': 'Several sequences processed together in one go. A batch of B sentences of T tokens has ids of shape (B, T).',
      'gradient': 'For each parameter, how much the loss would change if that parameter were nudged. Training moves each parameter a little against its gradient.',
      'distributional hypothesis': '"You shall know a word by the company it keeps." Words that appear in similar contexts tend to have similar meanings.',
      'weight tying': 'Reusing the embedding matrix E as the output layer: the final hidden vector is dot-producted with every row of E to give one logit per token.',
      'logit': 'A raw, unnormalised score for one vocabulary token. Softmax turns the logits into probabilities.'
    },

    steps: [
      /* ======================= 1. Why vectors ======================= */
      {
        chapter: 'Why vectors?',
        title: 'Where we left off: five token ids',
        text: '<p>The <i>Tokenization</i> lesson ended with the running sentence <span class="c-accent">"the cat sat on the"</span> cut into five tokens and turned into five <span class="term">token id</span>s: <code>[1, 2, 3, 4, 1]</code>.</p>' +
          '<p>Those ids are what enters the model. But a neural network does arithmetic — it multiplies and adds. This lesson is about the very first thing the model does with the ids: swap each one for a list of numbers it can actually compute with.</p>' +
          '<div class="note">Our toy <span class="term">vocabulary</span> has 8 tokens: <code>0 &lt;eos&gt;, 1 the, 2 cat, 3 sat, 4 on, 5 mat, 6 dog, 7 ran</code>. "the" appears twice, so id 1 appears twice.</div>',
        scene: function (S) {
          return [
            title('"the cat sat on the" → [1, 2, 3, 4, 1]'),
            sentence(S, 170, { ids: true }),
            S.text({ key: 'lt', x: 200, y: 170, anchor: 'right', text: 'tokens', size: 14, tone: 'accent', bold: true }),
            S.text({ key: 'li', x: 200, y: 250, anchor: 'right', text: 'ids', size: 14, tone: 'purple', bold: true }),
            note('The model never sees the letters c-a-t. It only ever receives the integer 2. Everything it learns about "cat" has to be attached to that integer somehow.', 380, 700)
          ];
        }
      },
      {
        chapter: 'Why vectors?',
        title: 'An id is a name tag, not a meaning',
        text: '<p>Lay the 8 ids out on a number line. If we fed the raw id into the network as a number, it would treat <span class="c-orange">cat (2)</span> and <span class="c-orange">sat (3)</span> as near neighbours and <span class="c-orange">cat (2)</span> and <span class="c-orange">dog (6)</span> as far apart.</p>' +
          '<p>That is exactly backwards. The ids were handed out by the tokenizer in whatever order it found tokens — they are like seat numbers, not descriptions. Arithmetic on them is meaningless: "cat + 1 = sat" means nothing.</p>',
        scene: function (S) {
          var out = [title('Ids are arbitrary — their distances mean nothing')];
          out.push(S.html({
            key: 'nl', x: 100, y: 330, w: 800, h: 44,
            html: '<svg width="800" height="44" viewBox="0 0 800 44"><line x1="20" y1="10" x2="780" y2="10" stroke="var(--t-muted)" stroke-width="2"/>' +
              [0, 1, 2, 3, 4, 5, 6, 7].map(function (i) { var x = 50 + i * 100; return '<line x1="' + x + '" y1="3" x2="' + x + '" y2="17" stroke="var(--t-muted)" stroke-width="2"/><text x="' + x + '" y="38" text-anchor="middle" font-size="14" font-family="JetBrains Mono, monospace" fill="var(--muted)">' + i + '</text>'; }).join('') +
              '</svg>'
          }));
          for (var i = 0; i < 8; i++) {
            var on = i === 2 || i === 3 || i === 6;
            out.push(S.token({ key: 'nw' + i, x: 150 + i * 100, y: 305, anchor: 'center', text: V[i], tone: on ? 'orange' : 'muted', size: 15 }));
          }
          out.push(S.arrow({ key: 'n23', points: ['nw2@top', [350, 250], [450, 250], 'nw3@top'], tone: 'red', label: '1 apart — unrelated', labelDy: -12, gap: 4 }));
          out.push(S.arrow({ key: 'n26', points: ['nw2@top', [350, 160], [750, 160], 'nw6@top'], tone: 'red', label: '4 apart — closely related', labelDy: -12, gap: 4 }));
          out.push(note('If ids were used as numbers, the model would believe the opposite of the truth. We need a representation where closeness means similar meaning.', 420, 700));
          return out;
        }
      },
      {
        chapter: 'Why vectors?',
        title: 'One-hot vectors fix order, not meaning',
        text: '<p>A first fix: a <span class="term">one-hot vector</span>. Make a vector as long as the vocabulary (8), all zeros, with a single 1 at the token id. Now no token is "bigger" than another.</p>' +
          '<p>But look at the <span class="term">dot product</span>s (the similarity measure from the <i>Vectors &amp; the Dot Product</i> lesson): <code>cat · dog = 0</code> and <code>cat · sat = 0</code>. Every pair of different one-hots scores exactly 0. cat is precisely as unlike dog as it is unlike sat.</p>' +
          '<div class="note scale">A one-hot for a real vocabulary of 128,000 tokens is 128,000 numbers, 127,999 of them zero. Huge, wasteful, and still says nothing about meaning.</div>',
        scene: function (S) {
          var lbl = V.slice();
          return [
            title('One-hot: honest about identity, silent about meaning'),
            S.vector({ key: 'oh2', x: 500, y: 100, anchor: 'top', values: oneHot(2), cell: 50, cellH: 34, tone: 'accent', label: 'cat (id 2)', labels: lbl, hl: { cells: [[0, 2]], tone: 'orange' }, showShape: '(8,)' }),
            S.vector({ key: 'oh6', x: 500, y: 220, anchor: 'top', values: oneHot(6), cell: 50, cellH: 34, tone: 'accent', label: 'dog (id 6)', labels: lbl, hl: { cells: [[0, 6]], tone: 'orange' }, showShape: '(8,)' }),
            S.vector({ key: 'oh3', x: 500, y: 340, anchor: 'top', values: oneHot(3), cell: 50, cellH: 34, tone: 'accent', label: 'sat (id 3)', labels: lbl, hl: { cells: [[0, 3]], tone: 'orange' }, showShape: '(8,)' }),
            S.box({ key: 'ohd', x: 500, y: 480, anchor: 'top', w: 520, h: 48, mono: true, size: 15, bold: true, tone: 'red', text: 'cat · dog = 0        cat · sat = 0' })
          ];
        }
      },
      {
        chapter: 'Why vectors?',
        title: 'What we want: a short list of meaningful numbers',
        text: '<p>What we actually want is an <span class="term">embedding</span>: for each token, a short list of ordinary real numbers, chosen so that tokens with similar meanings get similar lists.</p>' +
          '<p>In our toy every token gets <b>4</b> numbers — <span class="term">d_model</span> = 4. Look at the three rows: <span class="c-orange">cat</span> and <span class="c-orange">dog</span> are nearly the same list; <span class="c-green">sat</span> looks completely different.</p>' +
          '<div class="note analogy">Think of map coordinates. "Paris" is not a meaning, but (48.9° N, 2.4° E) puts it right next to Versailles and far from Tokyo. An embedding gives every token coordinates in a 4-dimensional "meaning space".</div>',
        scene: function (S) {
          return [
            title('cat, dog and sat as 4-number embeddings'),
            vecRow(S, 'vc', 2, 110, 'orange'),
            vecRow(S, 'vd', 6, 230, 'orange'),
            vecRow(S, 'vs', 3, 350, 'green'),
            S.text({ key: 'c1', x: 420, y: 205, anchor: 'left', w: 500, cls: 'wrap neutraltext', size: 15, text: 'cat and dog: big in d0 and d2, small in d1 and d3 — almost the same list.' }),
            S.text({ key: 'c2', x: 420, y: 395, anchor: 'left', w: 500, cls: 'wrap neutraltext', size: 15, text: 'sat: the opposite pattern — big in d1 and d3.' }),
            note('8 numbers per token became 4, and now the numbers carry meaning. Where do these lists come from? A table.', 490, 720)
          ];
        }
      },

      /* ======================= 2. The lookup table ======================= */
      {
        chapter: 'The lookup table',
        title: 'The embedding matrix E',
        text: '<p>Stack one embedding per vocabulary token and you get the <span class="term">embedding matrix</span> <span class="c-purple">E</span>. Row <i>i</i> is the embedding of token <i>i</i>.</p>' +
          '<p>Shape: <code>(vocab_size, d_model) = (8, 4)</code>. 8 rows because there are 8 tokens; 4 columns because each embedding has 4 numbers. That is 32 numbers in total.</p>' +
          '<p>It is coloured <span class="c-purple">purple</span> because these are <b>learned parameters</b> — weights of the model, adjusted during training like any other weight.</p>',
        scene: function (S) {
          return [
            title('E: one row per token, d_model columns'),
            S.matrix(Espec(EX, EY)),
            S.text({ key: 'eside', x: 740, y: 230, anchor: 'left', w: 230, cls: 'wrap neutraltext', size: 14, text: 'rows = vocabulary (8)\ncolumns = d_model (4)\n\n8 × 4 = 32 learned numbers' }),
            S.text({ key: 'eleft', x: 360, y: 280, anchor: 'right', w: 300, cls: 'wrap neutraltext', size: 14, text: 'Row 0 (<eos>) is all zeros in our toy, just to keep it recognisable.' })
          ];
        }
      },
      {
        chapter: 'The lookup table',
        title: 'Looking up "cat": take row 2',
        text: '<p>To embed <span class="c-accent">"cat"</span>, take its id, <b>2</b>, and read <span class="c-orange">row 2</span> of E. That row is copied out as the <span class="c-green">embedding of cat</span>.</p>' +
          '<p>That is the whole operation: a <span class="term">lookup</span>. No multiplication, no addition. <code>(8, 4)</code> table, index 2 → a <code>(4,)</code> vector.</p>',
        code: 'E[2]          # -> [0.9, 0.1, 0.8, 0.2]',
        scene: function (S) { return lookupScene(S, 2, 'Embedding "cat" = row 2 of E'); }
      },
      {
        chapter: 'The lookup table',
        title: 'Same table, another token: "dog" is row 6',
        text: '<p>Change the id to <b>6</b> and the highlight slides down to <span class="c-orange">row 6</span>. Out comes <code>[0.9, 0.2, 0.7, 0.3]</code> — numerically very close to cat\'s <code>[0.9, 0.1, 0.8, 0.2]</code>.</p>' +
          '<p>The table does not "know" anything; it just stores one row per token. All the meaning is in what values those rows hold, and training is what puts them there (chapter 5).</p>',
        code: 'E[6]          # -> [0.9, 0.2, 0.7, 0.3]',
        scene: function (S) { return lookupScene(S, 6, 'Embedding "dog" = row 6 of E'); }
      },
      {
        chapter: 'The lookup table',
        title: 'The same thing, written as a matrix multiply',
        text: '<p>There is a second way to say "take row 2": multiply the <span class="c-accent">one-hot vector</span> for cat by E.</p>' +
          '<p>Shapes: <code>(1, 8) · (8, 4) → (1, 4)</code>. The inner 8s match — one one-hot slot per row of E — and the result has 4 numbers, one per column of E.</p>' +
          '<p>Why bother? Because it shows the lookup is an ordinary linear layer, so it can be trained with the same gradient machinery as every other weight.</p>',
        scene: function (S) {
          return [
            title('one-hot(cat) · E = ?'),
            S.vector({ key: 'oh', x: 40, y: 250, values: oneHot(2), cell: 30, cellH: 30, gap: 4, tone: 'accent', label: 'one-hot(cat)', labels: ['0', '1', '2', '3', '4', '5', '6', '7'], showShape: '1 × 8' }),
            S.text({ key: 'mul', x: 360, y: 290, anchor: 'center', text: '·', size: 32, bold: true, tone: 'muted' }),
            S.matrix(Espec(EX, EY)),
            S.text({ key: 'eqs', x: 735, y: 290, anchor: 'center', text: '=', size: 28, bold: true, tone: 'muted' }),
            S.vector({ key: 'res', x: 770, y: 250, values: ['', '', '', ''], cell: 44, cellH: 34, tone: 'green', label: 'result', showShape: '1 × 4' })
          ];
        }
      },
      {
        chapter: 'The lookup table',
        title: 'Column 0: seven zeros and one 0.9',
        text: '<p>Result cell 0 is the dot product of the one-hot with <span class="c-orange">column 0</span> of E. Seven of the eight one-hot entries are 0, so seven of the eight products vanish.</p>' +
          '<p>Only the 1 in slot 2 survives, and it multiplies <code>E[2][0] = 0.9</code>. So the result is <b>0.9</b> — exactly the first number of row 2.</p>',
        scene: function (S) {
          var col = E.map(function (r) { return r[0]; });
          var line = oneHot(2).map(function (v, i) { return v + '×' + col[i].toFixed(1); }).join(' + ') + ' = 0.9';
          return [
            title('result[0] = one-hot · column 0 of E'),
            S.vector({ key: 'oh', x: 40, y: 250, values: oneHot(2), cell: 30, cellH: 30, gap: 4, tone: 'accent', label: 'one-hot(cat)', labels: ['0', '1', '2', '3', '4', '5', '6', '7'], showShape: '1 × 8', hl: { cells: [[0, 2]], tone: 'orange' } }),
            S.text({ key: 'mul', x: 360, y: 290, anchor: 'center', text: '·', size: 32, bold: true, tone: 'muted' }),
            S.matrix(Espec(EX, EY, { hl: [{ cols: [0], tone: 'muted' }, { cells: [[2, 0]], tone: 'orange' }], focus: true })),
            S.text({ key: 'eqs', x: 735, y: 290, anchor: 'center', text: '=', size: 28, bold: true, tone: 'muted' }),
            S.vector({ key: 'res', x: 770, y: 250, values: [0.9, '', '', ''], cell: 44, cellH: 34, tone: 'green', label: 'result', showShape: '1 × 4', digits: 2, hl: { cells: [[0, 0]], tone: 'orange' }, cellFrom: 'work' }),
            S.box({ key: 'work', x: 500, y: 470, anchor: 'top', w: 900, h: 50, mono: true, size: 14, bold: true, tone: 'orange', text: line, label: 'one-hot · column 0, written out' })
          ];
        }
      },
      {
        chapter: 'The lookup table',
        title: 'The product is exactly row 2',
        text: '<p>Do the same for columns 1, 2 and 3 and every time only row 2 survives. The result is <code>[0.9, 0.1, 0.8, 0.2]</code> — identical to <code>E[2]</code>.</p>' +
          '<p>So "multiply by a one-hot" and "look up a row" are the same function. Frameworks always do the lookup, because it skips 7 out of every 8 multiplications (for a real vocabulary, 127,999 out of 128,000).</p>' +
          '<div class="note key">An embedding layer is a linear layer whose input is a one-hot vector — implemented as a cheap row lookup.</div>',
        scene: function (S) {
          return [
            title('one-hot(cat) · E = E[2]', 'green'),
            S.vector({ key: 'oh', x: 40, y: 250, values: oneHot(2), cell: 30, cellH: 30, gap: 4, tone: 'accent', label: 'one-hot(cat)', labels: ['0', '1', '2', '3', '4', '5', '6', '7'], showShape: '1 × 8', hl: { cells: [[0, 2]], tone: 'orange' } }),
            S.text({ key: 'mul', x: 360, y: 290, anchor: 'center', text: '·', size: 32, bold: true, tone: 'muted' }),
            S.matrix(Espec(EX, EY, { hl: { rows: [2], tone: 'orange' }, focus: true })),
            S.text({ key: 'eqs', x: 735, y: 290, anchor: 'center', text: '=', size: 28, bold: true, tone: 'muted' }),
            S.vector({ key: 'res', x: 770, y: 250, values: E[2], cell: 44, cellH: 34, tone: 'green', label: 'result = E[2]', showShape: '1 × 4', digits: 2, cellFrom: 'E[2][0]' }),
            S.box({ key: 'work', x: 500, y: 470, anchor: 'top', w: 900, h: 50, mono: true, size: 14, bold: true, tone: 'green', text: 'every column: only the 1 in slot 2 survives → result = row 2 of E', label: 'columns 0–3' })
          ];
        }
      },

      /* ======================= 3. A whole sentence ======================= */
      {
        chapter: 'A whole sentence',
        title: 'Five ids pick five rows',
        text: '<p>Now the whole sentence. Each of the five ids <code>[1, 2, 3, 4, 1]</code> picks its row of <span class="c-purple">E</span>, and the rows are stacked in sentence order into a new matrix <span class="c-green">X</span>.</p>' +
          '<p>Follow the arrows: row 1 (the) is used <b>twice</b> — once for position 0 and once for position 4. Rows 0, 5, 6 and 7 are not used by this sentence at all.</p>',
        scene: function (S) {
          var out = [title('E[[1, 2, 3, 4, 1]] → X')];
          out.push(S.matrix(Espec(60, 100, { hl: { rows: [1, 2, 3, 4], tone: 'orange' }, focus: true })));
          out.push(S.matrix(Xspec({ stagger: 60, cellFrom: 'E' })));
          for (var i = 0; i < 5; i++) {
            out.push(S.arrow({ key: 'xa' + i, from: 'E[' + IDS[i] + '][3]@right', to: 'X.r[' + i + ']@left', tone: 'orange', gap: 6, flow: true, delay: i * 120 }));
          }
          return out;
        }
      },
      {
        chapter: 'A whole sentence',
        title: 'Shapes: (5,) ids in, (5, 4) out',
        text: '<p>The result <span class="c-green">X</span> has one row per <b>position</b> in the sentence and one column per embedding dimension.</p>' +
          '<div class="formula">ids (5,)  →  X = E[ids]  (5, 4)</div>' +
          '<p>In general: <code>T</code> tokens in, a <code>(T, d_model)</code> matrix out. Every later part of the transformer works on this matrix — attention, feed-forward layers, all of it.</p>' +
          '<div class="note">E is indexed by <b>token id</b> (8 rows, one per vocabulary entry). X is indexed by <b>position</b> (5 rows, one per token in this sentence). Same row contents, different meaning of "row".</div>',
        code: 'ids = [1, 2, 3, 4, 1]\nX = E[ids]        # fancy indexing: shape (5, 4)',
        scene: function (S) {
          return [
            title('X has one row per position'),
            S.matrix(Espec(60, 100, { dim: false })),
            S.vector({ key: 'idv', x: 500, y: 140, anchor: 'top', values: IDS, cell: 34, cellH: 32, tone: 'purple', label: 'ids', showShape: '(5,)', vertical: true }),
            S.arrow({ key: 'ix1', from: 'idv@right', to: 'X@left', tone: 'green', label: 'E[ids]', gap: 10 }),
            S.matrix(Xspec({})),
            S.text({ key: 'xs', x: 805, y: 380, anchor: 'top', w: 330, cls: 'wrap center neutraltext', size: 14, text: 'rows = positions 0–4 (T = 5)\ncolumns = d_model (4)' })
          ];
        }
      },
      {
        chapter: 'A whole sentence',
        title: 'The same token always gets the same vector',
        text: '<p>Positions <span class="c-orange">0 and 4</span> are both "the", so they got the same row of E — and are now <b>identical</b>: <code>[0.2, 0.1, 0.0, 0.3]</code> twice.</p>' +
          '<div class="note warn">An embedding is a fixed lookup. It is the same whether the word comes first or last, and the same whether "bank" means a river bank or a money bank. Two things are missing: <b>where</b> the token is (the next lesson, <i>Positional Encoding</i>) and <b>what surrounds it</b> (the job of attention, in <i>Self-Attention</i>).</div>',
        scene: function (S) {
          return [
            title('Position 0 and position 4 are indistinguishable'),
            S.matrix(Espec(60, 100, { hl: { rows: [1], tone: 'orange' }, focus: true })),
            S.matrix(Xspec({ hl: { rows: [0, 4], tone: 'orange' }, focus: true })),
            S.arrow({ key: 'xa0', from: 'E[1][3]@right', to: 'X.r[0]@left', tone: 'orange', gap: 6 }),
            S.arrow({ key: 'xa4', from: 'E[1][3]@right', to: 'X.r[4]@left', tone: 'orange', gap: 6 }),
            S.text({ key: 'xs', x: 805, y: 380, anchor: 'top', w: 330, cls: 'wrap center neutraltext', size: 14, text: 'row 0 == row 4\nthe model cannot yet tell first "the" from last "the"' })
          ];
        }
      },
      {
        chapter: 'A whole sentence',
        title: 'Batches add one more dimension',
        text: '<p>Models process several sentences at once — a <span class="term">batch</span>. Here a second sentence, <span class="c-accent">"the dog ran on the"</span> (ids <code>[1, 6, 7, 4, 1]</code>), rides along.</p>' +
          '<p>The lookup works element-wise on the whole id grid, so the shapes just gain a leading <code>B</code>:</p>' +
          '<div class="formula">ids (B, T) = (2, 5)  →  E[ids]  (B, T, d_model) = (2, 5, 4)</div>' +
          '<div class="note scale">A real training batch might be (B, T) = (512, 4096) ids → (512, 4096, 4096) numbers: about 8.6 billion values, just for the embeddings of one batch.</div>',
        scene: function (S) {
          var X2 = IDS2.map(function (i) { return E[i]; });
          return [
            title('(2, 5) ids → (2, 5, 4) embeddings'),
            S.matrix({ key: 'idm', x: 30, y: 230, data: [IDS, IDS2], cell: 34, cellH: 34, tone: 'purple', label: 'ids  (B, T)', showShape: '2 × 5', rowLabels: ['s0', 's1'], rowLabelW: 30 }),
            S.arrow({ key: 'bx', from: 'idm@right', to: 'X@left', tone: 'green', label: 'E[ids]', gap: 8, labelDy: -14 }),
            S.matrix(Xspec({ x: 330, y: 150, label: 's0: the cat sat on the', showShape: '5 × 4' })),
            S.matrix({ key: 'X2', x: 660, y: 150, data: X2, cell: 52, cellH: 34, gap: 4, tone: 'green', label: 's1: the dog ran on the', digits: 2, rowLabels: ['0 the', '1 dog', '2 ran', '3 on', '4 the'], rowLabelW: 64, colLabels: ['d0', 'd1', 'd2', 'd3'], showShape: '5 × 4' }),
            S.box({ key: 'bt', x: 645, y: 400, anchor: 'top', w: 600, h: 44, mono: true, bold: true, size: 15, tone: 'green', text: 'stacked together: shape (B, T, d_model) = (2, 5, 4)' })
          ];
        }
      },

      /* ======================= 4. Similarity ======================= */
      {
        chapter: 'Measuring similarity',
        title: 'cat · dog: a big dot product',
        text: '<p>How do we check that cat and dog really are "close"? Use the <span class="term">dot product</span> from the <i>Vectors &amp; the Dot Product</i> lesson: multiply the two embeddings position by position and add.</p>' +
          '<p><code>' + dotLine(E[2], E[6]) + '</code></p>' +
          '<p>Both vectors are large in d0 and d2 at the same time, so those products are big and the sum is big.</p>',
        scene: function (S) {
          return [
            title('cat · dog = ' + f2(dot(E[2], E[6]))),
            vecRow(S, 'vc', 2, 130, 'orange', { hl: { cells: [[0, 0], [0, 2]], tone: 'orange' } }),
            vecRow(S, 'vd', 6, 250, 'orange', { hl: { cells: [[0, 0], [0, 2]], tone: 'orange' } }),
            vecRow(S, 'vs', 3, 370, 'green', { dim: true, opacity: 0.35 }),
            S.box({ key: 'dw', x: 680, y: 210, anchor: 'center', w: 500, h: 56, mono: true, size: 15, bold: true, tone: 'orange', text: dotLine(E[2], E[6]), label: 'cat · dog' })
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'cat · sat: a small dot product',
        text: '<p>Now <span class="c-orange">cat</span> against <span class="c-green">sat</span>:</p>' +
          '<p><code>' + dotLine(E[2], E[3]) + '</code></p>' +
          '<p>Where cat is big (d0, d2), sat is small, and the other way round. Every product is small, so the sum is small: <b>' + f2(dot(E[2], E[3])) + '</b> against <b>' + f2(dot(E[2], E[6])) + '</b> for dog.</p>',
        scene: function (S) {
          return [
            title('cat · sat = ' + f2(dot(E[2], E[3]))),
            vecRow(S, 'vc', 2, 130, 'orange'),
            vecRow(S, 'vd', 6, 250, 'orange', { dim: true, opacity: 0.35 }),
            vecRow(S, 'vs', 3, 370, 'green'),
            S.box({ key: 'dw', x: 680, y: 210, anchor: 'center', w: 500, h: 56, mono: true, size: 15, bold: true, tone: 'muted', text: dotLine(E[2], E[6]), label: 'cat · dog', dim: true }),
            S.box({ key: 'dw2', x: 680, y: 330, anchor: 'center', w: 500, h: 56, mono: true, size: 15, bold: true, tone: 'green', text: dotLine(E[2], E[3]), label: 'cat · sat' })
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'The catch: length gets in the way',
        text: '<p>The dot product rewards vectors for being <b>long</b>, not just for pointing the same way. Compare <span class="c-orange">the · on</span> with cat · sat:</p>' +
          '<p><code>the · on = ' + dotLine(E[1], E[4]).split(' = ')[0] + ' = ' + f2(dot(E[1], E[4])) + '</code></p>' +
          '<p>That is <i>smaller</i> than cat · sat (' + f2(dot(E[2], E[3])) + '), yet "the" and "on" have almost the same pattern — both lean towards d3. They just have short vectors: <code>|the| = ' + f3(norm(E[1])) + '</code>, <code>|on| = ' + f3(norm(E[4])) + '</code>, versus <code>|cat| = ' + f3(norm(E[2])) + '</code>.</p>',
        scene: function (S) {
          var ws = [1, 4, 2, 3];
          return [
            title('Raw dot products mix up direction and length'),
            S.bars({ key: 'nb', x: 80, y: 120, w: 360, h: 260, values: ws.map(function (i) { return r2(norm(E[i]) * 1000) / 1000; }), labels: ws.map(function (i) { return V[i]; }), max: 1.4, tone: 'purple', digits: 3, label: 'vector length |v|', hl: [0, 1] }),
            S.box({ key: 'dw', x: 720, y: 190, anchor: 'center', w: 420, h: 56, mono: true, size: 15, bold: true, tone: 'orange', text: 'the · on = ' + f2(dot(E[1], E[4])), label: 'similar pattern, short vectors' }),
            S.box({ key: 'dw2', x: 720, y: 320, anchor: 'center', w: 420, h: 56, mono: true, size: 15, bold: true, tone: 'green', text: 'cat · sat = ' + f2(dot(E[2], E[3])), label: 'different pattern, long vectors' }),
            note('A fair similarity score should ignore length and only ask: do the two vectors point the same way?', 470, 720)
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Cosine similarity: divide out the lengths',
        text: '<p><span class="term">cosine similarity</span> divides the dot product by both lengths. What is left is the cosine of the angle between the vectors: <b>1</b> = same direction, <b>0</b> = unrelated, <b>−1</b> = opposite.</p>' +
          '<div class="formula">cos(a, b) = a · b / (|a| · |b|)</div>' +
          '<p>Now <span class="c-orange">the ~ on</span> scores ' + f3(cos(E[1], E[4])) + ' — almost the same direction — while cat ~ sat drops to ' + f3(cos(E[2], E[3])) + '. cat ~ dog and cat ~ mat are both near 1.</p>',
        code: 'import numpy as np\ndef cosine(a, b):\n    na = np.linalg.norm(a)\n    nb = np.linalg.norm(b)\n    return a @ b / (na * nb)\n\n# cat ~ dog\ncosine(E[2], E[6])   # -> ' + f3(cos(E[2], E[6])),
        scene: function (S) {
          var pairs = [[2, 6], [2, 5], [1, 4], [3, 7], [2, 3]];
          var out = [title('cos(a, b) = a·b / (|a| |b|)')];
          pairs.forEach(function (p, i) {
            var y = 110 + i * 82;
            var c = cos(E[p[0]], E[p[1]]);
            out.push(S.box({
              key: 'cp' + i, x: 70, y: y, w: 860, h: 60, mono: true, size: 15, tone: c > 0.9 ? 'green' : 'red', bold: true,
              text: V[p[0]] + ' ~ ' + V[p[1]] + ':   ' + f2(dot(E[p[0]], E[p[1]])) + ' / (' + f3(norm(E[p[0]])) + ' × ' + f3(norm(E[p[1]])) + ')  =  ' + f3(c)
            }));
          });
          return out;
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'A map of the vocabulary',
        text: '<p>We cannot draw 4 dimensions, but we can squash them into 2: plot each token at <code>x = (d0 + d2) / 2</code>, <code>y = (d1 + d3) / 2</code>.</p>' +
          '<p>The clusters jump out. <span class="c-accent">cat, dog and mat</span> sit together bottom-right; <span class="c-green">sat and ran</span> sit together at the top. The small words <i>the</i> and <i>on</i> are near the middle, and the all-zero &lt;eos&gt; is at the origin.</p>' +
          '<div class="note scale">Real embeddings have hundreds or thousands of dimensions. People visualise them with projections like PCA, t-SNE or UMAP — the same idea, with a cleverer choice of the two axes.</div>',
        scene: function (S) {
          return [
            title('Similar meaning → nearby points'),
            S.matrix(Espec(40, 120, { cell: 46, digits: 1 })),
            scatter(S, { x: 560, y: 110, W: 400, M: E })
          ];
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Try it: nearest neighbours of any token',
        text: '<p>Pick a token. The bars show its <span class="term">cosine similarity</span> to every other token, and the map highlights it.</p>' +
          '<p>Try <b>cat</b>: dog and mat score about 0.99, sat and ran about 0.3–0.4. Try <b>sat</b>: ran wins with 0.989. This "find the closest vectors" operation is exactly what search and RAG systems do with embeddings (see the RAG section).</p>' +
          '<div class="note">&lt;eos&gt; is left out: its vector is all zeros, so it has no direction and the cosine would divide by zero.</div>',
        scene: function (S, ctx) {
          var w = ctx.state.w == null ? 2 : ctx.state.w;
          var others = [1, 2, 3, 4, 5, 6, 7].filter(function (i) { return i !== w; });
          var vals = others.map(function (i) { return Math.round(cos(E[w], E[i]) * 1000) / 1000; });
          var best = vals.indexOf(Math.max.apply(null, vals));
          return [
            title('Nearest neighbours by cosine similarity'),
            S.html({
              key: 'ui', x: 40, y: 82, w: 480, h: 40,
              html: '<div style="display:flex;gap:6px;align-items:center;flex-wrap:nowrap"><span style="font-weight:600;font-size:13px;margin-right:4px">token:</span>' +
                [1, 2, 3, 4, 5, 6, 7].map(function (i) { return '<button data-w="' + i + '" style="font-family:JetBrains Mono,monospace;font-size:13px;padding:4px 8px">' + V[i] + '</button>'; }).join('') + '</div>'
            }),
            scatter(S, { x: 60, y: 150, W: 370, M: E, hl: w, dimOthers: false }),
            S.bars({ key: 'nn', x: 530, y: 150, w: 430, h: 300, values: vals, labels: others.map(function (i) { return V[i]; }), max: 1, tone: 'green', hl: best, digits: 3, label: 'cosine similarity to "' + V[w] + '"' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var w = ctx.state.w == null ? 2 : ctx.state.w;
          var btns = el.querySelectorAll('button');
          function onClick(e) { ctx.state.w = parseInt(e.currentTarget.getAttribute('data-w'), 10); ctx.refresh(); }
          for (var i = 0; i < btns.length; i++) {
            btns[i].classList.toggle('on', parseInt(btns[i].getAttribute('data-w'), 10) === w);
            btns[i].addEventListener('click', onClick);
          }
          return function () { for (var i = 0; i < btns.length; i++) btns[i].removeEventListener('click', onClick); };
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'What do the 4 dimensions mean?',
        text: '<p>Shade E by value and a pattern appears: <span class="c-accent">cat, mat, dog</span> are high in d0 and d2; <span class="c-green">sat, ran</span> are high in d1 and d3. In our toy you could call d0/d2 "thing-ness" and d1/d3 "action-ness".</p>' +
          '<div class="note warn">That neat labelling is only true because we built the toy that way. In a trained model, no single dimension has a clean human meaning — a concept like "animal" is a <b>direction</b> spread across hundreds of dimensions at once. What is meaningful is the geometry: distances and directions between whole vectors.</div>',
        scene: function (S) {
          return [
            title('Shaded by value: two groups of dimensions'),
            S.matrix(Espec(300, 110, { heat: true })),
            S.text({ key: 'h1', x: 680, y: 300, anchor: 'left', w: 290, cls: 'wrap neutraltext', size: 14, text: 'cat · mat · dog: dark in d0 and d2\nsat · ran: dark in d1 and d3' })
          ];
        }
      },

      /* ======================= 5. How E is learned ======================= */
      {
        chapter: 'How E is learned',
        title: 'Why would cat and dog end up close?',
        text: '<p>Nobody types these numbers in. E is learned, and the reason similar words end up close is the <span class="term">distributional hypothesis</span>: words used in similar contexts have similar meanings.</p>' +
          '<p>Look at the training sentences. <span class="c-orange">cat</span> and <span class="c-orange">dog</span> appear in the same slots, between the same neighbours. To predict the next word well after either of them, the model needs them to behave alike — and the cheapest way is to give them similar rows in E.</p>',
        scene: function (S) {
          var sents = [
            ['the', '<b class="c-orange">cat</b>', 'sat', 'on', 'the', 'mat'],
            ['the', '<b class="c-orange">dog</b>', 'sat', 'on', 'the', 'mat'],
            ['the', '<b class="c-orange">cat</b>', 'ran'],
            ['the', '<b class="c-orange">dog</b>', 'ran']
          ];
          var out = [title('Same company → same vector')];
          out.push(S.region({ key: 'crg', x: 60, y: 100, w: 470, h: 360, title: 'training text', tone: 'accent' }));
          sents.forEach(function (s, i) {
            out.push(S.box({ key: 'cs' + i, x: 90, y: 130 + i * 78, w: 410, h: 52, mono: true, size: 16, tone: 'accent', html: s.join(' ') }));
          });
          out.push(S.arrow({ key: 'cx', from: 'cs0@right', to: 'vc@left', tone: 'orange', gap: 8 }));
          out.push(S.arrow({ key: 'cx2', from: 'cs1@right', to: 'vd@left', tone: 'orange', gap: 8 }));
          out.push(vecRow(S, 'vc', 2, 200, 'orange', { x: 650 }));
          out.push(vecRow(S, 'vd', 6, 320, 'orange', { x: 650 }));
          out.push(note('"You shall know a word by the company it keeps." — J. R. Firth, 1957', 500, 700));
          return out;
        }
      },
      {
        chapter: 'How E is learned',
        title: 'Before training: random noise',
        text: '<p>Training starts with E filled with <b>small random numbers</b> — here drawn from a normal distribution with standard deviation 0.02, the same recipe GPT-2 uses.</p>' +
          '<p>On the map, all 8 tokens are a single blob at the origin. Nothing is similar to anything in a meaningful way yet; cat is as close to sat as to dog.</p>',
        code: 'import torch\n# random init, shape (8, 4)\nE = torch.randn(8, 4) * 0.02',
        scene: function (S) {
          return [
            title('E at step 0: random, std 0.02'),
            S.matrix(Espec(40, 120, { data: E0, cell: 46, digits: 2, label: 'E — random init' })),
            scatter(S, { x: 560, y: 110, W: 400, M: E0, labels: false }),
            S.text({ key: 'blob', x: 760, y: 530, anchor: 'top', text: 'all 8 dots piled up at the origin', size: 14, tone: 'muted', cls: 'center' })
          ];
        }
      },
      {
        chapter: 'How E is learned',
        title: 'One training step touches only the rows it used',
        text: '<p>Feed "the cat sat on the", ask the model to predict <span class="c-green">"mat"</span>, and measure how wrong it was (the loss, from <i>Loss &amp; Gradient Descent</i>). Backpropagation sends a <span class="term">gradient</span> all the way back to E.</p>' +
          '<p>But on the input side, E was only <i>read</i> at rows 1, 2, 3 and 4. So only <span class="c-orange">those four rows</span> get a gradient and move. Rows 0, 5, 6, 7 are untouched by this sentence.</p>' +
          '<div class="formula">E[i] ← E[i] − learning_rate × gradient[i]     (only for i in ids)</div>',
        scene: function (S) {
          return [
            title('The gradient flows back only into rows 1–4'),
            S.matrix(Espec(40, 120, { data: E0, cell: 46, digits: 2, label: 'E — random init', hl: { rows: [1, 2, 3, 4], tone: 'orange' }, focus: true })),
            S.box({ key: 'mdl', x: 560, y: 190, w: 180, h: 70, text: 'transformer', tone: 'purple', bold: true, size: 16, sub: 'reads X = E[[1,2,3,4,1]]' }),
            S.box({ key: 'pred', x: 820, y: 190, w: 120, h: 70, text: 'predict "mat"', tone: 'green', bold: true, size: 15 }),
            S.arrow({ key: 'fw0', from: 'E@right', to: 'mdl@left', tone: 'muted', flow: true, gap: 8 }),
            S.arrow({ key: 'fw1', from: 'mdl@right', to: 'pred@left', tone: 'muted', flow: true, gap: 6 }),
            S.arrow({ key: 'bw', points: ['pred@bottom', [880, 310], 'E[4][3]@right'], tone: 'red', dashed: true, label: 'gradient of the loss', labelDy: 16, gap: 6 })
          ];
        }
      },
      {
        chapter: 'How E is learned',
        title: 'After training: the clusters form',
        text: '<p>Repeat that update over billions of sentences. Every time cat and dog show up in the same kind of context, they receive similar gradients and drift the same way. Rows that are used in similar ways converge.</p>' +
          '<p>Watch the dots: the random blob spreads into the clusters we saw before. This <span class="c-purple">E</span> is our trained toy matrix.</p>' +
          '<div class="note key">Similar words end up near each other not because anyone asked for it, but because similar embeddings make next-token prediction easier.</div>',
        scene: function (S) {
          return [
            title('E after training: meaning has become geometry'),
            S.matrix(Espec(40, 120, { cell: 46, digits: 2, label: 'E — trained' })),
            scatter(S, { x: 560, y: 110, W: 400, M: E })
          ];
        }
      },
      {
        chapter: 'How E is learned',
        title: 'Bonus: E often doubles as the output layer',
        text: '<p>At the very end of the model, the final hidden vector <span class="c-accent">h</span> (4 numbers) must become one score per vocabulary token — 8 <span class="term">logit</span>s. Many models simply reuse E: <code>logits = h · Eᵀ</code>, i.e. a dot product of h with every row of E. This is <span class="term">weight tying</span>.</p>' +
          '<p>Shapes: <code>(4,) · (4, 8) → (8,)</code>. With an example <code>h = [0.7, 0.1, 0.8, 0.2]</code>, the highest logits go to <span class="c-green">cat, mat and dog</span> — the tokens whose embeddings point the same way as h.</p>' +
          '<div class="note scale">GPT-2 ties its input and output embeddings; Llama 3 8B keeps a separate output matrix. Tying saves vocab × d_model parameters.</div>',
        scene: function (S) {
          return [
            title('Tied output: logits = h · Eᵀ'),
            S.vector({ key: 'h', x: 40, y: 236, values: H, cell: 40, cellH: 34, tone: 'accent', label: 'h  (final hidden)', digits: 2, showShape: '(4,)' }),
            S.text({ key: 'hcap', x: 134, y: 340, anchor: 'top', w: 190, cls: 'wrap center neutraltext', size: 13, text: 'logit[i] = h · E[i]\nfor every row i' }),
            S.arrow({ key: 'ha', from: 'h@right', to: 'E@left', tone: 'muted', gap: 8 }),
            S.matrix(Espec(300, 110, { cell: 46, cellH: 30, digits: 1 })),
            S.arrow({ key: 'hb', from: 'E@right', to: 'lg@left', tone: 'green', gap: 8 }),
            S.bars({ key: 'lg', x: 670, y: 140, w: 310, h: 270, values: TIED, labels: V, max: 1.5, tone: 'green', hl: TIED.indexOf(Math.max.apply(null, TIED)), digits: 2, label: 'logits (8,)' })
          ];
        }
      },

      /* ======================= 6. Real scale & code ======================= */
      {
        chapter: 'Real models',
        title: 'How big is E in a real model?',
        text: '<p>Same structure, very different numbers. E always has shape <code>(vocab_size, d_model)</code>:</p>' +
          '<ul><li>Our toy: 8 × 4 = 32 parameters.</li>' +
          '<li>GPT-2 small: 50,257 × 768 = <b>38.6 million</b> — about 31% of its 124M parameters.</li>' +
          '<li>Llama 3 8B: 128,256 × 4,096 = <b>525 million</b> — about 6.5% of 8B.</li></ul>' +
          '<p>In a small model the embedding table can be a large share of all weights; in a big model the transformer layers dominate.</p>',
        scene: function (S) {
          var rows = [
            ['toy', '8 × 4', '32', 'muted'],
            ['GPT-2 small', '50,257 × 768', '38,597,376', 'purple'],
            ['Llama 3 8B', '128,256 × 4,096', '525,336,576', 'purple']
          ];
          var out = [title('E = (vocab_size, d_model)')];
          rows.forEach(function (r, i) {
            var y = 140 + i * 110;
            out.push(S.box({ key: 'm' + i, x: 90, y: y, w: 230, h: 70, text: r[0], tone: r[3], bold: true, size: 17 }));
            out.push(S.box({ key: 'sh' + i, x: 350, y: y, w: 260, h: 70, text: r[1], tone: 'neutral', mono: true, size: 16, label: i === 0 ? 'shape' : null }));
            out.push(S.box({ key: 'pc' + i, x: 640, y: y, w: 270, h: 70, text: r[2], tone: 'green', mono: true, bold: true, size: 17, label: i === 0 ? 'parameters' : null }));
          });
          return out;
        }
      },
      {
        chapter: 'Real models',
        title: 'The code: nn.Embedding',
        text: '<p>In PyTorch the whole lesson is one layer. <code>nn.Embedding(8, 4)</code> creates the (8, 4) weight matrix E; calling it on a tensor of ids does the row lookup.</p>' +
          '<p>Note the shapes in the comments: ids <code>(1, 5)</code> — a batch of one sentence — come out as <code>(1, 5, 4)</code>.</p>',
        scene: function (S) {
          return [
            title('PyTorch: one line of model, one line of lookup'),
            S.code({
              key: 'pt', x: 90, y: 90, w: 820, h: 400, title: 'embed.py', lang: 'py', hl: [5, 8],
              code: 'import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nemb = nn.Embedding(num_embeddings=8, embedding_dim=4)\nprint(emb.weight.shape)      # torch.Size([8, 4])  <- this is E\n\nids = torch.tensor([[1, 2, 3, 4, 1]])   # (B=1, T=5)\nX = emb(ids)                            # (1, 5, 4)\n\n# rows 0 and 4 are both "the": identical vectors\nprint(torch.equal(X[0, 0], X[0, 4]))    # True\n\n# similarity between two tokens\nF.cosine_similarity(emb.weight[2], emb.weight[6], dim=0)'
            })
          ];
        }
      },
      {
        chapter: 'Real models',
        title: 'Where X goes next',
        text: '<p>The embedding layer is step one of the pipeline from <i>What Is an LLM?</i>: text → tokens → ids → <span class="c-green">X = E[ids]</span>.</p>' +
          '<p>X is a <code>(T, d_model)</code> matrix with one meaning-vector per token — but it has no idea of word <b>order</b>. "the cat sat" and "sat cat the" give the same set of rows. Fixing that is the next lesson: <b>Positional Encoding</b>.</p>',
        scene: function (S) {
          var st = [['text', 'accent'], ['tokens', 'accent'], ['ids', 'purple'], ['X = E[ids]', 'green'], ['+ position', 'orange'], ['transformer', 'purple']];
          var out = [title('text → tokens → ids → embeddings → …')];
          st.forEach(function (s, i) {
            out.push(S.box({ key: 'p' + i, x: 40 + i * 160, y: 250, w: 130, h: 64, text: s[0], tone: s[1], bold: true, size: 15, glow: i === 3, dim: i === 5, pulse: i === 4 }));
            if (i > 0) out.push(S.arrow({ key: 'pa' + i, from: 'p' + (i - 1) + '@right', to: 'p' + i + '@left', tone: 'muted', gap: 4, flow: i === 4 }));
          });
          out.push(S.text({ key: 'pn', x: 670, y: 340, anchor: 'top', text: 'next lesson', size: 13, tone: 'orange', bold: true }));
          out.push(note('This lesson covered the green box: a (T,) list of ids becomes a (T, d_model) matrix of learned vectors.', 430, 700));
          return out;
        }
      }
    ],

    summary: [
      'A <b>token id</b> is just an index; its numeric value carries no meaning, and one-hot vectors make every pair of tokens equally unrelated.',
      'The <b>embedding matrix</b> E has shape <code>(vocab_size, d_model)</code>; embedding a token means reading row <i>id</i> of E — a lookup, identical to one-hot · E.',
      'A sentence of T ids becomes a <code>(T, d_model)</code> matrix X; a batch adds a leading B: <code>(B, T) → (B, T, d_model)</code>.',
      '<b>Cosine similarity</b> a·b / (|a||b|) compares direction only; in a trained E, related tokens (cat, dog, mat) score near 1.',
      'E starts as random noise and is learned by gradient descent; tokens used in similar contexts get similar gradients and drift together.',
      'An embedding is context-free and position-free: the same token always gets the same vector — position and context are added later.'
    ],

    quiz: [
      {
        q: 'The vocabulary has 128,256 tokens and d_model = 4,096. What is the shape of E, and of the embeddings for a batch of ids with shape (8, 1024)?',
        options: ['E: (4096, 128256); output (8, 1024)', 'E: (128256, 4096); output (8, 1024, 4096)', 'E: (128256, 4096); output (8, 4096)', 'E: (1024, 4096); output (8, 1024, 4096)'],
        answer: 1,
        why: 'E has one row per vocabulary token and d_model columns. The lookup replaces every id in the (B, T) grid with a d_model-long row, so a dimension of 4,096 is appended: (8, 1024, 4096).'
      },
      {
        q: 'Why is multiplying a one-hot vector by E the same as looking up a row?',
        options: ['Because E is a square matrix', 'Because every product with a 0 vanishes, leaving only the row where the 1 is', 'Because the one-hot vector is normalised to length 1', 'It is only approximately the same'],
        answer: 1,
        why: 'Each output column is the dot product of the one-hot with a column of E. All slots except one are 0, so the only surviving term is 1 × E[id][col] — for every column, giving exactly row id.'
      },
      {
        q: 'the · on = 0.26 but cat · sat = 0.48. Which tokens point in more similar directions?',
        options: ['cat and sat, because 0.48 > 0.26', 'the and on — their cosine is 0.983 against 0.337; their dot product is small only because their vectors are short', 'They are equally similar', 'You cannot tell from embeddings'],
        answer: 1,
        why: 'The dot product grows with vector length. Dividing by the lengths (cosine similarity) removes that effect: the ~ on = 0.983, cat ~ sat = 0.337.'
      },
      {
        q: 'In "the cat sat on the", positions 0 and 4 both hold "the". After the embedding lookup, their vectors are…',
        options: ['Different, because they are at different positions', 'Identical — the lookup depends only on the token id', 'Different, because the second one sees more context', 'Zero, because "the" is a stop word'],
        answer: 1,
        why: 'The embedding is a pure function of the id. Position information is added in the next step (positional encoding) and context comes from attention.'
      },
      {
        q: 'During one training step on "the cat sat on the", which rows of E get a gradient through the input lookup?',
        options: ['All 8 rows', 'Only rows 1, 2, 3 and 4', 'Only row 5 (the target "mat")', 'None — embeddings are fixed'],
        answer: 1,
        why: 'Only the rows that were read (ids 1, 2, 3, 4) influenced the loss through the input side, so only they receive a gradient there. (With weight tying, the output side additionally touches every row.)'
      }
    ]
  });
})();
