/* Example lesson — the reference for every authoring feature.
   It exercises every primitive, a real 2x3 · 3x2 matrix multiply computed
   cell by cell, a token that moves across the stage, and one interactive step.
   Read this next to docs/AUTHORING.md. */

(function () {
  'use strict';

  /* ---- the numbers, computed once so the steps cannot disagree ---- */
  var A = [[1, 2, 3], [4, 5, 6]];
  var B = [[7, 8], [9, 10], [11, 12]];
  var C = A.map(function (row) {
    return B[0].map(function (_, j) {
      return row.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0);
    });
  });
  var BLANK = [['', ''], ['', '']];

  /* geometry shared by the multiply chapter */
  var GA = { key: 'A', x: 90, y: 230, data: A, cell: 44, cellH: 38, tone: 'accent', label: 'A', showShape: true };
  var GB = { key: 'B', x: 350, y: 196, data: B, cell: 44, cellH: 38, tone: 'purple', label: 'B', showShape: true };
  var GC = { key: 'C', x: 620, y: 230, data: BLANK, cell: 50, cellH: 38, tone: 'green', label: 'C = A · B', showShape: '2 × 2' };

  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function partial(done) {
    /* C with only the first `done` cells filled in (row-major) */
    var out = [['', ''], ['', '']], n = 0;
    for (var r = 0; r < 2; r++) for (var c = 0; c < 2; c++) { if (n < done) out[r][c] = C[r][c]; n++; }
    return out;
  }
  function cSpec(done, hlCell) {
    var s = {};
    for (var k in GC) s[k] = GC[k];
    s.data = partial(done);
    if (hlCell) s.hl = { cells: [hlCell], tone: 'orange' };
    return s;
  }
  function mulRow(i, j) {
    return A[i].map(function (v, k) { return v + '×' + B[k][j]; }).join('  +  ') + '  =  ' + C[i][j];
  }

  LV.create({
    title: 'Example lesson',

    glossary: {
      'primitive': 'One drawable thing on the stage — a box, a token, a matrix, an arrow. Every primitive has a unique key.',
      'key': 'The string that identifies a primitive. Reuse the same key in the next step and the element moves instead of being redrawn.',
      'dot product': 'Multiply two lists of numbers position by position, then add everything up. One number comes out.',
      'softmax': 'Turns any list of numbers into positive numbers that add up to 1, so they can be read as probabilities.'
    },

    steps: [
      /* ================= chapter 1: the primitives ================= */
      {
        chapter: 'Primitives',
        title: 'Boxes, tokens and text',
        text: '<p>Everything on the stage is one <span class="term">primitive</span>. These three carry most of the weight.</p>' +
          '<ul><li><code>S.box</code> — a labelled rectangle. Give it <code>label</code> for a caption above and <code>sub</code> for one below.</li>' +
          '<li><code>S.token</code> — a monospace pill, for words, tokens and IDs.</li>' +
          '<li><code>S.text</code> — plain text, no border. <code>\\n</code> starts a new line.</li></ul>' +
          '<p>Each one takes a <code>tone</code>, and the tone names mean the same thing in every lesson of this course.</p>',
        deeper: '<p>Positions are in stage coordinates: the stage is always 1000 × 600 logical pixels, and the whole thing is scaled to fit whatever space the browser gives it. So you can place things exactly and never think about screen sizes.</p>',
        scene: function (S) {
          return [
            title('Three primitives you will use constantly'),
            S.box({ key: 'b1', x: 150, y: 210, w: 190, h: 78, text: 'S.box', tone: 'accent', bold: true, size: 16, label: 'label goes here', sub: 'sub goes here' }),
            S.token({ key: 'tk1', x: 500, y: 236, anchor: 'top', text: 'S.token', tone: 'purple', size: 16 }),
            S.text({ key: 'tx1', x: 700, y: 212, text: 'S.text\nhas no border\nand wraps on \\n', size: 15, tone: 'teal' }),
            S.text({ key: 'hint', x: 500, y: 400, anchor: 'top', w: 620, cls: 'wrap center neutraltext', size: 14, text: 'Every primitive needs a unique key. The key is how the player knows that the box in this step and the box in the next step are the same box — so it moves rather than popping out of existence.' })
          ];
        }
      },
      {
        chapter: 'Primitives',
        title: 'Arrows connect things by key',
        text: '<p>An <code>S.arrow</code> does not take coordinates. It takes the <b>keys</b> of the things it joins: ' +
          '<code>{from:\'b1\', to:\'tk1\'}</code>. The player works out which sides to leave from and arrive at.</p>' +
          '<p>Add <code>@side</code> to force one — <code>\'b1@right\'</code> — and <code>flow: true</code> to make the dashes crawl, ' +
          'which is how this course shows data actually moving.</p>',
        scene: function (S) {
          return [
            title('Arrows are drawn between keys, not coordinates'),
            S.box({ key: 'b1', x: 120, y: 240, w: 150, h: 70, text: 'input', tone: 'accent', bold: true }),
            S.box({ key: 'mid', x: 425, y: 240, w: 150, h: 70, text: 'model', tone: 'purple', bold: true }),
            S.box({ key: 'out', x: 730, y: 240, w: 150, h: 70, text: 'output', tone: 'green', bold: true }),
            S.arrow({ key: 'a1', from: 'b1', to: 'mid', label: 'plain', tone: 'neutral' }),
            S.arrow({ key: 'a2', from: 'mid', to: 'out', label: 'flow', tone: 'green', flow: true, width: 3 }),
            S.arrow({ key: 'a3', points: ['out@bottom', [805, 420], [195, 420], 'b1@bottom'], dashed: true, tone: 'orange', label: 'a 3-segment path', labelDy: -14 })
          ];
        }
      },
      {
        chapter: 'Primitives',
        title: 'Regions, files and code',
        text: '<p><code>S.region</code> is a dashed container with a title — use it to group things that belong to one stage of a pipeline.</p>' +
          '<p><code>S.doc</code> is a file card, so a document can visibly fly into a loader. <code>S.code</code> shows real code on the stage, ' +
          'with line numbers and a highlighted line.</p>',
        code: 'chunks = splitter.split_text(raw)\nprint(len(chunks))',
        codeTitle: 'the panel can show code too',
        scene: function (S) {
          return [
            title('Containers, file cards and code'),
            S.region({ key: 'rg', x: 60, y: 110, w: 330, h: 330, title: 'loader', tone: 'teal' }),
            S.doc({ key: 'f1', x: 110, y: 175, w: 120, h: 140, icon: '📄', title: 'notes.pdf', lines: 7, tone: 'teal', sub: 'S.doc' }),
            S.doc({ key: 'f2', x: 250, y: 175, w: 120, h: 140, icon: '{ }', title: 'data.json', lines: ['{', '  "a": 1,', '  "b": 2', '}'], tone: 'accent', sub: 'with text lines' }),
            S.code({
              key: 'cd', x: 440, y: 130, w: 470, h: 230, title: 'rag/split.py', lang: 'py', hl: [4],
              code: 'from langchain_text_splitters import (\n    RecursiveCharacterTextSplitter)\n\nsplitter = RecursiveCharacterTextSplitter(\n    chunk_size=500, chunk_overlap=50)\nchunks = splitter.split_text(raw)'
            }),
            S.text({ key: 'note', x: 675, y: 400, anchor: 'top', w: 470, cls: 'wrap center neutraltext', size: 13.5, text: 'The highlighted line is hl: [4]. Highlight a different line in the next step and the highlight slides down the listing.' })
          ];
        }
      },

      /* ================= chapter 2: numbers ================= */
      {
        chapter: 'Showing numbers',
        title: 'A matrix is a grid of keyed cells',
        text: '<p><code>S.matrix</code> draws a grid from a 2-D array. Every cell is its own element with key ' +
          '<code>A[row][col]</code>, which is what lets a single cell light up, change value, or fly across the stage on its own.</p>' +
          '<p><code>showShape: true</code> prints <code>2 × 3</code> under it. State shapes constantly — shape confusion is the single ' +
          'biggest source of "but why?" in this material.</p>',
        scene: function (S) {
          return [
            title('S.matrix — every cell is addressable'),
            S.matrix({ key: 'A', x: 170, y: 190, data: A, cell: 52, cellH: 44, tone: 'accent', label: 'A', showShape: true, rowLabels: ['r0', 'r1'], colLabels: ['c0', 'c1', 'c2'] }),
            S.matrix({ key: 'H', x: 560, y: 190, data: [[0.1, 0.7, 0.2], [0.6, 0.3, 0.1]], cell: 52, cellH: 44, tone: 'purple', label: 'heat: true shades by value', digits: 2, heat: true, showShape: true }),
            S.text({ key: 'n1', x: 500, y: 420, anchor: 'top', w: 700, cls: 'wrap center neutraltext', size: 14, text: 'Both matrices are the same primitive. The one on the right adds heat: true, which shades each cell by its value — the quickest way to make an attention pattern readable at a glance.' })
          ];
        }
      },
      {
        chapter: 'Showing numbers',
        title: 'Vectors and bar charts',
        text: '<p><code>S.vector</code> is a one-row (or <code>vertical: true</code>) matrix with cells keyed <code>v[i]</code>.</p>' +
          '<p><code>S.bars</code> grows bars up from a baseline, which makes it the right way to show a <span class="term">softmax</span> ' +
          'or any probability distribution: when the numbers change, the bars visibly rise and fall.</p>',
        scene: function (S) {
          var probs = [0.609, 0.224, 0.136, 0.030];
          return [
            title('S.vector and S.bars'),
            S.vector({ key: 'v', x: 90, y: 180, values: [2.0, 1.0, 0.5, -1.0], cell: 56, cellH: 42, tone: 'accent', label: 'logits (raw scores)', digits: 1, labels: ['cat', 'mat', 'sun', 'and'], showShape: '1 × 4' }),
            S.arrow({ key: 'ar', from: 'v', to: 'bars', label: 'softmax', tone: 'orange', width: 2.5 }),
            S.bars({ key: 'bars', x: 560, y: 150, w: 320, h: 230, values: probs, labels: ['cat', 'mat', 'sun', 'and'], max: 0.7, tone: 'green', hl: 0, digits: 3, label: 'probabilities (sum = 1.000)' }),
            S.text({ key: 'n', x: 500, y: 450, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 13.5, text: 'The bar for "cat" is highlighted with hl: 0. Highlighting by index means the highlight can move from bar to bar between steps while the bars themselves stay put.' })
          ];
        }
      },

      /* ================= chapter 3: the multiply ================= */
      {
        chapter: 'A real multiply',
        title: 'Two matrices, one empty result',
        text: '<p>Now the thing this player exists for: showing <b>every single number</b> of a calculation.</p>' +
          '<p><span class="c-accent">A</span> is 2 × 3. <span class="c-purple">B</span> is 3 × 2. The inner numbers match (3 and 3), ' +
          'so the product exists and <span class="c-green">C</span> is 2 × 2 — the two outer numbers.</p>' +
          '<div class="note warn">A 2 × 3 matrix can only multiply something with 3 rows. If the inner dimensions disagree, there is no product at all — this is the error you will hit most often in real code.</div>',
        scene: function (S) {
          return [
            title('A (2 × 3) · B (3 × 2) = C (2 × 2)'),
            S.matrix(GA), S.matrix(GB), S.matrix(cSpec(0)),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.text({ key: 'n', x: 500, y: 450, anchor: 'top', w: 700, cls: 'wrap center neutraltext', size: 14, text: 'C is empty for now. Over the next four steps every one of its four cells gets filled in, one dot product at a time.' })
          ];
        }
      },
      {
        chapter: 'A real multiply',
        title: 'Row 0 meets column 0',
        text: '<p>To fill <span class="c-orange">C[0][0]</span> you need exactly two things: <b>row 0 of A</b> and <b>column 0 of B</b>. ' +
          'Both are highlighted, and everything else is dimmed so there is no doubt about which numbers take part.</p>' +
          '<p>Both are 3 numbers long. That is the shape rule doing its job.</p>',
        scene: function (S) {
          var a = {}, b = {}, k;
          for (k in GA) a[k] = GA[k];
          for (k in GB) b[k] = GB[k];
          a.hl = { rows: [0], tone: 'orange' }; a.focus = true;
          b.hl = { cols: [0], tone: 'orange' }; b.focus = true;
          return [
            title('Row 0 of A  ·  Column 0 of B'),
            S.matrix(a), S.matrix(b), S.matrix(cSpec(0, [0, 0])),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.arrow({ key: 'f1', from: 'A[0][2]', to: 'C[0][0]', tone: 'orange', dashed: true }),
            S.arrow({ key: 'f2', from: 'B[0][0]', to: 'C[0][0]', tone: 'orange', dashed: true }),
            S.text({ key: 'n', x: 500, y: 450, anchor: 'top', w: 700, cls: 'wrap center neutraltext', size: 14, text: 'A row of A and a column of B both have 3 entries, so they can be paired up position by position. The result is a single number.' })
          ];
        }
      },
      {
        chapter: 'A real multiply',
        title: 'Multiply the pairs, then add',
        text: '<p>Pair them up and multiply: <code>1×7</code>, <code>2×9</code>, <code>3×11</code>. That gives 7, 18 and 33. ' +
          'Add those and you get <b>58</b>.</p>' +
          '<p>That is the whole operation — a <span class="term">dot product</span>. Everything else in matrix multiplication is doing this ' +
          'once per output cell.</p>',
        scene: function (S) {
          var a = {}, b = {}, k;
          for (k in GA) a[k] = GA[k];
          for (k in GB) b[k] = GB[k];
          a.hl = { rows: [0], tone: 'orange' }; a.focus = true;
          b.hl = { cols: [0], tone: 'orange' }; b.focus = true;
          return [
            title('1×7 + 2×9 + 3×11 = 58'),
            S.matrix(a), S.matrix(b), S.matrix(cSpec(0, [0, 0])),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.box({ key: 'work', x: 500, y: 452, anchor: 'top', w: 470, h: 56, text: mulRow(0, 0), tone: 'orange', mono: true, size: 15, bold: true, label: 'the dot product, written out' })
          ];
        }
      },
      {
        chapter: 'A real multiply',
        title: 'The result lands in C',
        text: '<p>58 flies out of the working line and into <span class="c-green">C[0][0]</span>. ' +
          'That is <code>from: \'work\'</code> on the matrix — a new element can enter <i>from</i> wherever the number came from, ' +
          'so the learner sees where it went.</p>' +
          '<p>Three cells of C are still empty. The next three steps repeat exactly this, with a different row and column each time.</p>',
        scene: function (S) {
          var c = cSpec(1, [0, 0]);
          c.cellFrom = 'work';
          return [
            title('C[0][0] = 58'),
            S.matrix(GA), S.matrix(GB), S.matrix(c),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.box({ key: 'work', x: 500, y: 452, anchor: 'top', w: 470, h: 56, text: mulRow(0, 0), tone: 'orange', mono: true, size: 15, bold: true, label: 'the dot product, written out' })
          ];
        }
      },
      {
        chapter: 'A real multiply',
        title: 'Same row, next column',
        text: '<p>Keep row 0, slide to column 1 of B. The highlight <b>moves</b> — the matrices never redraw, only the colours change, ' +
          'so your eye follows the column across.</p>' +
          '<p><code>1×8 + 2×10 + 3×12 = 64</code>.</p>',
        scene: function (S) {
          var a = {}, b = {}, k;
          for (k in GA) a[k] = GA[k];
          for (k in GB) b[k] = GB[k];
          a.hl = { rows: [0], tone: 'orange' }; a.focus = true;
          b.hl = { cols: [1], tone: 'orange' }; b.focus = true;
          return [
            title('Row 0  ·  Column 1  =  64'),
            S.matrix(a), S.matrix(b), S.matrix(cSpec(2, [0, 1])),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.box({ key: 'work', x: 500, y: 452, anchor: 'top', w: 470, h: 56, text: mulRow(0, 1), tone: 'orange', mono: true, size: 15, bold: true, label: 'the dot product, written out' })
          ];
        }
      },
      {
        chapter: 'A real multiply',
        title: 'Row 1 does the same thing twice',
        text: '<p>Now row 1 of A against both columns of B: <code>4×7+5×9+6×11 = 139</code> and <code>4×8+5×10+6×12 = 154</code>.</p>' +
          '<p>C is full. Four output cells, four dot products, each one three multiplies and two adds.</p>' +
          '<div class="note scale">A real LLM does this with matrices like 4096 × 4096 — about 17 billion multiply-adds for a single layer of a single token. Identical arithmetic, just a lot of it, which is why GPUs exist.</div>',
        scene: function (S) {
          var a = {}, b = {}, k;
          for (k in GA) a[k] = GA[k];
          for (k in GB) b[k] = GB[k];
          a.hl = { rows: [1], tone: 'orange' }; a.focus = true;
          b.hl = { cols: [0, 1], tone: 'orange' };
          return [
            title('C is complete'),
            S.matrix(a), S.matrix(b), S.matrix(cSpec(4, [1, 0])),
            S.text({ key: 'dot', x: 318, y: 290, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'eq', x: 588, y: 290, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            S.box({ key: 'work', x: 500, y: 452, anchor: 'top', w: 470, h: 56, text: mulRow(1, 0), tone: 'orange', mono: true, size: 15, bold: true, label: 'row 1, column 0' })
          ];
        }
      },

      /* ================= chapter 4: motion ================= */
      {
        chapter: 'Motion',
        title: 'Reuse a key and the element moves',
        text: '<p>This is the whole trick of the player. The token below has key <code>tok</code> in this step and in the next one — ' +
          'only its <code>x</code> changes. So it <b>travels</b>.</p>' +
          '<p>Press Next and watch it. Then press Back and watch it come home.</p>',
        scene: function (S) {
          return [
            title('One token, three stations'),
            S.region({ key: 'r1', x: 70, y: 200, w: 200, h: 150, title: 'text', tone: 'accent' }),
            S.region({ key: 'r2', x: 400, y: 200, w: 200, h: 150, title: 'tokeniser', tone: 'purple' }),
            S.region({ key: 'r3', x: 730, y: 200, w: 200, h: 150, title: 'embedding', tone: 'green' }),
            S.arrow({ key: 'a1', from: 'r1', to: 'r2', tone: 'muted' }),
            S.arrow({ key: 'a2', from: 'r2', to: 'r3', tone: 'muted' }),
            S.token({ key: 'tok', x: 170, y: 275, anchor: 'center', text: '"cat"', tone: 'accent', size: 17, glow: true }),
            S.text({ key: 'n', x: 500, y: 420, anchor: 'top', w: 660, cls: 'wrap center neutraltext', size: 14, text: 'The token is at x = 170, inside the first region. Nothing else about it changes between steps — the player interpolates the move for you.' })
          ];
        }
      },
      {
        chapter: 'Motion',
        title: 'It became a number, then a vector',
        text: '<p>Same key, new position — and this time the text changed too, from <code>"cat"</code> to the token id <code>9246</code>, ' +
          'and a vector appeared inside the third region.</p>' +
          '<p>Changing the text of a moving element is fine. Changing its <code>kind</code> is not: the player rebuilds it instead of moving it, ' +
          'so use a second key when a thing genuinely becomes a different kind of thing.</p>',
        scene: function (S) {
          return [
            title('One token, three stations'),
            S.region({ key: 'r1', x: 70, y: 200, w: 200, h: 150, title: 'text', tone: 'accent' }),
            S.region({ key: 'r2', x: 400, y: 200, w: 200, h: 150, title: 'tokeniser', tone: 'purple' }),
            S.region({ key: 'r3', x: 730, y: 200, w: 200, h: 150, title: 'embedding', tone: 'green' }),
            S.arrow({ key: 'a1', from: 'r1', to: 'r2', tone: 'muted', flow: true }),
            S.arrow({ key: 'a2', from: 'r2', to: 'r3', tone: 'muted', flow: true }),
            S.token({ key: 'tok', x: 500, y: 275, anchor: 'center', text: '9246', tone: 'purple', size: 17, glow: true }),
            S.vector({ key: 'emb', x: 830, y: 288, anchor: 'center', values: [0.21, -0.74, 0.08], cell: 46, cellH: 34, tone: 'green', digits: 2, from: 'tok' }),
            S.text({ key: 'n', x: 500, y: 420, anchor: 'top', w: 660, cls: 'wrap center neutraltext', size: 14, text: 'The vector entered with from: "tok", so it flew out of the token rather than fading in from nowhere. Small touches like this are what make a sequence feel like one continuous story.' })
          ];
        }
      },
      {
        chapter: 'Motion',
        title: 'A step can be interactive',
        text: '<p><code>onEnter(ctx)</code> runs after the scene is drawn. Use it to wire up controls inside an <code>S.html</code> element, ' +
          'write to <code>ctx.state</code>, and call <code>ctx.refresh()</code> to re-run the scene with the new state.</p>' +
          '<p>Drag the slider. It changes the <b>temperature</b> of a <span class="term">softmax</span>, and the bars are recomputed for real ' +
          'on every move.</p>' +
          '<div class="note">Keep the HTML inside S.html constant while a control is live. If the markup changes, the element is rebuilt and your slider loses its grip mid-drag.</div>',
        scene: function (S, ctx) {
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          var z = [2.0, 1.0, 0.5, -1.0];
          var ex = z.map(function (v) { return Math.exp(v / T); });
          var sum = ex.reduce(function (a, b) { return a + b; }, 0);
          var p = ex.map(function (v) { return v / sum; });
          var top = p.indexOf(Math.max.apply(null, p));
          return [
            title('Temperature reshapes a softmax'),
            S.vector({ key: 'z', x: 90, y: 170, values: z, cell: 54, cellH: 40, tone: 'accent', label: 'logits', digits: 1, labels: ['cat', 'mat', 'sun', 'and'] }),
            S.html({
              key: 'ui', x: 90, y: 300, w: 310, h: 78,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">temperature T = <span id="tv">1.00</span></div>' +
                '<input id="tslider" type="range" min="0.2" max="2.5" step="0.05" value="1" style="width:100%">' +
                '<div style="font-size:11.5px;color:var(--muted);margin-top:3px">low = confident · high = flat</div>'
            }),
            S.arrow({ key: 'ar', from: 'z', to: 'bars', label: 'softmax(z / T)', tone: 'orange', width: 2.5 }),
            S.bars({
              key: 'bars', x: 560, y: 150, w: 330, h: 250, values: p, labels: ['cat', 'mat', 'sun', 'and'],
              max: 1, tone: 'green', hl: top, digits: 3, label: 'probabilities (always sum to 1)'
            }),
            S.text({ key: 'n', x: 560, y: 440, anchor: 'tl', w: 340, cls: 'wrap neutraltext', size: 13, text: 'T → 0 makes the top bar swallow everything (greedy). Large T flattens the bars towards equal, which is where the model starts to ramble.' })
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var slider = el.querySelector('#tslider');
          var out = el.querySelector('#tv');
          if (!slider) return;
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          slider.value = String(T);
          out.textContent = T.toFixed(2);
          function onInput() {
            ctx.state.T = parseFloat(slider.value);
            out.textContent = ctx.state.T.toFixed(2);
            ctx.refresh();
          }
          slider.addEventListener('input', onInput);
          return function () { slider.removeEventListener('input', onInput); };
        }
      }
    ],

    summary: [
      'The stage is always <b>1000 × 600</b> logical pixels, scaled to fit. Place things with exact coordinates.',
      'Every primitive has a <b>key</b>. Same key next step = the element moves and morphs; new key = it enters; missing key = it leaves.',
      'Matrix cells are keyed <code>A[r][c]</code> and bars <code>b.bar[i]</code>, so single cells can be highlighted or flown across the stage.',
      'Arrows join <b>keys</b>, not coordinates, so they follow whatever they are attached to.',
      '<code>onEnter</code> plus <code>ctx.state</code> and <code>ctx.refresh()</code> make a step interactive.',
      'Run <code>node tools/check.mjs</code> and then actually look at <code>tools/shot.mjs</code> output before calling a lesson done.'
    ],

    quiz: [
      {
        q: 'A box has key <code>enc</code> in step 4. In step 5 you emit a box with key <code>enc</code> at a different x. What happens?',
        options: ['It fades out and a new box fades in at the new position', 'The same element slides to the new position', 'An error — keys cannot be reused', 'Both boxes are shown'],
        answer: 1,
        why: 'Matching keys are the whole point of the keyed diff: the existing DOM element transitions to the new props, which is what makes the diagram <i>move</i> instead of flickering.'
      },
      {
        q: 'Why does <code>A</code> (2 × 3) multiply with <code>B</code> (3 × 2) but not with a 2 × 2 matrix?',
        options: ['Because the result has to be square', 'Because A has more columns than rows', 'Because the inner dimensions must match: A has 3 columns, so the other matrix needs 3 rows', 'Because matrix multiplication always needs equal shapes'],
        answer: 2,
        why: 'Each output cell is a dot product between a row of A (3 numbers) and a column of B, so a column of B must also hold 3 numbers — B must have 3 rows. The output takes the two outer dimensions, 2 × 2.'
      },
      {
        q: 'You want a cell of C to appear as if it flew out of a working line keyed <code>work</code>. What do you use?',
        options: ['<code>from: \'work\'</code>', '<code>delay: 400</code>', '<code>pulse: true</code>', '<code>z: 10</code>'],
        answer: 0,
        why: '<code>from</code> takes a key (or an [x, y] pair) and starts the entering element at that position before it travels to its real one. <code>delay</code> only staggers timing, and <code>pulse</code>/<code>z</code> do not move anything.'
      },
      {
        q: 'What does <code>node tools/check.mjs</code> catch that just reading your code will not?',
        options: ['Spelling mistakes in the explanations', 'Duplicate keys, arrows pointing at keys that do not exist, text overflowing its box and elements off the stage', 'Whether the lesson is interesting', 'Wrong arithmetic in your examples'],
        answer: 1,
        why: 'It renders every step and measures the real DOM, so it finds layout and wiring problems. It cannot judge your prose or check your maths — for arithmetic, compute the numbers with node, and for prose, read it back as a beginner.'
      }
    ]
  });
})();
