/* Lesson 01-foundations/02 — Matrix Multiplication.
   Toy numbers (docs/TOY-NUMBERS.md): A = [[1,2,3],[4,5,6]] (2×3), B = [[1,0],[0,1],[2,1]] (3×2)
   -> AB = [[7,5],[16,11]]. Attention toy X (3×4) · Wq (4×2) = Q (3×2).
   Every derived number is computed below, so the panel text and the stage cannot disagree. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ maths */
  function matmul(X, Y) {
    return X.map(function (row) {
      return Y[0].map(function (_, j) {
        return row.reduce(function (s, v, k) { return s + v * Y[k][j]; }, 0);
      });
    });
  }
  function col(M, j) { return M.map(function (r) { return r[j]; }); }
  function T(M) { return M[0].map(function (_, j) { return col(M, j); }); }
  function r2(x) { return Math.round(x * 100) / 100; }
  function f(x, d) { return Number(x).toFixed(d == null ? 2 : d); }

  var A = [[1, 2, 3], [4, 5, 6]];
  var B = [[1, 0], [0, 1], [2, 1]];
  var C = matmul(A, B);                 // [[7,5],[16,11]]
  var BA = matmul(B, A);                // 3×3
  var AT = T(A);                        // 3×2
  var V = col(B, 0);                    // [1,0,2]
  var AV = A.map(function (row) { return row.reduce(function (s, x, k) { return s + x * V[k]; }, 0); }); // [7,16]

  var X = [[0.2, 0.2, 0.0, 0.4], [1.0, 0.1, 0.9, 0.2], [0.1, 0.8, 0.2, 0.6]];
  var WQ = [[1, 0], [0, 1], [1, 0], [0, 1]];
  var Q = matmul(X, WQ).map(function (r) { return r.map(r2); }); // [[0.2,0.6],[1.9,0.3],[0.3,1.4]]

  /* "1×1 + 2×0 + 3×2 = 7" for C[i][j] (or any pair of matrices) */
  function work(P, R, i, j, d) {
    var terms = P[i].map(function (v, k) { return (d ? f(v, 1) : v) + '×' + (d ? f(R[k][j], 0) : R[k][j]); });
    var val = P[i].reduce(function (s, v, k) { return s + v * R[k][j]; }, 0);
    return terms.join(' + ') + ' = ' + (d ? f(val, d) : val);
  }
  function blank(r, c) { var o = []; for (var i = 0; i < r; i++) { o.push([]); for (var j = 0; j < c; j++) o[i].push(''); } return o; }
  /* M with only cells in `done` (list of [r,c]) filled */
  function partial(M, done) {
    var o = blank(M.length, M[0].length);
    done.forEach(function (rc) { o[rc[0]][rc[1]] = M[rc[0]][rc[1]]; });
    return o;
  }
  function cp(o, extra) { var s = {}, k; for (k in o) s[k] = o[k]; for (k in extra) s[k] = extra[k]; return s; }

  /* ---------------------------------------------------------------- layout */
  var CELL = 60, CH = 46;
  /* the classic layout: A to the left of C (rows line up), B above C (columns line up) */
  var GC = { key: 'C', x: 560, y: 340, cell: CELL, cellH: CH, tone: 'green', label: 'C = A · B', showShape: true };
  var GA = { key: 'A', x: 324, y: 340, data: A, cell: CELL, cellH: CH, tone: 'accent', label: 'A', showShape: true };
  var GB = { key: 'B', x: 560, y: 136, data: B, cell: CELL, cellH: CH, tone: 'purple', label: 'B', showShape: true };

  function title(S, t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function side(S, txt, y) {
    return S.text({ key: 'side', x: 40, y: y || 130, w: 250, cls: 'wrap neutraltext', size: 14, text: txt });
  }
  function workBox(S, txt, o) {
    o = o || {};
    return S.box({ key: 'work', x: o.x || 540, y: o.y || 490, anchor: 'top', w: o.w || 470, h: 54, text: txt, tone: o.tone || 'orange', mono: true, size: o.size || 17, bold: true, label: o.label });
  }

  /* one step of the cell-by-cell multiply */
  function cellScene(S, i, j, done, o) {
    o = o || {};
    var a = cp(GA, { hl: { rows: [i], tone: 'orange' }, focus: true });
    var b = cp(GB, { hl: { cols: [j], tone: 'orange' }, focus: true });
    var c = cp(GC, { data: partial(C, done), hl: { cells: [[i, j]], tone: 'orange' } });
    if (o.landFrom) c.cellFrom = o.landFrom;
    var out = [S.matrix(a), S.matrix(b), S.matrix(c)];
    out.push(S.arrow({ key: 'rowArr', from: 'A[' + i + '][2]@right', to: 'C[' + i + '][' + j + ']@left', tone: 'orange', dashed: true, gap: 6 }));
    out.push(S.arrow({ key: 'colArr', from: 'B[2][' + j + ']@bottom', to: 'C[' + i + '][' + j + ']@top', tone: 'orange', dashed: true, gap: 6 }));
    return out;
  }

  /* ---------------------------------------------------------- the lesson */
  LV.create({
    glossary: {
      'matrix': 'A rectangular grid of numbers, described by its shape: rows × columns. A 2 × 3 matrix has 2 rows and 3 columns.',
      'shape': 'The size of a matrix written rows × columns, e.g. 2 × 3. In code: A.shape == (2, 3).',
      'row': 'A horizontal line of a matrix. Row i is itself a vector.',
      'column': 'A vertical line of a matrix. Column j is itself a vector.',
      'dot product': 'From lesson 1: multiply two equal-length vectors slot by slot and add. One number comes out.',
      'inner dimensions': 'In (m × n) · (n × p), the two n\'s in the middle. They must be equal for the product to exist.',
      'transpose': 'Flip a matrix over its diagonal so rows become columns. A 2 × 3 matrix becomes 3 × 2. Written Aᵀ.',
      'weight matrix': 'A matrix of learned numbers inside a model. Multiplying by it transforms every input vector the same way.',
      'batch': 'Several inputs processed together, stacked as the rows of one matrix, so one matrix multiplication handles them all.',
      'FLOP': 'One floating-point operation: a single multiply or add. Model cost is counted in FLOPs.'
    },

    steps: [
      /* ============================ 1. What a matrix is ============================ */
      {
        chapter: 'What a matrix is',
        title: 'A matrix is a grid of numbers',
        text: '<p>In lesson 1 a vector was a <i>list</i> of numbers. A <span class="term">matrix</span> is a <i>grid</i> of them.</p>' +
          '<p>This is <span class="c-accent">A</span>. It has 2 <span class="term">row</span>s and 3 <span class="term">column</span>s, so its <span class="term">shape</span> is <b>2 × 3</b>. ' +
          'Shape is always said rows first, then columns.</p>' +
          '<div class="note key">Get into the habit of saying the shape out loud every time you see a matrix. Almost every bug in matrix code is a shape bug.</div>',
        scene: function (S) {
          return [
            title(S, 'A: a 2 × 3 matrix'),
            S.matrix(cp(GA, { x: 398, y: 220, rowLabels: ['row 0', 'row 1'], colLabels: ['col 0', 'col 1', 'col 2'] })),
            S.text({ key: 'note', x: 500, y: 420, anchor: 'top', w: 620, cls: 'wrap center neutraltext', size: 15, text: '2 rows × 3 columns = 6 numbers. Shape: 2 × 3.' })
          ];
        }
      },
      {
        chapter: 'What a matrix is',
        title: 'Finding one number: row, then column',
        text: '<p>Every number has an address: <code>A[row][column]</code>, counting from 0. The highlighted cell is <span class="c-orange">A[1][2] = ' + A[1][2] + '</span> — row 1, column 2.</p>' +
          '<p>Why count from 0? Because that is how Python, numpy and PyTorch index. <code>A[0][0]</code> is the top-left corner.</p>' +
          '<div class="note warn"><code>A[1][2]</code> and <code>A[2][1]</code> are different cells. Here <code>A[2][1]</code> does not even exist — A has no row 2. Row first, always.</div>',
        scene: function (S) {
          return [
            title(S, 'A[1][2] = ' + A[1][2] + '   (row 1, column 2)'),
            S.matrix(cp(GA, { x: 398, y: 220, rowLabels: ['row 0', 'row 1'], colLabels: ['col 0', 'col 1', 'col 2'], hl: { cells: [[1, 2]], tone: 'orange' }, focus: true })),
            S.text({ key: 'note', x: 500, y: 420, anchor: 'top', w: 620, cls: 'wrap center neutraltext', size: 15, text: 'In numpy: A[1, 2] → 6. Row index first, column index second.' })
          ];
        }
      },
      {
        chapter: 'What a matrix is',
        title: 'A matrix is a stack of vectors',
        text: '<p>Each row of A is a vector you already know how to handle: <span class="c-orange">row 0 = [1, 2, 3]</span>, row 1 = [4, 5, 6]. ' +
          'So a 2 × 3 matrix is just <b>two 3-d vectors stacked</b> on top of each other.</p>' +
          '<p>You can also read it by columns: three 2-d vectors side by side. Both readings are useful, and matrix multiplication uses <i>both</i> — rows of the left matrix, columns of the right.</p>',
        scene: function (S) {
          return [
            title(S, 'Two rows, each one a vector'),
            S.matrix(cp(GA, { x: 398, y: 220, rowLabels: ['row 0', 'row 1'], colLabels: ['col 0', 'col 1', 'col 2'], hl: { rows: [0], tone: 'orange' }, focus: true })),
            S.vector({ key: 'r0', x: 500, y: 410, anchor: 'top', values: A[0], cell: CELL, cellH: CH, tone: 'orange', label: 'row 0 as a vector', showShape: '(3,)', from: 'A' }),
            S.arrow({ key: 'r0a', from: 'A@bottom', to: 'r0@top', tone: 'orange', dashed: true })
          ];
        }
      },
      {
        chapter: 'What a matrix is',
        title: 'In an LLM: one row per token',
        text: '<p>Here is why matrices matter. Take the three tokens <span class="c-accent">"the cat sat"</span> and their 4-d vectors from the toy embedding table (plus position). ' +
          'Stack them and you get a matrix <span class="c-accent">X</span> of shape <b>3 × 4</b>: one row per token, one column per dimension.</p>' +
          '<p>The model never handles one word at a time. It handles this whole grid at once — and the operation it uses on the grid is matrix multiplication.</p>' +
          '<div class="note scale">In a real model, X for one prompt might be 2048 tokens × 4096 dimensions: about 8 million numbers, all in one matrix.</div>',
        scene: function (S) {
          return [
            title(S, 'X: three tokens, one row each'),
            S.matrix(cp(GA, { x: 150, y: 220, rowLabels: ['row 0', 'row 1'], colLabels: ['col 0', 'col 1', 'col 2'] })),
            S.matrix({ key: 'X', x: 520, y: 200, data: X, cell: CELL, cellH: CH, digits: 1, tone: 'accent', label: 'X', rowLabels: ['the', 'cat', 'sat'], colLabels: ['d0', 'd1', 'd2', 'd3'], showShape: '3 × 4  (tokens × dims)', hl: { rows: [1], tone: 'orange' } }),
            S.text({ key: 'note', x: 500, y: 450, anchor: 'top', w: 720, cls: 'wrap center neutraltext', size: 15, text: 'Row 1 is the vector for "cat". The whole sentence is one matrix.' })
          ];
        }
      },

      /* ============================ 2. Matrix times vector ============================ */
      {
        chapter: 'Matrix × vector',
        title: 'A matrix times a vector',
        text: '<p>Start small: multiply A (2 × 3) by one vector <span class="c-purple">v = [1, 0, 2]</span> (shape 3).</p>' +
          '<p>The vector is drawn <b>standing up</b>, above the answer, and A sits to the left. This layout is the trick for the whole lesson: ' +
          'each answer cell sits where a <b>row of A</b> (to its left) meets <b>v</b> (above it).</p>' +
          '<p>The answer has one cell per row of A, so it is a 2-long column, still empty.</p>',
        scene: function (S) {
          return [
            title(S, 'A (2 × 3) · v (3) = ?'),
            S.matrix(GA),
            S.matrix(cp(GB, { data: [[V[0]], [V[1]], [V[2]]], label: 'v', showShape: '3' })),
            S.matrix(cp(GC, { data: blank(2, 1), label: 'A · v', showShape: '2' })),
            side(S, 'Rows of A point right, into the answer. v points down, into the answer. Where they meet, you take a dot product.')
          ];
        }
      },
      {
        chapter: 'Matrix × vector',
        title: 'Row 0 · v',
        text: '<p>The top answer cell lines up with <span class="c-orange">row 0 of A</span> on its left and with <span class="c-orange">v</span> above it. ' +
          'Take their <span class="term">dot product</span>, exactly as in lesson 1:</p>' +
          '<div class="formula">[1, 2, 3] · [1, 0, 2] = 1×1 + 2×0 + 3×2 = 1 + 0 + 6 = ' + AV[0] + '</div>' +
          '<p>Both lists are 3 long — that is why it works.</p>',
        scene: function (S) {
          return [
            title(S, 'Row 0 of A · v = ' + AV[0]),
            S.matrix(cp(GA, { hl: { rows: [0], tone: 'orange' }, focus: true })),
            S.matrix(cp(GB, { data: [[V[0]], [V[1]], [V[2]]], label: 'v', showShape: '3', hl: { cols: [0], tone: 'orange' } })),
            S.matrix(cp(GC, { data: [[AV[0]], ['']], label: 'A · v', showShape: '2', hl: { cells: [[0, 0]], tone: 'orange' }, cellFrom: 'work' })),
            S.arrow({ key: 'rowArr', from: 'A[0][2]@right', to: 'C[0][0]@left', tone: 'orange', dashed: true, gap: 6 }),
            S.arrow({ key: 'colArr', from: 'B[2][0]@bottom', to: 'C[0][0]@top', tone: 'orange', dashed: true, gap: 6 }),
            workBox(S, '1×1 + 2×0 + 3×2 = ' + AV[0]),
            side(S, 'One row of A, dotted with v, gives one number of the answer.')
          ];
        }
      },
      {
        chapter: 'Matrix × vector',
        title: 'Row 1 · v',
        text: '<p>Slide down one row. <span class="c-orange">Row 1 = [4, 5, 6]</span> meets the same v:</p>' +
          '<div class="formula">4×1 + 5×0 + 6×2 = 4 + 0 + 12 = ' + AV[1] + '</div>' +
          '<p>The answer is the vector <span class="c-green">[' + AV.join(', ') + ']</span>. A matrix times a vector is <b>one dot product per row</b> — nothing more.</p>',
        scene: function (S) {
          return [
            title(S, 'A · v = [' + AV.join(', ') + ']'),
            S.matrix(cp(GA, { hl: { rows: [1], tone: 'orange' }, focus: true })),
            S.matrix(cp(GB, { data: [[V[0]], [V[1]], [V[2]]], label: 'v', showShape: '3', hl: { cols: [0], tone: 'orange' } })),
            S.matrix(cp(GC, { data: [[AV[0]], [AV[1]]], label: 'A · v', showShape: '2', hl: { cells: [[1, 0]], tone: 'orange' }, cellFrom: 'work' })),
            S.arrow({ key: 'rowArr', from: 'A[1][2]@right', to: 'C[1][0]@left', tone: 'orange', dashed: true, gap: 6 }),
            S.arrow({ key: 'colArr', from: 'B[2][0]@bottom', to: 'C[1][0]@top', tone: 'orange', dashed: true, gap: 6 }),
            workBox(S, '4×1 + 5×0 + 6×2 = ' + AV[1]),
            side(S, 'Two rows → two dot products → a 2-long answer.')
          ];
        }
      },
      {
        chapter: 'Matrix × vector',
        title: 'A matrix turns one vector into another',
        text: '<p>Step back and look at the shapes: a 3-long vector went in, a 2-long vector came out.</p>' +
          '<div class="formula">(2 × 3) · (3) → (2)</div>' +
          '<p>So a matrix is a <b>machine that transforms vectors</b>: it can change their length, rotate them, or squash 3 dimensions into 2. ' +
          'Each row is one "detector" — it scores the input with a dot product, and the answer collects all the scores.</p>' +
          '<div class="note analogy">Think of each row as a judge with a scoring sheet. The input vector is a contestant. Each judge multiplies the contestant\'s attributes by their own weights and adds them up. The output is the list of every judge\'s score.</div>',
        scene: function (S) {
          return [
            title(S, '3 numbers in → 2 numbers out'),
            S.matrix(cp(GA, { hl: [{ rows: [0], tone: 'orange' }, { rows: [1], tone: 'accent' }] })),
            S.matrix(cp(GB, { data: [[V[0]], [V[1]], [V[2]]], label: 'v', showShape: '3 in' })),
            S.matrix(cp(GC, { data: [[AV[0]], [AV[1]]], label: 'A · v', showShape: '2 out' })),
            S.box({ key: 'work', x: 540, y: 490, anchor: 'top', w: 470, h: 54, text: '(2 × 3) · (3)  →  (2)', tone: 'neutral', mono: true, size: 18, bold: true, label: 'shapes' }),
            side(S, 'Row 0 scored v as 7. Row 1 scored it as 16. The answer collects the scores.')
          ];
        }
      },

      /* ============================ 3. The shape rule ============================ */
      {
        chapter: 'The shape rule',
        title: 'Now multiply by a whole matrix',
        text: '<p>Matrix times matrix is the same idea, done once per column. <span class="c-purple">B</span> is <code>[[1, 0], [0, 1], [2, 1]]</code>, shape <b>3 × 2</b>. ' +
          'Its column 0 is the <code>v</code> we just used — a second column has slid in next to it.</p>' +
          '<p>The answer <span class="c-green">C</span> now has a cell for every (row of A, column of B) pair: 2 rows × 2 columns. ' +
          'Column 0 of C is the <code>[7, 16]</code> we already worked out.</p>',
        scene: function (S) {
          return [
            title(S, 'A (2 × 3) · B (3 × 2) = C (2 × 2)'),
            S.matrix(GA),
            S.matrix(cp(GB, { hl: { cols: [1], tone: 'purple' } })),
            S.matrix(cp(GC, { data: [[C[0][0], ''], [C[1][0], '']] })),
            side(S, 'B\'s first column is v from before, so C\'s first column is already known: [7, 16]. Column 1 of C is still empty.')
          ];
        }
      },
      {
        chapter: 'The shape rule',
        title: 'Inner dimensions must match',
        text: '<p>Write the two shapes side by side: <code>(2 × <span class="c-orange">3</span>) · (<span class="c-orange">3</span> × 2)</code>.</p>' +
          '<ul><li>The <span class="term">inner dimensions</span> (the two middle numbers, <span class="c-orange">3 and 3</span>) must be <b>equal</b>. A row of A has 3 numbers; a column of B has 3 numbers; only then can they be dotted.</li>' +
          '<li>The <b>outer</b> numbers (2 and 2) give the shape of the answer.</li></ul>' +
          '<div class="formula">(m × n) · (n × p) → (m × p)</div>',
        scene: function (S) {
          return [
            title(S, '(2 × 3) · (3 × 2) → (2 × 2)'),
            S.token({ key: 'sA', x: 330, y: 200, anchor: 'center', html: '(2 × <b>3</b>)', tone: 'accent', size: 26, mono: true, label: 'A' }),
            S.token({ key: 'sB', x: 560, y: 200, anchor: 'center', html: '(<b>3</b> × 2)', tone: 'purple', size: 26, mono: true, label: 'B' }),
            S.text({ key: 'sdot', x: 445, y: 200, anchor: 'center', text: '·', size: 32, bold: true, tone: 'muted' }),
            S.text({ key: 'seq', x: 680, y: 200, anchor: 'center', text: '→', size: 26, bold: true, tone: 'muted' }),
            S.token({ key: 'sC', x: 790, y: 200, anchor: 'center', text: '(2 × 2)', tone: 'green', size: 26, mono: true, label: 'C' }),
            S.box({ key: 'inner', x: 445, y: 300, anchor: 'top', w: 300, h: 60, text: 'inner: 3 = 3  ✓', tone: 'orange', bold: true, size: 18, sub: 'row length of A = column length of B' }),
            S.box({ key: 'outer', x: 790, y: 300, anchor: 'top', w: 220, h: 60, text: 'outer: 2 × 2', tone: 'green', bold: true, size: 18, sub: 'the answer\'s shape' }),
            S.arrow({ key: 'ia1', from: 'sA@bottom', to: 'inner@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'ia2', from: 'sB@bottom', to: 'inner@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'oa', from: 'sC@bottom', to: 'outer@top', tone: 'green', dashed: true })
          ];
        }
      },
      {
        chapter: 'The shape rule',
        title: 'When the shapes do not fit',
        text: '<p>Try <code>A · A</code>: that is <code>(2 × <span class="c-red">3</span>) · (<span class="c-red">2</span> × 3)</code>. The inner numbers are 3 and 2. ' +
          'A row of the first A has 3 numbers, a column of the second has 2 — they cannot be dotted, so there is no product at all.</p>' +
          '<div class="note warn">This is the single most common error in deep-learning code. PyTorch says <code>mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)</code>. ' +
          'The fix is almost never "reshape until it runs" — find which matrix has the wrong orientation. Often you meant the <span class="term">transpose</span> (chapter 5).</div>',
        scene: function (S) {
          return [
            title(S, '(2 × 3) · (2 × 3): no product', 'red'),
            S.token({ key: 'sA', x: 330, y: 200, anchor: 'center', html: '(2 × <b>3</b>)', tone: 'accent', size: 26, mono: true, label: 'A' }),
            S.token({ key: 'sB', x: 560, y: 200, anchor: 'center', html: '(<b>2</b> × 3)', tone: 'red', size: 26, mono: true, label: 'A again' }),
            S.text({ key: 'sdot', x: 445, y: 200, anchor: 'center', text: '·', size: 32, bold: true, tone: 'muted' }),
            S.text({ key: 'seq', x: 680, y: 200, anchor: 'center', text: '→', size: 26, bold: true, tone: 'muted' }),
            S.token({ key: 'sC', x: 790, y: 200, anchor: 'center', text: '✗', tone: 'red', size: 26, mono: true, label: 'nothing' }),
            S.box({ key: 'inner', x: 445, y: 300, anchor: 'top', w: 300, h: 60, text: 'inner: 3 ≠ 2  ✗', tone: 'red', bold: true, size: 18, sub: 'a row has 3 numbers, a column has 2' }),
            S.box({ key: 'err', x: 500, y: 430, anchor: 'top', w: 700, h: 54, text: 'RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)', tone: 'red', mono: true, size: 14 })
          ];
        }
      },

      /* ============================ 4. Cell by cell ============================ */
      {
        chapter: 'Cell by cell',
        title: 'The empty answer',
        text: '<p>Back to <code>A · B</code>. To keep this honest we start over with C completely empty and fill all four cells, one dot product each.</p>' +
          '<p>Remember the layout: <span class="c-accent">A</span>\'s rows point right into C, <span class="c-purple">B</span>\'s columns point down into C. ' +
          'Cell <code>C[i][j]</code> is where row i meets column j.</p>',
        scene: function (S) {
          return [
            title(S, 'A (2 × 3) · B (3 × 2) = C (2 × 2)'),
            S.matrix(GA), S.matrix(GB), S.matrix(cp(GC, { data: blank(2, 2) })),
            side(S, 'Four empty cells. Each one will be a dot product of one row of A with one column of B.')
          ];
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'C[0][0]: row 0 meets column 0',
        text: '<p>For <span class="c-orange">C[0][0]</span> take row 0 of A, <code>[1, 2, 3]</code>, and column 0 of B, <code>[1, 0, 2]</code>. Everything else is dimmed.</p>' +
          '<div class="formula">' + work(A, B, 0, 0) + '</div>' +
          '<p>(The same 7 as before, of course — column 0 of B <i>is</i> v.)</p>',
        scene: function (S) {
          return [title(S, 'C[0][0] = row 0 · column 0 = ' + C[0][0])].concat(
            cellScene(S, 0, 0, [[0, 0]], { landFrom: 'work' }),
            [workBox(S, work(A, B, 0, 0)), side(S, 'Row 0 of A: [1, 2, 3]\nColumn 0 of B: [1, 0, 2]\nPair up, multiply, add.')]);
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'C[0][1]: same row, next column',
        text: '<p>Keep row 0, slide to <span class="c-orange">column 1</span> of B, <code>[0, 1, 1]</code>. The highlight on B moves; A stays put.</p>' +
          '<div class="formula">' + work(A, B, 0, 1) + '</div>' +
          '<p>Row 0 of C is done: <code>[' + C[0].join(', ') + ']</code>.</p>',
        scene: function (S) {
          return [title(S, 'C[0][1] = row 0 · column 1 = ' + C[0][1])].concat(
            cellScene(S, 0, 1, [[0, 0], [0, 1]], { landFrom: 'work' }),
            [workBox(S, work(A, B, 0, 1)), side(S, 'Row 0 of A: [1, 2, 3]\nColumn 1 of B: [0, 1, 1]')]);
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'C[1][0]: next row, column 0',
        text: '<p>Down to <span class="c-orange">row 1</span> of A, <code>[4, 5, 6]</code>, back to column 0 of B.</p>' +
          '<div class="formula">' + work(A, B, 1, 0) + '</div>',
        scene: function (S) {
          return [title(S, 'C[1][0] = row 1 · column 0 = ' + C[1][0])].concat(
            cellScene(S, 1, 0, [[0, 0], [0, 1], [1, 0]], { landFrom: 'work' }),
            [workBox(S, work(A, B, 1, 0)), side(S, 'Row 1 of A: [4, 5, 6]\nColumn 0 of B: [1, 0, 2]')]);
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'C[1][1]: the last cell',
        text: '<p>Row 1 of A against column 1 of B:</p>' +
          '<div class="formula">' + work(A, B, 1, 1) + '</div>' +
          '<p>C is complete: <span class="c-green">C = [[' + C[0].join(', ') + '], [' + C[1].join(', ') + ']]</span>. Four cells, four dot products.</p>',
        scene: function (S) {
          return [title(S, 'C = [[' + C[0].join(', ') + '], [' + C[1].join(', ') + ']]', 'green')].concat(
            cellScene(S, 1, 1, [[0, 0], [0, 1], [1, 0], [1, 1]], { landFrom: 'work' }),
            [workBox(S, work(A, B, 1, 1)), side(S, 'Row 1 of A: [4, 5, 6]\nColumn 1 of B: [0, 1, 1]')]);
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'The rule, in one line',
        text: '<p>Every cell followed the same recipe:</p>' +
          '<div class="formula">C[i][j] = row i of A · column j of B = Σₖ A[i][k] · B[k][j]</div>' +
          '<p>k runs along the inner dimension (0, 1, 2 here) — the 3 that had to match. ' +
          'Counting the work: 4 cells × 3 multiplies = <b>12 multiplies</b> (and 8 adds). In general an (m × n) · (n × p) product costs <b>m × n × p</b> multiply-adds.</p>',
        scene: function (S) {
          return [
            title(S, 'C[i][j] = row i · column j'),
            S.matrix(cp(GA, { hl: [{ rows: [0], tone: 'orange' }, { rows: [1], tone: 'accent' }] })),
            S.matrix(cp(GB, { hl: [{ cols: [0], tone: 'orange' }, { cols: [1], tone: 'purple' }] })),
            S.matrix(cp(GC, { data: C, hl: { cells: [[0, 0]], tone: 'orange' } })),
            S.box({ key: 'work', x: 540, y: 490, anchor: 'top', w: 470, h: 54, text: '2 × 3 × 2 = 12 multiplies', tone: 'neutral', mono: true, size: 17, bold: true, label: 'cost = m × n × p' }),
            side(S, 'Orange row × orange column → orange cell. Every other cell works the same way with its own row and column.')
          ];
        }
      },
      {
        chapter: 'Cell by cell',
        title: 'Try it: click any cell of C',
        text: '<p>Click (or tap) any cell of <span class="c-green">C</span>. Its row of A and column of B light up and the dot product is written out below.</p>' +
          '<p>Check each one yourself before you look at the working. If you can predict all four, you understand matrix multiplication.</p>',
        scene: function (S, ctx) {
          var sel = ctx.state.sel || [0, 1];
          var i = sel[0], j = sel[1];
          return [title(S, 'Click a cell of C:  C[' + i + '][' + j + '] = ' + C[i][j])].concat(
            [S.matrix(cp(GA, { hl: { rows: [i], tone: 'orange' }, focus: true })),
              S.matrix(cp(GB, { hl: { cols: [j], tone: 'orange' }, focus: true })),
              S.matrix(cp(GC, { data: C, hl: { cells: [[i, j]], tone: 'orange' } })),
              S.arrow({ key: 'rowArr', from: 'A[' + i + '][2]@right', to: 'C[' + i + '][' + j + ']@left', tone: 'orange', dashed: true, gap: 6 }),
              S.arrow({ key: 'colArr', from: 'B[2][' + j + ']@bottom', to: 'C[' + i + '][' + j + ']@top', tone: 'orange', dashed: true, gap: 6 }),
              workBox(S, work(A, B, i, j), { label: 'row ' + i + ' · column ' + j }),
              side(S, 'Each cell of C is clickable. Pick one, predict its value, then check.')]);
        },
        onEnter: function (ctx) {
          var cleanups = [];
          [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(function (rc) {
            var el = ctx.el('C[' + rc[0] + '][' + rc[1] + ']');
            if (!el) return;
            el.style.cursor = 'pointer';
            function onClick() { ctx.state.sel = rc; ctx.refresh(); }
            el.addEventListener('click', onClick);
            cleanups.push(function () { el.removeEventListener('click', onClick); el.style.cursor = ''; });
          });
          return function () { cleanups.forEach(function (fn) { fn(); }); };
        }
      },

      /* ============================ 5. Other ways to see it ============================ */
      {
        chapter: 'Other ways to see it',
        title: 'Column view: A times each column of B',
        text: '<p>Look at C one <b>column</b> at a time. Column 0 of C, <code>[' + col(C, 0).join(', ') + ']</code>, is exactly <code>A · v</code> from chapter 2, because column 0 of B is v.</p>' +
          '<p>So <code>A · B</code> is just "A times a vector", done once for <b>each column of B</b>, with the answers placed side by side. ' +
          'Matrix × matrix is nothing new — it is matrix × vector, several times.</p>',
        scene: function (S) {
          return [
            title(S, 'Column j of C = A · (column j of B)'),
            S.matrix(GA),
            S.matrix(cp(GB, { hl: { cols: [0], tone: 'orange' }, focus: true })),
            S.matrix(cp(GC, { data: C, hl: { cols: [0], tone: 'orange' }, focus: true })),
            S.arrow({ key: 'colArr', from: 'B[2][0]@bottom', to: 'C[0][0]@top', tone: 'orange', dashed: true, gap: 6 }),
            S.box({ key: 'work', x: 540, y: 490, anchor: 'top', w: 470, h: 54, text: 'A · [1, 0, 2] = [' + col(C, 0).join(', ') + ']', tone: 'orange', mono: true, size: 17, bold: true, label: 'the matrix × vector from chapter 2' }),
            side(S, 'The orange column of B goes in; the orange column of C comes out. Repeat for column 1.')
          ];
        }
      },
      {
        chapter: 'Other ways to see it',
        title: 'Order matters: B · A is different',
        text: '<p>Swap the order. <code>B · A</code> is <code>(3 × <span class="c-orange">2</span>) · (<span class="c-orange">2</span> × 3)</code> — inner 2 = 2, so it exists, but the answer is <b>3 × 3</b>:</p>' +
          '<div class="formula">B · A = [[' + BA[0].join(', ') + '], [' + BA[1].join(', ') + '], [' + BA[2].join(', ') + ']]</div>' +
          '<p>Not even the same shape as A · B (2 × 2). For ordinary numbers 2 × 3 = 3 × 2, but for matrices <b>A · B ≠ B · A</b> in general.</p>' +
          '<div class="note warn">So <code>x @ W</code> and <code>W @ x</code> are different computations, and usually only one of them has matching shapes. Read the order in a formula as carefully as the symbols.</div>',
        scene: function (S) {
          var GBA = { key: 'BA', x: 560, y: 300, data: BA, cell: CELL, cellH: CH, tone: 'green', label: 'B · A', showShape: true, hl: { cells: [[2, 0]], tone: 'orange' } };
          return [
            title(S, 'B (3 × 2) · A (2 × 3) = 3 × 3'),
            S.matrix(cp(GB, { x: 388, y: 300, hl: { rows: [2], tone: 'orange' }, focus: true })),
            S.matrix(cp(GA, { x: 560, y: 150, hl: { cols: [0], tone: 'orange' }, focus: true })),
            S.matrix(GBA),
            S.box({ key: 'work', x: 200, y: 320, anchor: 'top', w: 280, h: 54, text: '2×1 + 1×4 = ' + BA[2][0], tone: 'orange', mono: true, size: 16, bold: true, label: 'BA[2][0] = row 2 of B · col 0 of A' }),
            S.text({ key: 'side', x: 40, y: 430, w: 300, cls: 'wrap neutraltext', size: 14, text: 'Now B is on the left (its rows point right) and A is on top (its columns point down). Same rule, different answer.' })
          ];
        }
      },
      {
        chapter: 'Other ways to see it',
        title: 'The transpose flips rows and columns',
        text: '<p>The <span class="term">transpose</span> <code>Aᵀ</code> turns every row into a column: row 0 <code>[1, 2, 3]</code> becomes column 0. A (2 × 3) becomes Aᵀ (<b>3 × 2</b>).</p>' +
          '<p>Why care? Because it fixes shape mismatches the honest way. <code>A · A</code> failed, but <code>A · Aᵀ</code> is <code>(2 × 3) · (3 × 2)</code> — it works, ' +
          'and each cell is a dot product of one row of A with another row of A.</p>' +
          '<p>That is exactly how attention compares every token with every other token: <code>Q · Kᵀ</code>, which you will meet in the self-attention lesson.</p>',
        scene: function (S) {
          return [
            title(S, 'A (2 × 3)  →  Aᵀ (3 × 2)'),
            S.matrix(cp(GA, { x: 150, y: 200, hl: { rows: [0], tone: 'orange' } })),
            S.matrix({ key: 'AT', x: 600, y: 170, data: AT, cell: CELL, cellH: CH, tone: 'accent', label: 'Aᵀ', showShape: true, hl: { cols: [0], tone: 'orange' } }),
            S.arrow({ key: 'ta', from: 'A@right', to: 'AT@left', tone: 'orange', label: 'transpose', width: 2.5 }),
            S.text({ key: 'side', x: 500, y: 430, anchor: 'top', w: 720, cls: 'wrap center neutraltext', size: 15, text: 'Row 0 of A (orange) is column 0 of Aᵀ. In numpy: A.T  — shape (2, 3) becomes (3, 2).' })
          ];
        }
      },

      /* ============================ 6. In real models ============================ */
      {
        chapter: 'Matrix multiplication in AI',
        title: 'A layer is X · W',
        text: '<p>Back to the token matrix <span class="c-accent">X</span> (3 tokens × 4 dims). A model layer multiplies it by a <span class="term">weight matrix</span> ' +
          '<span class="c-purple">W</span> of learned numbers. Here W is the attention query matrix <code>W_q</code>, shape <b>4 × 2</b>.</p>' +
          '<div class="formula">(3 × 4) · (4 × 2) → (3 × 2)</div>' +
          '<p>Inner 4 = 4 ✓. The answer <span class="c-green">Q</span> has one row per token — every token got transformed from 4 numbers to 2, by the <i>same</i> weights, in one operation.</p>',
        scene: function (S) {
          var GQ = { key: 'Qm', x: 600, y: 330, data: Q, cell: 52, cellH: 38, digits: 1, tone: 'green', label: 'Q = X · W_q', showShape: true };
          return [
            title(S, 'X (3 × 4) · W_q (4 × 2) = Q (3 × 2)'),
            S.matrix({ key: 'X', x: 288, y: 330, data: X, cell: 52, cellH: 38, digits: 1, tone: 'accent', label: 'X', rowLabels: ['the', 'cat', 'sat'], showShape: true }),
            S.matrix({ key: 'Wq', x: 600, y: 112, data: WQ, cell: 52, cellH: 38, digits: 0, tone: 'purple', label: 'W_q (learned)', showShape: true }),
            S.matrix(GQ),
            S.text({ key: 'side', x: 40, y: 120, w: 230, cls: 'wrap neutraltext', size: 14, text: 'Same layout as before: X\'s rows point right, W\'s columns point down, Q collects the dot products.' })
          ];
        }
      },
      {
        chapter: 'Matrix multiplication in AI',
        title: 'One cell of Q, by hand',
        text: '<p>Check one cell. <span class="c-orange">Q[1][0]</span> is the "cat" row of X, <code>[1.0, 0.1, 0.9, 0.2]</code>, dotted with column 0 of W_q, <code>[1, 0, 1, 0]</code>:</p>' +
          '<div class="formula">' + work(X, WQ, 1, 0, 1) + '</div>' +
          '<p>It is the same row-times-column recipe as with A and B, just with 4-long rows instead of 3. These Q values are the ones the self-attention lesson starts from.</p>',
        scene: function (S) {
          var GQ = { key: 'Qm', x: 600, y: 330, data: Q, cell: 52, cellH: 38, digits: 1, tone: 'green', label: 'Q = X · W_q', showShape: true, hl: { cells: [[1, 0]], tone: 'orange' } };
          return [
            title(S, 'Q[1][0] = "cat" · column 0 of W_q = ' + f(Q[1][0], 1)),
            S.matrix({ key: 'X', x: 288, y: 330, data: X, cell: 52, cellH: 38, digits: 1, tone: 'accent', label: 'X', rowLabels: ['the', 'cat', 'sat'], showShape: true, hl: { rows: [1], tone: 'orange' }, focus: true }),
            S.matrix({ key: 'Wq', x: 600, y: 112, data: WQ, cell: 52, cellH: 38, digits: 0, tone: 'purple', label: 'W_q (learned)', showShape: true, hl: { cols: [0], tone: 'orange' }, focus: true }),
            S.matrix(GQ),
            S.arrow({ key: 'rowArr', from: 'X[1][3]@right', to: 'Qm[1][0]@left', tone: 'orange', dashed: true, gap: 6 }),
            S.arrow({ key: 'colArr', from: 'Wq[3][0]@bottom', to: 'Qm[0][0]@top', tone: 'orange', dashed: true, gap: 6 }),
            S.box({ key: 'work', x: 470, y: 526, anchor: 'top', w: 560, h: 48, text: work(X, WQ, 1, 0, 1), tone: 'orange', mono: true, size: 15, bold: true }),
            S.text({ key: 'side', x: 40, y: 120, w: 230, cls: 'wrap neutraltext', size: 14, text: 'Row "cat" of X × column 0 of W_q → Q[1][0]. Four multiplies this time, because the inner dimension is 4.' })
          ];
        }
      },
      {
        chapter: 'Matrix multiplication in AI',
        title: 'Why one big multiply beats many small ones',
        text: '<p>We could have multiplied each token\'s vector by W_q separately — three matrix × vector products. Stacking the tokens into X as a <span class="term">batch</span> does all three in <b>one</b> matrix multiplication.</p>' +
          '<p>That matters because GPUs are built for exactly this: thousands of tiny dot products running at the same time. One big multiply keeps them all busy; many small ones leave them idle.</p>' +
          '<div class="note scale">Cost is m × n × p multiply-adds. Our toy: 3 × 4 × 2 = <b>' + (3 * 4 * 2) + '</b>. One real projection for a 2048-token prompt with 4096-d vectors and a 4096 × 4096 weight: ' +
          '2048 × 4096 × 4096 ≈ <b>' + f(2048 * 4096 * 4096 / 1e9, 1) + ' billion</b> multiply-adds — and a model does several of these per layer, for dozens of layers. ' +
          'Nearly all of an LLM\'s compute (its <span class="term">FLOP</span>s) is matrix multiplication.</div>',
        scene: function (S) {
          return [
            title(S, 'Three tokens, one multiplication'),
            S.matrix({ key: 'X', x: 288, y: 330, data: X, cell: 52, cellH: 38, digits: 1, tone: 'accent', label: 'X', rowLabels: ['the', 'cat', 'sat'], showShape: true, hl: [{ rows: [0], tone: 'orange' }, { rows: [1], tone: 'pink' }, { rows: [2], tone: 'teal' }] }),
            S.matrix({ key: 'Wq', x: 600, y: 112, data: WQ, cell: 52, cellH: 38, digits: 0, tone: 'purple', label: 'W_q (learned)', showShape: true }),
            S.matrix({ key: 'Qm', x: 600, y: 330, data: Q, cell: 52, cellH: 38, digits: 1, tone: 'green', label: 'Q = X · W_q', showShape: true, hl: [{ rows: [0], tone: 'orange' }, { rows: [1], tone: 'pink' }, { rows: [2], tone: 'teal' }] }),
            S.box({ key: 'work', x: 470, y: 526, anchor: 'top', w: 560, h: 48, text: 'toy: 3 × 4 × 2 = 24   ·   real: ≈ ' + f(2048 * 4096 * 4096 / 1e9, 1) + ' billion', tone: 'neutral', mono: true, size: 15, bold: true }),
            S.text({ key: 'side', x: 40, y: 120, w: 230, cls: 'wrap neutraltext', size: 14, text: 'Each coloured row of X produces the matching row of Q. All three rows are computed in the same operation.' })
          ];
        }
      },
      {
        chapter: 'Matrix multiplication in AI',
        title: 'In code: the @ operator',
        text: '<p>In numpy and PyTorch the <code>@</code> operator is matrix multiplication. Shapes are checked for you, and the error names them when they do not fit.</p>' +
          '<ul><li><code>A @ B</code> — the product (needs A.shape[1] == B.shape[0])</li>' +
          '<li><code>A.T</code> — the transpose</li>' +
          '<li><code>X @ W</code> — a layer applied to a whole batch of tokens</li></ul>' +
          '<div class="note">Do not confuse <code>A @ B</code> with <code>A * B</code>. The star multiplies cell by cell and needs equal shapes; it is a different operation.</div>',
        code: 'import torch\nX = torch.randn(2048, 4096)   # tokens × dims\nW = torch.randn(4096, 4096)   # learned weights\nQ = X @ W                     # (2048, 4096)',
        codeTitle: 'the same thing, real size (PyTorch)',
        scene: function (S) {
          return [
            title(S, 'Everything in this lesson, in numpy'),
            S.code({
              key: 'cd', x: 70, y: 80, w: 860, h: 420, title: 'matmul.py', lang: 'py', hl: [5],
              code: 'import numpy as np\n\nA = np.array([[1, 2, 3], [4, 5, 6]])    # (2, 3)\nB = np.array([[1, 0], [0, 1], [2, 1]])  # (3, 2)\nC = A @ B                               # (2, 2)\nprint(C)            # [[ 7  5]\n                    #  [16 11]]\nprint(A @ B[:, 0])  # [ 7 16]   matrix × vector\nprint((B @ A).shape)  # (3, 3)  order matters\nprint((A @ A.T).shape)  # (2, 2)  transpose fixes the shapes\nA @ A   # ValueError: matmul: ... size 2 is different from 3'
            }),
            S.text({ key: 'side', x: 500, y: 520, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'C[i, j] == A[i, :] @ B[:, j] — row i dotted with column j, for every i and j.' })
          ];
        }
      }
    ],

    summary: [
      'A <b>matrix</b> is a grid of numbers with a <b>shape</b> rows × columns; <code>A[i][j]</code> is row i, column j. Its rows (and columns) are vectors.',
      'Matrix × vector = <b>one dot product per row</b>: (2 × 3) · (3) → (2). A matrix transforms vectors.',
      'Matrix × matrix: <b>C[i][j] = row i of A · column j of B</b>. A·B with A = [[1,2,3],[4,5,6]], B = [[1,0],[0,1],[2,1]] gives [[7,5],[16,11]].',
      'Shapes: <b>(m × n) · (n × p) → (m × p)</b>. Inner dimensions must match; outer ones give the answer. Cost is m × n × p multiply-adds.',
      'Order matters (A·B ≠ B·A), and the <b>transpose</b> flips rows and columns — often the fix for a shape error.',
      'In an LLM, tokens are rows of X and a layer is <b>X @ W</b>: one big multiplication for all tokens, which is what GPUs are built for.'
    ],

    quiz: [
      {
        q: 'A is 4 × 3 and B is 3 × 5. What is the shape of A · B?',
        options: ['3 × 3', '4 × 5', '5 × 4', 'It does not exist'],
        answer: 1,
        why: 'Inner dimensions 3 and 3 match, so the product exists; the outer dimensions give the result: 4 × 5.'
      },
      {
        q: 'With A = [[1, 2, 3], [4, 5, 6]] and B = [[1, 0], [0, 1], [2, 1]], which numbers produce C[1][0]?',
        options: ['Row 0 of A and column 1 of B', 'Column 1 of A and row 0 of B', 'Row 1 of A and column 0 of B: 4×1 + 5×0 + 6×2 = 16', 'A[1][0] × B[1][0] = 4 × 0 = 0'],
        answer: 2,
        why: 'C[i][j] is row i of A dotted with column j of B. Row 1 = [4, 5, 6], column 0 = [1, 0, 2], so 4 + 0 + 12 = 16. It is a whole dot product, not one multiplication.'
      },
      {
        q: 'Your code does <code>x @ W</code> with x of shape (10, 64) and W of shape (128, 64), and crashes. What is the most likely fix?',
        options: ['Use x * W instead', 'x @ W.T, so the shapes become (10, 64) · (64, 128)', 'Reshape x to (64, 10) and hope', 'Make W square'],
        answer: 1,
        why: 'The inner dimensions are 64 and 128 — they do not match. W is stored the other way round; its transpose is (64, 128), giving (10, 64)·(64, 128) → (10, 128). The * operator is cell-by-cell multiplication and would not fix it.'
      },
      {
        q: 'A is 2 × 3 and B is 3 × 2. Which is true?',
        options: ['A·B and B·A are equal', 'A·B is 2 × 2 and B·A is 3 × 3, so they cannot be equal', 'Only A·B exists', 'Only B·A exists'],
        answer: 1,
        why: 'Both products exist (inner dimensions 3=3 and 2=2), but their shapes are the outer dimensions: 2 × 2 and 3 × 3. Matrix multiplication is not commutative.'
      },
      {
        q: 'Why does an LLM stack all the tokens of a prompt into one matrix X before multiplying by a weight matrix?',
        options: ['Because a single vector cannot be multiplied by a matrix', 'So one matrix multiplication transforms every token at once, which GPUs run in parallel', 'To make the weights smaller', 'Because the tokens must be averaged first'],
        answer: 1,
        why: 'Each row of X @ W is that token\'s vector times W — the same as doing them one at a time — but as one big operation it keeps thousands of GPU cores busy simultaneously.'
      }
    ]
  });
})();
