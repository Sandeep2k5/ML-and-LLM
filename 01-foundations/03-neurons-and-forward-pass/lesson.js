/* Lesson 01-foundations / 03 — Neurons & the Forward Pass.
   Shared toy example (docs/TOY-NUMBERS.md): x = [1.0, 2.0], w = [0.5, -0.25], b = 0.1 -> z = 0.1.
   That neuron becomes hidden neuron 1 of a tiny 2 -> 3 -> 1 network. Every number below is
   computed from the inputs, so the steps cannot disagree with each other. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ numbers */
  var X = [1.0, 2.0];
  var W1 = [[0.5, -0.25], [-1.0, 0.25], [0.75, 0.5]];   // (3, 2) — row i = weights of hidden neuron i
  var B1 = [0.1, 0.2, -0.5];                           // (3,)
  var W2 = [1.0, -0.5, 0.8];                           // (3,) — weights of the output neuron
  var B2 = -0.2;

  function r4(v) { var r = Math.round(v * 10000) / 10000; return r === 0 ? 0 : r; }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return r4(s); }
  function relu(v) { return v > 0 ? v : 0; }
  /* number -> display string with a real minus sign */
  function f(v) { return String(r4(v)).replace('-', '−'); }
  function f1(v) { return r4(v).toFixed(1).replace('-', '−'); }
  function par(v) { return v < 0 ? '(' + f(v) + ')' : f(v); }

  function forward(x) {
    var wx = W1.map(function (row) { return dot(row, x); });
    var z1 = wx.map(function (v, i) { return r4(v + B1[i]); });
    var h = z1.map(relu);
    var out = r4(dot(W2, h) + B2);
    return { wx: wx, z1: z1, h: h, out: out };
  }
  var FW = forward(X);                 // wx = [0, -0.5, 1.75], z1 = [0.1, -0.3, 1.25], h = [0.1, 0, 1.25], out = 0.9
  var Z = FW.z1[0];                    // the single neuron: 0.1
  var P0 = r4(X[0] * W1[0][0]), P1 = r4(X[1] * W1[0][1]);   // 0.5, -0.5
  var S0 = r4(P0 + P1);                // 0.0
  var X2 = [2.0, 0.5];                 // a second example for the batch step
  var FW2 = forward(X2);
  var NPARAM = 3 * 2 + 3 + 3 + 1;      // 13

  /* ------------------------------------------------------------------ helpers */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function cap(t, y, w) {
    return S.text({ key: 'cap', x: 500, y: y || 470, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function circ(key, cx, cy, d, text, tone, extra) {
    var p = { key: key, x: cx, y: cy, anchor: 'center', w: d, h: d, text: text, tone: tone, style: 'border-radius:50%', size: 14, bold: true };
    for (var k in extra || {}) p[k] = extra[k];
    return S.box(p);
  }
  function copy(o, extra) { var r = {}, k; for (k in o) r[k] = o[k]; for (k in extra || {}) r[k] = extra[k]; return r; }

  /* --- chapter 1 geometry: one neuron, written out --- */
  var IN_Y = [210, 370];
  function inputs(extra) {
    return [
      circ('in0', 120, IN_Y[0], 70, 'x₁\n' + f1(X[0]), 'accent', extra),
      circ('in1', 120, IN_Y[1], 70, 'x₂\n' + f1(X[1]), 'accent', extra)
    ];
  }

  /* --- network geometry (chapters 3–5) --- */
  var HY = [130, 290, 450], HX = 440, HD = 80, OX = 790, OY = 290, OD = 92;
  var NN = ['n₁', 'n₂', 'n₃'];

  /* one hidden neuron of the diagram. mode: 'w' (show weights), 'z', 'h', or 'blank' */
  function hidden(i, o) {
    o = o || {};
    var txt = NN[i];
    if (o.val != null) txt += '\n' + o.val;
    return circ('n' + i, HX, HY[i], HD, txt, o.tone || 'purple', { dim: o.dim, glow: o.glow, pulse: o.pulse, size: 13.5 });
  }
  function biasTag(i, o) {
    o = o || {};
    return S.text({ key: 'bt' + i, x: HX + HD / 2 + 10, y: HY[i] - 30, anchor: 'left', text: 'b = ' + f(B1[i]), size: 12.5, mono: true, tone: 'purple', dim: o.dim });
  }
  function inArrows(i, o) {
    o = o || {};
    return [0, 1].map(function (j) {
      return S.arrow({
        key: 'e' + j + i, from: 'in' + j + '@right', to: 'n' + i + '@left', gap: 2,
        tone: o.tone || 'muted', dim: o.dim, flow: o.flow, width: o.width || 1.8,
        label: o.labels ? f(W1[i][j]) : null, labelDy: o.labels ? (j === 0 ? -10 : 10) : 0
      });
    });
  }
  function outArrows(o) {
    o = o || {};
    return [0, 1, 2].map(function (i) {
      return S.arrow({
        key: 'o' + i, from: 'n' + i + '@right', to: 'out@left', gap: 2,
        tone: o.tone || 'muted', flow: o.flow, width: o.width || 1.8, dim: o.dimSet ? o.dimSet[i] : false,
        label: o.labels ? f1(W2[i]) : null
      });
    });
  }
  function outNode(val, o) {
    o = o || {};
    return circ('out', OX, OY, OD, 'out' + (val != null ? '\n' + val : ''), o.tone || 'green', { glow: o.glow, dim: o.dim, size: 14.5 });
  }
  function work(t, tone, label) {
    return S.box({ key: 'work', x: 500, y: 520, anchor: 'top', w: 760, h: 46, text: t, tone: tone || 'orange', mono: true, size: 14.5, bold: true, label: label });
  }

  /* --- contribution bars (chapter 2) --- */
  function contribBars(w1, w2, b) {
    var c = [r4(w1 * X[0]), r4(w2 * X[1]), r4(b)];
    var z = r4(c[0] + c[1] + c[2]);
    var CX = 720, SC = 100, Y0 = 150, DY = 72;
    var names = ['x₁ · w₁', 'x₂ · w₂', 'bias b'];
    var formulas = [f1(X[0]) + ' × ' + par(w1), f1(X[1]) + ' × ' + par(w2), ''];
    var out = [
      S.box({ key: 'axis0', x: CX - 1, y: Y0 - 26, w: 2, h: DY * 3 + 110, tone: 'muted', style: 'padding:0;border:0;border-radius:1px;background:var(--t-muted)', allowOverlap: true }),
      S.text({ key: 'axl', x: CX, y: Y0 - 34, anchor: 'bottom', text: '0', size: 12, tone: 'muted', mono: true })
    ];
    function bar(key, v, y, tone, label, extraTxt) {
      var w = Math.max(Math.min(Math.abs(v), 2.2) * SC, 3);
      var x = v >= 0 ? CX : CX - w;
      out.push(S.box({ key: key, x: x, y: y, w: w, h: 34, tone: tone, text: '', allowOverlap: true, style: 'padding:0;background:rgb(var(--c-rgb) / .5)' }));
      out.push(S.text({ key: key + 'v', x: v >= 0 ? CX + w + 8 : CX - w - 8, y: y + 17, anchor: v >= 0 ? 'left' : 'right', text: f(v), size: 15, bold: true, mono: true, tone: tone }));
      out.push(S.text({ key: key + 'n', x: 375, y: y + 17, anchor: 'left', text: label + (extraTxt ? '\n' + extraTxt : ''), size: 12.5, tone: 'neutral', mono: true }));
    }
    for (var i = 0; i < 3; i++) bar('cb' + i, c[i], Y0 + i * DY, c[i] >= 0 ? 'green' : 'red', names[i], formulas[i]);
    out.push(S.box({ key: 'csep', x: 375, y: Y0 + 3 * DY - 6, w: 590, h: 2, tone: 'muted', style: 'padding:0;border:0;background:var(--border)', allowOverlap: true }));
    bar('cbz', z, Y0 + 3 * DY + 10, 'orange', 'z = sum', '');
    return { items: out, z: z, c: c };
  }

  /* --- slider panel shared by the two interactive steps of chapter 2 --- */
  var UI_HTML =
    '<div style="display:flex;flex-direction:column;gap:12px">' +
    ['w1:w₁:-1:1', 'w2:w₂:-1:1', 'b:b (bias):-1:1'].map(function (s) {
      var p = s.split(':');
      return '<div><div style="font-size:13px;font-weight:600;color:var(--t-purple)">' + p[1] + ' = <span id="v_' + p[0] + '" style="font-family:var(--mono)"></span></div>' +
        '<input id="s_' + p[0] + '" type="range" min="' + p[2] + '" max="' + p[3] + '" step="0.05" style="width:100%"></div>';
    }).join('') +
    '<div style="font-size:12px;color:var(--muted)">inputs fixed at x = [1.0, 2.0]</div></div>';
  function wState(ctx) {
    var s = ctx.state;
    return { w1: s.w1 == null ? W1[0][0] : s.w1, w2: s.w2 == null ? W1[0][1] : s.w2, b: s.b == null ? B1[0] : s.b };
  }
  function wireSliders(ctx) {
    var el = ctx.el('ui');
    if (!el) return;
    var cur = wState(ctx), offs = [];
    ['w1', 'w2', 'b'].forEach(function (k) {
      var s = el.querySelector('#s_' + k), v = el.querySelector('#v_' + k);
      if (!s) return;
      s.value = String(cur[k]);
      v.textContent = f(cur[k]);
      function on() { ctx.state[k] = parseFloat(s.value); v.textContent = f(ctx.state[k]); ctx.refresh(); }
      s.addEventListener('input', on);
      offs.push(function () { s.removeEventListener('input', on); });
    });
    return function () { offs.forEach(function (o) { o(); }); };
  }

  /* --- the input plane, as inline SVG (chapter 2) --- */
  function planeSVG(w1, w2, b) {
    var W = 440, H = 400, X0 = -1, X1 = 3, Y0 = -1, Y1 = 4, PAD = 34;
    function px(x) { return PAD + (x - X0) / (X1 - X0) * (W - 2 * PAD); }
    function py(y) { return H - PAD - (y - Y0) / (Y1 - Y0) * (H - 2 * PAD); }
    function zf(x, y) { return w1 * x + w2 * y + b; }
    /* clip the visible rectangle to the half-plane z > 0 (Sutherland–Hodgman, one edge) */
    var rect = [[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], poly = [];
    for (var i = 0; i < 4; i++) {
      var A = rect[i], B = rect[(i + 1) % 4], za = zf(A[0], A[1]), zb = zf(B[0], B[1]);
      if (za > 0) poly.push(A);
      if ((za > 0) !== (zb > 0)) { var t = za / (za - zb); poly.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])]); }
    }
    /* the boundary line z = 0 inside the rectangle */
    var seg = [];
    for (i = 0; i < 4; i++) {
      var C = rect[i], D = rect[(i + 1) % 4], zc = zf(C[0], C[1]), zd = zf(D[0], D[1]);
      if ((zc > 0) !== (zd > 0)) { var u = zc / (zc - zd); seg.push([C[0] + u * (D[0] - C[0]), C[1] + u * (D[1] - C[1])]); }
    }
    var s = '<svg width="' + W + '" height="' + H + '" viewBox="0 0 ' + W + ' ' + H + '">';
    s += '<rect x="' + px(X0) + '" y="' + py(Y1) + '" width="' + (px(X1) - px(X0)) + '" height="' + (py(Y0) - py(Y1)) + '" style="fill:rgb(var(--t-red-rgb) / .07);stroke:var(--border)"/>';
    if (poly.length > 2) s += '<polygon points="' + poly.map(function (p) { return px(p[0]) + ',' + py(p[1]); }).join(' ') + '" style="fill:rgb(var(--t-green-rgb) / .16)"/>';
    for (var g = X0; g <= X1; g++) s += '<line x1="' + px(g) + '" x2="' + px(g) + '" y1="' + py(Y0) + '" y2="' + py(Y1) + '" style="stroke:var(--border-2)"/>' + '<text x="' + px(g) + '" y="' + (py(Y0) + 16) + '" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-family:var(--mono)">' + g + '</text>';
    for (g = Y0; g <= Y1; g++) s += '<line y1="' + py(g) + '" y2="' + py(g) + '" x1="' + px(X0) + '" x2="' + px(X1) + '" style="stroke:var(--border-2)"/>' + '<text x="' + (px(X0) - 8) + '" y="' + (py(g) + 4) + '" text-anchor="end" style="fill:var(--muted);font-size:11.5px;font-family:var(--mono)">' + g + '</text>';
    s += '<line x1="' + px(0) + '" x2="' + px(0) + '" y1="' + py(Y0) + '" y2="' + py(Y1) + '" style="stroke:var(--muted)"/>';
    s += '<line y1="' + py(0) + '" y2="' + py(0) + '" x1="' + px(X0) + '" x2="' + px(X1) + '" style="stroke:var(--muted)"/>';
    s += '<text x="' + (px(X1) - 2) + '" y="' + (py(0) - 6) + '" text-anchor="end" style="fill:var(--t-accent);font-size:12px;font-weight:700">x₁</text>';
    s += '<text x="' + (px(0) + 6) + '" y="' + (py(Y1) + 12) + '" style="fill:var(--t-accent);font-size:12px;font-weight:700">x₂</text>';
    if (seg.length === 2) s += '<line x1="' + px(seg[0][0]) + '" y1="' + py(seg[0][1]) + '" x2="' + px(seg[1][0]) + '" y2="' + py(seg[1][1]) + '" style="stroke:var(--t-orange);stroke-width:3"/>';
    [[1, 2, true], [2, 1], [0, 2], [-0.5, 0.5]].forEach(function (p) {
      var z = r4(zf(p[0], p[1]));
      var tone = z > 0 ? 'green' : 'red';
      s += '<circle cx="' + px(p[0]) + '" cy="' + py(p[1]) + '" r="' + (p[2] ? 8 : 6) + '" style="fill:var(--t-' + (p[2] ? 'accent' : tone) + ');stroke:var(--surface);stroke-width:2"/>';
      s += '<text x="' + (px(p[0]) + 11) + '" y="' + (py(p[1]) - 8) + '" style="fill:var(--t-' + tone + ');font-size:12px;font-weight:700;font-family:var(--mono)">z=' + f(z) + '</text>';
    });
    return s + '</svg>';
  }

  /* --- small matrix specs (chapter 3) --- */
  var CM = 64, CH = 42;
  var GW1 = { key: 'W1', x: 60, y: 289, anchor: 'left', data: W1, cell: CM, cellH: CH, tone: 'purple', label: 'W₁ (weights)', showShape: '3 × 2', rowLabels: NN, rowLabelW: 40, colLabels: ['x₁', 'x₂'], digits: 2 };
  var GX = { key: 'xv', x: 300, y: 300, anchor: 'left', values: X, vertical: true, cell: 60, cellH: CH, tone: 'accent', label: 'x', showShape: '2 × 1', digits: 1 };
  var GWX = { key: 'wx', x: 430, y: 300, anchor: 'left', values: ['', '', ''], vertical: true, cell: 66, cellH: CH, tone: 'neutral', label: 'W₁x', showShape: '3 × 1' };
  var GB1 = { key: 'b1', x: 580, y: 300, anchor: 'left', values: B1, vertical: true, cell: 66, cellH: CH, tone: 'purple', label: 'b₁', showShape: '3 × 1' };
  var GZ1 = { key: 'z1', x: 760, y: 300, anchor: 'left', values: ['', '', ''], vertical: true, cell: 70, cellH: CH, tone: 'orange', label: 'z₁', showShape: '3 × 1' };
  function ops(showPlus) {
    return [
      S.text({ key: 'op1', x: 283, y: 302, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
      S.text({ key: 'op2', x: 405, y: 302, anchor: 'center', text: '=', size: 24, bold: true, tone: 'muted' }),
      showPlus ? S.text({ key: 'op3', x: 552, y: 302, anchor: 'center', text: '+', size: 24, bold: true, tone: 'muted' }) : null,
      showPlus ? S.text({ key: 'op4', x: 724, y: 302, anchor: 'center', text: '=', size: 24, bold: true, tone: 'muted' }) : null
    ];
  }

  /* --- the full network diagram at a given input (chapter 5 interactive) --- */
  function network(fw, o) {
    o = o || {};
    var items = [];
    items.push(circ('in0', 120, IN_Y[0], 70, 'x₁\n' + f1(o.x ? o.x[0] : X[0]), 'accent'));
    items.push(circ('in1', 120, IN_Y[1], 70, 'x₂\n' + f1(o.x ? o.x[1] : X[1]), 'accent'));
    for (var i = 0; i < 3; i++) {
      var off = fw.h[i] === 0;
      items.push(hidden(i, { val: 'h = ' + f(fw.h[i]), tone: off ? 'red' : 'purple', dim: off && o.dimOff }));
      items = items.concat(inArrows(i, { tone: off ? 'muted' : 'accent', flow: o.flow && !off, dim: off }));
    }
    items = items.concat(outArrows({ tone: 'purple', flow: o.flow, dimSet: fw.h.map(function (v) { return v === 0; }) }));
    items.push(outNode(f(fw.out), { glow: o.glow }));
    return items;
  }

  /* ------------------------------------------------------------------ lesson */
  LV.create({
    glossary: {
      'neuron': 'The basic unit of a neural network: multiply each input by a weight, add them up, add a bias. One number comes out.',
      'input': 'The numbers fed into the network — the features describing one example. Here, x = [1.0, 2.0].',
      'weight': 'A learned number that says how strongly, and in which direction, one input pushes a neuron\'s output.',
      'bias': 'A learned number added after the weighted sum. It shifts the neuron\'s output up or down regardless of the inputs.',
      'weighted sum': 'Each input multiplied by its weight, then all added together. The same thing as a dot product of weights and inputs.',
      'pre-activation': 'z, the raw output of the weighted sum plus bias, before any activation function is applied.',
      'layer': 'A group of neurons that all read the same inputs, each with its own weights and bias. Computed together as one matrix multiply.',
      'hidden layer': 'A layer between the input and the output. Its values are not given to you or asked of you — the network invents them.',
      'activation function': 'A simple non-linear function applied to each neuron\'s z. Lesson 04 explains why the network needs one.',
      'ReLU': 'Rectified Linear Unit: max(0, z). Negative values become 0, positive values pass through unchanged.',
      'forward pass': 'Running inputs through the network, layer by layer from left to right, to get an output. No learning happens in it.',
      'parameter': 'Any number the network learns: every weight and every bias. Training means adjusting these.',
      'batch': 'Several examples processed together, stacked as the rows of a matrix, so one matrix multiply handles them all.',
      'decision boundary': 'The line (or, in more dimensions, flat surface) where a neuron\'s z equals exactly 0.',
      'MLP': 'Multi-layer perceptron: layers of neurons with activations in between — exactly the network built in this lesson.'
    },

    steps: [
      /* =============================== 1. One neuron =============================== */
      {
        chapter: 'One neuron',
        title: 'Two numbers go in',
        text: '<p>On the stage are two <span class="term">input</span>s, <span class="c-accent">x₁ = 1.0</span> and <span class="c-accent">x₂ = 2.0</span>. ' +
          'Together they form the input vector <code>x = [1.0, 2.0]</code>, shape <code>(2,)</code> — the same kind of vector as in lesson 01.</p>' +
          '<p>They could be anything measurable about an example: the size and age of a house, two pixel brightnesses, two coordinates of a token embedding. ' +
          'The network does not care what they mean. It only ever sees numbers.</p>' +
          '<p>This whole lesson answers one question: <b>what does a network do with these numbers?</b> The answer is built from a single tiny unit, the <span class="term">neuron</span>.</p>',
        scene: function () {
          return [
            title('A neuron starts with its inputs'),
            inputs(),
            cap('Blue always means input: the thing entering the system. These same two numbers, x = [1.0, 2.0], are used in every Foundations lesson from here to backpropagation.', 470, 700)
          ];
        }
      },
      {
        chapter: 'One neuron',
        title: 'Each input gets a weight',
        text: '<p>Next to each input sits a <span class="term">weight</span> (purple, because it belongs to the model): <span class="c-purple">w₁ = 0.5</span> and <span class="c-purple">w₂ = −0.25</span>. ' +
          'So the weights form a vector too, <code>w = [0.5, −0.25]</code>, shape <code>(2,)</code> — one weight per input.</p>' +
          '<p>A weight answers: <i>how much should this input matter, and in which direction?</i> A big weight makes the input count a lot; a negative weight makes it count <b>against</b>.</p>' +
          '<div class="note">Nobody types these numbers in. They start random and are adjusted by training (lessons 05 and 06). For now, treat them as given.</div>',
        scene: function () {
          return [
            title('One weight per input'),
            inputs(),
            S.box({ key: 'wt0', x: 330, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: 'w₁ = 0.5', tone: 'purple', mono: true, bold: true }),
            S.box({ key: 'wt1', x: 330, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: 'w₂ = −0.25', tone: 'purple', mono: true, bold: true }),
            S.arrow({ key: 'aw0', from: 'in0', to: 'wt0', tone: 'accent' }),
            S.arrow({ key: 'aw1', from: 'in1', to: 'wt1', tone: 'accent' }),
            cap('Purple always means a learned parameter: something inside the model that training will change.', 470, 700)
          ];
        }
      },
      {
        chapter: 'One neuron',
        title: 'Multiply each input by its weight',
        text: '<p>The first thing the neuron does is multiply every input by its own weight:</p>' +
          '<ul><li><code>x₁ × w₁ = 1.0 × 0.5 = ' + f(P0) + '</code></li><li><code>x₂ × w₂ = 2.0 × (−0.25) = ' + f(P1) + '</code></li></ul>' +
          '<p>Look at the second one: x₂ is the bigger input, but its negative weight turns it into a <b>push downwards</b>. That is exactly what a negative weight is for.</p>',
        scene: function () {
          return [
            title('Pair each input with its weight and multiply'),
            inputs(),
            S.box({ key: 'wt0', x: 330, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: 'w₁ = 0.5', tone: 'purple', mono: true, bold: true }),
            S.box({ key: 'wt1', x: 330, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: 'w₂ = −0.25', tone: 'purple', mono: true, bold: true }),
            S.arrow({ key: 'aw0', from: 'in0', to: 'wt0', tone: 'accent' }),
            S.arrow({ key: 'aw1', from: 'in1', to: 'wt1', tone: 'accent' }),
            S.box({ key: 'pr0', x: 540, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: f(P0), tone: 'orange', mono: true, bold: true, size: 17, sub: '1.0 × 0.5', from: 'wt0' }),
            S.box({ key: 'pr1', x: 540, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: f(P1), tone: 'orange', mono: true, bold: true, size: 17, sub: '2.0 × (−0.25)', from: 'wt1' }),
            S.arrow({ key: 'ap0', from: 'wt0', to: 'pr0', tone: 'purple' }),
            S.arrow({ key: 'ap1', from: 'wt1', to: 'pr1', tone: 'purple' }),
            cap('Two multiplications, one per input. Each product is that input\'s contribution to the neuron.', 470, 700)
          ];
        }
      },
      {
        chapter: 'One neuron',
        title: 'Add the products together',
        text: '<p>The two products are added: <code>' + f(P0) + ' + (' + f(P1) + ') = ' + f(S0) + '</code>. ' +
          'Multiply-pairs-then-add is the <span class="term">weighted sum</span> — and it is <b>exactly the dot product</b> from lesson 01: <code>w · x = ' + f(S0) + '</code>.</p>' +
          '<p>Here the two contributions cancel perfectly. The neuron is, so far, perfectly undecided.</p>' +
          '<div class="note key">A neuron\'s core is just a dot product between its weights and its inputs. Everything you learned about dot products as "how aligned are these two vectors" applies: the neuron fires strongly for inputs that point the same way as its weights.</div>',
        scene: function () {
          return [
            title('Sum the contributions:  w · x = ' + f(S0)),
            inputs(),
            S.box({ key: 'wt0', x: 330, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: 'w₁ = 0.5', tone: 'purple', mono: true, bold: true, dim: true }),
            S.box({ key: 'wt1', x: 330, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: 'w₂ = −0.25', tone: 'purple', mono: true, bold: true, dim: true }),
            S.arrow({ key: 'aw0', from: 'in0', to: 'wt0', tone: 'accent', dim: true }),
            S.arrow({ key: 'aw1', from: 'in1', to: 'wt1', tone: 'accent', dim: true }),
            S.box({ key: 'pr0', x: 540, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: f(P0), tone: 'orange', mono: true, bold: true, size: 17, sub: '1.0 × 0.5' }),
            S.box({ key: 'pr1', x: 540, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: f(P1), tone: 'orange', mono: true, bold: true, size: 17, sub: '2.0 × (−0.25)' }),
            S.arrow({ key: 'ap0', from: 'wt0', to: 'pr0', tone: 'purple', dim: true }),
            S.arrow({ key: 'ap1', from: 'wt1', to: 'pr1', tone: 'purple', dim: true }),
            circ('sum', 740, 290, 84, 'Σ\n' + f(S0), 'orange', { glow: true, size: 16 }),
            S.arrow({ key: 'as0', from: 'pr0@right', to: 'sum', tone: 'orange' }),
            S.arrow({ key: 'as1', from: 'pr1@right', to: 'sum', tone: 'orange' }),
            cap(f(P0) + ' + (' + f(P1) + ') = ' + f(S0) + '. This is a dot product: w · x.', 470, 700)
          ];
        }
      },
      {
        chapter: 'One neuron',
        title: 'Add the bias: z = 0.1',
        text: '<p>Finally the neuron adds one more learned number, its <span class="term">bias</span> <span class="c-purple">b = 0.1</span>:</p>' +
          '<div class="formula">z = w · x + b = ' + f(S0) + ' + 0.1 = ' + f(Z) + '</div>' +
          '<p>The result <span class="c-green">z = ' + f(Z) + '</span> is called the <span class="term">pre-activation</span>. It is the neuron\'s output before anything else happens to it.</p>' +
          '<p><b>Why a bias?</b> Without it, an input of all zeros would always give z = 0, whatever the weights. The bias lets a neuron have a default leaning — "lean slightly yes unless the inputs say otherwise".</p>',
        scene: function () {
          return [
            title('z = w · x + b = ' + f(Z)),
            inputs(),
            S.box({ key: 'wt0', x: 330, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: 'w₁ = 0.5', tone: 'purple', mono: true, bold: true, dim: true }),
            S.box({ key: 'wt1', x: 330, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: 'w₂ = −0.25', tone: 'purple', mono: true, bold: true, dim: true }),
            S.arrow({ key: 'aw0', from: 'in0', to: 'wt0', tone: 'accent', dim: true }),
            S.arrow({ key: 'aw1', from: 'in1', to: 'wt1', tone: 'accent', dim: true }),
            S.box({ key: 'pr0', x: 540, y: IN_Y[0], anchor: 'center', w: 120, h: 48, text: f(P0), tone: 'orange', mono: true, bold: true, size: 17, sub: '1.0 × 0.5', dim: true }),
            S.box({ key: 'pr1', x: 540, y: IN_Y[1], anchor: 'center', w: 120, h: 48, text: f(P1), tone: 'orange', mono: true, bold: true, size: 17, sub: '2.0 × (−0.25)', dim: true }),
            S.arrow({ key: 'ap0', from: 'wt0', to: 'pr0', tone: 'purple', dim: true }),
            S.arrow({ key: 'ap1', from: 'wt1', to: 'pr1', tone: 'purple', dim: true }),
            circ('sum', 740, 290, 84, 'Σ + b\n' + f(Z), 'orange', { size: 16 }),
            S.arrow({ key: 'as0', from: 'pr0@right', to: 'sum', tone: 'orange', dim: true }),
            S.arrow({ key: 'as1', from: 'pr1@right', to: 'sum', tone: 'orange', dim: true }),
            S.box({ key: 'bias', x: 740, y: 110, anchor: 'center', w: 110, h: 44, text: 'b = 0.1', tone: 'purple', mono: true, bold: true }),
            S.arrow({ key: 'ab', from: 'bias', to: 'sum', tone: 'purple' }),
            S.box({ key: 'zout', x: 900, y: 290, anchor: 'center', w: 100, h: 54, text: 'z = ' + f(Z), tone: 'green', mono: true, bold: true, size: 16, glow: true }),
            S.arrow({ key: 'az', from: 'sum', to: 'zout', tone: 'green', width: 2.5 }),
            cap('Weighted sum ' + f(S0) + ', plus bias 0.1, gives z = ' + f(Z) + '. One neuron, one number out.', 470, 700)
          ];
        }
      },
      {
        chapter: 'One neuron',
        title: 'The same neuron, drawn the usual way',
        text: '<p>Diagrams normally fold all of that into one circle. The weights move onto the arrows, the bias is written beside the circle, and the circle itself means "weighted sum plus bias".</p>' +
          '<div class="formula">z = w₁x₁ + w₂x₂ + b</div>' +
          '<p>Nothing new happened — the stage just packed the last four steps into a compact picture, because next we will need many of these circles at once.</p>' +
          '<div class="note analogy">Think of a neuron as a judge weighing evidence. Each input is a piece of evidence, each weight says how much the judge trusts it (and whether it counts for or against), and the bias is the judge\'s prior leaning before seeing any evidence.</div>' +
          '<div class="note warn">Despite the name, this is not a model of a brain cell. It was loosely inspired by one in the 1940s–50s, but a neural-network "neuron" is just this formula: a dot product plus a number.</div>',
        scene: function () {
          return [
            title('A neuron = weighted sum + bias'),
            inputs(),
            circ('n0', 470, 290, 110, 'Σ + b\nz = ' + f(Z), 'purple', { from: 'sum', size: 16, glow: true }),
            S.text({ key: 'bt0', x: 470, y: 222, anchor: 'bottom', text: 'b = 0.1', size: 14, mono: true, bold: true, tone: 'purple' }),
            S.arrow({ key: 'e00', from: 'in0@right', to: 'n0@left', tone: 'accent', label: 'w₁ = 0.5', labelDy: -14 }),
            S.arrow({ key: 'e10', from: 'in1@right', to: 'n0@left', tone: 'accent', label: 'w₂ = −0.25', labelDy: 14 }),
            S.box({ key: 'zout', x: 760, y: 290, anchor: 'center', w: 100, h: 54, text: 'z = ' + f(Z), tone: 'green', mono: true, bold: true, size: 16 }),
            S.arrow({ key: 'az', from: 'n0', to: 'zout', tone: 'green', width: 2.5 }),
            cap('Same numbers, same result. The weights now live on the arrows and the bias sits on the neuron.', 470, 700)
          ];
        }
      },

      /* =============================== 2. What a neuron computes =============================== */
      {
        chapter: 'What a neuron computes',
        title: 'Every input pushes up or down',
        text: '<p>Here is the same calculation as a tug of war. Each bar is one contribution to z, drawn from a zero line: ' +
          '<span class="c-green">green pushes z up</span>, <span class="c-red">red pushes it down</span>.</p>' +
          '<ul><li><code>x₁·w₁ = +0.5</code> pushes up</li><li><code>x₂·w₂ = −0.5</code> pushes down by the same amount</li><li>the bias <code>+0.1</code> tips the balance</li></ul>' +
          '<p>The orange bar at the bottom is their sum: <span class="c-orange">z = ' + f(Z) + '</span>, only just above zero.</p>',
        scene: function () {
          var cb = contribBars(W1[0][0], W1[0][1], B1[0]);
          return [title('z is a sum of pushes')].concat(cb.items, [
            S.text({ key: 'side', x: 50, y: 160, w: 290, cls: 'wrap neutraltext', size: 14, text: 'A weight scales its input. Its sign decides the direction of the push, its size decides how hard.\n\nThe bias is a push that is always there, whatever the inputs are.' })
          ]);
        }
      },
      {
        chapter: 'What a neuron computes',
        title: 'Try it: change the weights',
        text: '<p>Drag the sliders. The inputs stay at <code>x = [1.0, 2.0]</code>; only the neuron\'s three <span class="term">parameter</span>s change, and every bar is recomputed.</p>' +
          '<ul><li>Make <span class="c-purple">w₂</span> positive: the red bar flips to green and z jumps up.</li>' +
          '<li>Set both weights to 0: only the bias is left, so z = b.</li>' +
          '<li>Notice that w₂ has twice the leverage of w₁ — because x₂ is twice as big as x₁.</li></ul>' +
          '<p>This is what "training" will do later: nudge these sliders until z comes out the way we want for every example.</p>',
        scene: function (S2, ctx) {
          var st = wState(ctx);
          var cb = contribBars(st.w1, st.w2, st.b);
          return [title('Drag the weights and the bias')].concat(cb.items, [
            S.html({ key: 'ui', x: 40, y: 130, w: 290, h: 250, html: UI_HTML })
          ]);
        },
        onEnter: wireSliders
      },
      {
        chapter: 'What a neuron computes',
        title: 'A neuron splits the input space with a line',
        text: '<p>Now step back and look at <b>all possible inputs</b> at once. Every point on this plane is some input <code>(x₁, x₂)</code>. Our example, x = (1, 2), is the <span class="c-accent">blue dot</span>.</p>' +
          '<p>The <span class="c-orange">orange line</span> is where z is exactly 0: <code>0.5·x₁ − 0.25·x₂ + 0.1 = 0</code>. On the <span class="c-green">green side</span> z is positive; on the <span class="c-red">red side</span> negative. ' +
          'That line is the neuron\'s <span class="term">decision boundary</span>.</p>' +
          '<p>Our blue dot sits just inside the green side (z = ' + f(Z) + '). The other dots show three more inputs and their z.</p>' +
          '<div class="note key">One neuron can only ever draw <b>one straight line</b>. That limitation is the reason networks have many neurons and, as lesson 04 shows, activation functions between them.</div>',
        deeper: '<p>Why a line? z = w₁x₁ + w₂x₂ + b is a linear function of the inputs, so the set of points where it equals any fixed value is a straight line. With 3 inputs the boundary is a flat plane; with 768 inputs (a small LLM\'s embedding) it is a flat 767-dimensional "hyperplane". The weight vector w is always perpendicular to it.</p>',
        scene: function () {
          return [
            title('z = 0 is a straight line through input space'),
            S.html({ key: 'plane', x: 60, y: 78, w: 440, h: 400, html: planeSVG(W1[0][0], W1[0][1], B1[0]) }),
            S.text({ key: 'side', x: 560, y: 120, w: 380, cls: 'wrap neutraltext', size: 14.5, text: 'Green side: z > 0\nRed side: z < 0\nOrange line: z = 0\n\nOur input (1, 2) gives z = ' + f(Z) + ', a whisker inside the green side. (2, 1) gives a confident ' + f(dot(W1[0], [2, 1]) + B1[0]) + '. (0, 2) lands on the red side at ' + f(dot(W1[0], [0, 2]) + B1[0]) + '.' }),
            S.box({ key: 'eqn', x: 750, y: 470, anchor: 'center', w: 380, h: 46, text: '0.5·x₁ − 0.25·x₂ + 0.1 = 0', tone: 'orange', mono: true, bold: true })
          ];
        }
      },
      {
        chapter: 'What a neuron computes',
        title: 'Try it: weights tilt the line, the bias slides it',
        text: '<p>The same three sliders as before, now moving the line.</p>' +
          '<ul><li><span class="c-purple">b</span> slides the line without turning it — it moves the boundary towards or away from the origin.</li>' +
          '<li><span class="c-purple">w₁</span> and <span class="c-purple">w₂</span> rotate it. Their ratio sets the angle.</li>' +
          '<li>Flip the sign of every parameter and the line stays put but green and red swap sides.</li></ul>' +
          '<p>Learning, for a single neuron, means finding the line that puts the right examples on the right side.</p>',
        scene: function (S2, ctx) {
          var st = wState(ctx);
          var z = r4(st.w1 * X[0] + st.w2 * X[1] + st.b);
          return [
            title('Drag to move the decision boundary'),
            S.html({ key: 'plane', x: 60, y: 78, w: 440, h: 400, html: planeSVG(st.w1, st.w2, st.b) }),
            S.html({ key: 'ui', x: 600, y: 120, w: 300, h: 250, html: UI_HTML }),
            S.box({ key: 'eqn', x: 750, y: 470, anchor: 'center', w: 380, h: 46, text: 'at x = (1, 2):  z = ' + f(z), tone: z > 0 ? 'green' : 'red', mono: true, bold: true })
          ];
        },
        onEnter: wireSliders
      },

      /* =============================== 3. A layer of neurons =============================== */
      {
        chapter: 'A layer of neurons',
        title: 'A second neuron reads the same inputs',
        text: '<p>One line is not much. So add a second neuron, <span class="c-orange">n₂</span>, that reads <b>the same two inputs</b> but has its own weights <code>[−1.0, 0.25]</code> and its own bias <code>0.2</code>.</p>' +
          '<div class="formula">z₂ = 1.0×(−1.0) + 2.0×0.25 + 0.2 = ' + f(FW.z1[1]) + '</div>' +
          '<p>Same inputs, different weights, different answer. Our first neuron is still there, now labelled <span class="c-purple">n₁</span>, with its z = 0.1.</p>',
        scene: function () {
          return [
            title('Neuron n₂: same inputs, its own weights'),
            inputs(),
            hidden(0, { val: 'z = ' + f(FW.z1[0]), dim: true }), biasTag(0, { dim: true }),
            inArrows(0, { dim: true }),
            hidden(1, { val: 'z = ' + f(FW.z1[1]), tone: 'orange', glow: true }), biasTag(1),
            inArrows(1, { tone: 'orange', labels: true, width: 2.2 }),
            work('1.0×(−1.0) + 2.0×0.25 + 0.2 = ' + f(FW.z1[1]), 'orange', 'neuron n₂')
          ];
        }
      },
      {
        chapter: 'A layer of neurons',
        title: 'And a third',
        text: '<p>A third neuron, <span class="c-orange">n₃</span>, weights <code>[0.75, 0.5]</code>, bias <code>−0.5</code>:</p>' +
          '<div class="formula">z₃ = 1.0×0.75 + 2.0×0.5 − 0.5 = ' + f(FW.z1[2]) + '</div>' +
          '<p>Three neurons reading the same inputs, side by side, form a <span class="term">layer</span>. Each neuron draws its own line through the input space, so together they describe the input three different ways: ' +
          '<code>z = [' + FW.z1.map(f).join(', ') + ']</code>.</p>' +
          '<p>Every input connects to every neuron — 2 × 3 = 6 arrows, 6 weights. That is why this is called a <i>fully connected</i> (or <i>dense</i>) layer.</p>',
        scene: function () {
          return [
            title('Three neurons side by side = one layer'),
            inputs(),
            hidden(0, { val: 'z = ' + f(FW.z1[0]), dim: true }), biasTag(0, { dim: true }), inArrows(0, { dim: true }),
            hidden(1, { val: 'z = ' + f(FW.z1[1]), dim: true }), biasTag(1, { dim: true }), inArrows(1, { dim: true }),
            hidden(2, { val: 'z = ' + f(FW.z1[2]), tone: 'orange', glow: true }), biasTag(2),
            inArrows(2, { tone: 'orange', labels: true, width: 2.2 }),
            work('1.0×0.75 + 2.0×0.5 + (−0.5) = ' + f(FW.z1[2]), 'orange', 'neuron n₃')
          ];
        }
      },
      {
        chapter: 'A layer of neurons',
        title: 'Stack the weights into a matrix',
        text: '<p>Writing three separate formulas does not scale. Instead, stack each neuron\'s weights as one <b>row</b> of a matrix, <span class="c-purple">W₁</span>:</p>' +
          '<ul><li>row 1 = n₁\'s weights <code>[0.5, −0.25]</code></li><li>row 2 = n₂\'s <code>[−1.0, 0.25]</code></li><li>row 3 = n₃\'s <code>[0.75, 0.5]</code></li></ul>' +
          '<p>Shape: <b>3 × 2</b> — 3 rows because there are 3 neurons, 2 columns because each neuron reads 2 inputs. ' +
          'The input becomes a column vector <span class="c-accent">x</span>, shape <b>2 × 1</b>.</p>' +
          '<div class="note">Rule of thumb for a layer\'s weight matrix: <b>(outputs × inputs)</b>. Rows = neurons, columns = inputs.</div>',
        scene: function () {
          return [
            title('One row per neuron:  W₁ is (3 × 2)'),
            S.matrix(GW1), S.vector(GX), S.vector(GWX), ops(false),
            cap('Three neurons, two inputs each, so W₁ has 3 rows and 2 columns.', 500, 760)
          ];
        }
      },
      {
        chapter: 'A layer of neurons',
        title: 'W₁x is all three dot products at once',
        text: '<p>Now multiply <span class="c-purple">W₁</span> (3 × 2) by <span class="c-accent">x</span> (2 × 1). This is the matrix multiplication from lesson 02: each output cell is <b>row · column</b>.</p>' +
          '<p>Row 1 · x = <code>0.5×1.0 + (−0.25)×2.0 = ' + f(FW.wx[0]) + '</code> — that is exactly n₁\'s weighted sum from the first chapter. Rows 2 and 3 give ' + f(FW.wx[1]) + ' and ' + f(FW.wx[2]) + '.</p>' +
          '<p>Shapes: <code>(3 × 2) · (2 × 1) → (3 × 1)</code>. The inner 2s match (each neuron has one weight per input) and the outer numbers give one value per neuron.</p>',
        scene: function () {
          var w = copy(GW1, { hl: { rows: [0], tone: 'orange' }, focus: true });
          var wx = copy(GWX, { values: FW.wx, digits: 2, hl: { cells: [[0, 0]], tone: 'orange' } });
          return [
            title('(3 × 2) · (2 × 1) → (3 × 1)'),
            S.matrix(w), S.vector(copy(GX, { hl: { cols: [0], tone: 'orange' } })), S.vector(wx), ops(false),
            cap('Row 1 of W₁ · x = 0.5×1.0 + (−0.25)×2.0 = ' + f(FW.wx[0]) + '.  Rows 2 and 3 work the same way: ' + f(FW.wx[1]) + ' and ' + f(FW.wx[2]) + '.', 500, 760)
          ];
        }
      },
      {
        chapter: 'A layer of neurons',
        title: 'Add the bias vector',
        text: '<p>Each neuron has its own bias, so the biases form a vector <span class="c-purple">b₁ = [0.1, 0.2, −0.5]</span>, shape 3 × 1. Add it cell by cell:</p>' +
          '<div class="formula">z₁ = W₁x + b₁ = [' + FW.wx.map(f).join(', ') + '] + [' + B1.map(f).join(', ') + '] = [' + FW.z1.map(f).join(', ') + ']</div>' +
          '<p>Compare the <span class="c-orange">result</span> with the three circles a moment ago: <b>0.1, −0.3, 1.25</b>. Identical. One matrix multiply plus one vector add computed the whole layer.</p>' +
          '<div class="note key">A layer is <code>z = Wx + b</code>. This one line is how every dense layer in every neural network — including the ones inside GPT — is computed.</div>',
        scene: function () {
          return [
            title('z₁ = W₁x + b₁'),
            S.matrix(GW1), S.vector(GX), S.vector(copy(GWX, { values: FW.wx, digits: 2 })),
            S.vector(GB1), S.vector(copy(GZ1, { values: FW.z1, digits: 2, glow: true, cellFrom: 'wx' })), ops(true),
            cap('[' + FW.wx.map(f).join(', ') + '] + [' + B1.map(f).join(', ') + '] = [' + FW.z1.map(f).join(', ') + ']  — the same three numbers as the three circles.', 500, 760)
          ];
        }
      },
      {
        chapter: 'A layer of neurons',
        title: 'Counting a layer\'s parameters',
        text: '<p>How many numbers does this layer have to learn? Every cell of <span class="c-purple">W₁</span> plus every cell of <span class="c-purple">b₁</span>:</p>' +
          '<div class="formula">3 × 2 weights + 3 biases = 9 parameters</div>' +
          '<p>In general a dense layer from <i>n</i> inputs to <i>m</i> neurons has <code>m × n + m</code> parameters. The weights dominate: they grow with the product of the two sizes.</p>' +
          '<div class="note scale">GPT-2 small has a layer that goes from 768 numbers to 3072: that is 768 × 3072 + 3072 = <b>2,362,368</b> parameters — for one layer. It has 12 of those blocks.</div>',
        scene: function () {
          return [
            title('3 × 2 + 3 = 9 learned numbers'),
            S.matrix(copy(GW1, { hl: { rows: [0, 1, 2], tone: 'purple' }, glow: true })), S.vector(GX), S.vector(copy(GWX, { values: FW.wx, digits: 2, dim: true })),
            S.vector(copy(GB1, { glow: true })), S.vector(copy(GZ1, { values: FW.z1, digits: 2 })), ops(true),
            cap('Only the purple numbers are learned. The input x changes with every example; the output z₁ is computed.', 500, 760)
          ];
        }
      },

      /* =============================== 4. Between layers =============================== */
      {
        chapter: 'Between layers',
        title: 'An activation function cleans up each z',
        text: '<p>Before z₁ goes on to the next layer, each value passes through a tiny <span class="term">activation function</span>. The most common is <span class="term">ReLU</span>:</p>' +
          '<div class="formula">ReLU(z) = max(0, z)</div>' +
          '<p>Positive values pass through unchanged; negative values become 0. So <code>[0.1, −0.3, 1.25] → [' + FW.h.map(f).join(', ') + ']</code>. The <span class="c-red">−0.3</span> is clipped to 0. The result is called <b>h</b>, the hidden layer\'s output.</p>' +
          '<p><b>Why bother?</b> Without it, two layers in a row would collapse into one big linear layer and the extra neurons would be wasted. Lesson 04 proves that with these exact numbers. For now: it goes between layers, and it is element-wise.</p>',
        scene: function () {
          return [
            title('h = ReLU(z₁)'),
            S.vector(copy(GZ1, { x: 150, values: FW.z1, digits: 2, hl: { cells: [[1, 0]], tone: 'red' } })),
            S.box({ key: 'relu', x: 500, y: 300, anchor: 'center', w: 180, h: 80, text: 'ReLU\nmax(0, z)', tone: 'orange', bold: true, size: 16 }),
            S.vector({ key: 'hv', x: 770, y: 300, anchor: 'left', values: FW.h, vertical: true, cell: 70, cellH: CH, tone: 'green', label: 'h', showShape: '3 × 1', digits: 2, hl: { cells: [[1, 0]], tone: 'red' }, cellFrom: 'relu' }),
            S.arrow({ key: 'ar1', from: 'z1', to: 'relu', tone: 'orange', width: 2.5, flow: true }),
            S.arrow({ key: 'ar2', from: 'relu', to: 'hv', tone: 'green', width: 2.5, flow: true }),
            cap('0.1 → 0.1,   −0.3 → 0,   1.25 → 1.25.  Applied to each value on its own.', 470, 760)
          ];
        }
      },
      {
        chapter: 'Between layers',
        title: 'Neuron n₂ is switched off',
        text: '<p>Back on the diagram, each hidden neuron now shows its output <b>h</b> after ReLU. ' +
          '<span class="c-red">n₂</span> came out at 0: for this input it is <b>switched off</b>, and whatever weights connect it to the next layer will be multiplied by 0.</p>' +
          '<p>That is not a failure. Different inputs switch on different neurons, which is how a network represents different situations in different ways. ' +
          'Try the input <code>(2, 0.5)</code> later in the lesson and you will see a different pattern.</p>' +
          '<div class="note warn">ReLU only zeroes the <b>output</b> for this input. n₂\'s weights still exist and still matter: for another input where its z is positive, n₂ wakes up.</div>',
        scene: function () {
          var items = [title('After ReLU: h = [' + FW.h.map(f).join(', ') + ']'), inputs()];
          for (var i = 0; i < 3; i++) {
            var off = FW.h[i] === 0;
            items.push(hidden(i, { val: 'h = ' + f(FW.h[i]), tone: off ? 'red' : 'purple', pulse: off }), biasTag(i, { dim: off }));
            items = items.concat(inArrows(i, { tone: off ? 'muted' : 'accent', dim: off }));
          }
          items.push(cap('n₂ outputs 0 for this input. n₁ and n₃ pass their values on.', 520, 700));
          return items;
        }
      },

      /* =============================== 5. The forward pass =============================== */
      {
        chapter: 'The forward pass',
        title: 'The output neuron reads the hidden layer',
        text: '<p>The second layer is a single neuron, <span class="c-green">out</span>. It works exactly like n₁ did — weighted sum plus bias — but its inputs are now the hidden values <b>h</b>, not x.</p>' +
          '<p>Weights <span class="c-purple">w₂ = [1.0, −0.5, 0.8]</span> (one per hidden neuron), bias <span class="c-purple">b₂ = −0.2</span>:</p>' +
          '<div class="formula">out = 1.0×0.1 + (−0.5)×0 + 0.8×1.25 + (−0.2) = ' + f(FW.out) + '</div>' +
          '<p>Shapes: <code>(1 × 3) · (3 × 1) → (1 × 1)</code>. The −0.5 weight contributes nothing, because n₂\'s output is 0.</p>',
        scene: function () {
          var items = [title('Layer 2: out = w₂ · h + b₂ = ' + f(FW.out)), inputs({ dim: true })];
          for (var i = 0; i < 3; i++) {
            var off = FW.h[i] === 0;
            items.push(hidden(i, { val: 'h = ' + f(FW.h[i]), tone: off ? 'red' : 'purple' }));
            items = items.concat(inArrows(i, { dim: true }));
          }
          items = items.concat(outArrows({ tone: 'purple', labels: true, width: 2.2 }));
          items.push(outNode('z = ' + f(FW.out), { glow: true }));
          items.push(S.text({ key: 'bt3', x: OX, y: OY - OD / 2 - 8, anchor: 'bottom', text: 'b₂ = −0.2', size: 12.5, mono: true, tone: 'purple' }));
          items.push(work('1.0×0.1 + (−0.5)×0 + 0.8×1.25 + (−0.2) = ' + f(FW.out), 'green', 'output neuron'));
          return items;
        }
      },
      {
        chapter: 'The forward pass',
        title: 'The whole forward pass',
        text: '<p>That is the complete <span class="term">forward pass</span>: numbers enter on the left and flow through each layer in turn until one number comes out on the right.</p>' +
          '<div class="formula">x → z₁ = W₁x + b₁ → h = ReLU(z₁) → out = w₂·h + b₂</div>' +
          '<p>With our numbers: <code>[1.0, 2.0] → [0.1, −0.3, 1.25] → [0.1, 0, 1.25] → ' + f(FW.out) + '</code>.</p>' +
          '<p>Every arrow is one multiplication, every circle one addition. There is no decision-making, no memory, no randomness — the same input always gives the same output. ' +
          'A network with 2 inputs, 3 hidden neurons and 1 output like this is a tiny <span class="term">MLP</span>.</p>',
        scene: function () {
          return [title('Left to right, layer by layer')].concat(network(FW, { flow: true, glow: true }), [
            work('[1.0, 2.0]  →  [0.1, −0.3, 1.25]  →  [0.1, 0, 1.25]  →  ' + f(FW.out), 'green', 'x  →  z₁  →  h  →  out')
          ]);
        }
      },
      {
        chapter: 'The forward pass',
        title: 'All 13 numbers the network learns',
        text: '<p>Lay out every purple number in the network:</p>' +
          '<ul><li><span class="c-purple">W₁</span> 3 × 2 = 6 weights</li><li><span class="c-purple">b₁</span> 3 biases</li><li><span class="c-purple">w₂</span> 1 × 3 = 3 weights</li><li><span class="c-purple">b₂</span> 1 bias</li></ul>' +
          '<p>Total <b>' + NPARAM + ' parameters</b>. These 13 numbers <i>are</i> the model. Change any of them and the same input produces a different output; ' +
          'training (lessons 05–06) is the search for 13 values that make the outputs right.</p>' +
          '<div class="note">When people say a model "has 7 billion parameters" they mean exactly this, counted over every layer: 7 billion purple numbers.</div>',
        scene: function () {
          return [
            title('6 + 3 + 3 + 1 = ' + NPARAM + ' parameters'),
            S.matrix(copy(GW1, { x: 70, y: 260 })),
            S.vector(copy(GB1, { x: 320, y: 260 })),
            S.matrix({ key: 'W2m', x: 480, y: 260, anchor: 'left', data: [W2], cell: 62, cellH: CH, tone: 'purple', label: 'w₂', showShape: '1 × 3', digits: 1 }),
            S.matrix({ key: 'B2m', x: 760, y: 260, anchor: 'left', data: [[B2]], cell: 66, cellH: CH, tone: 'purple', label: 'b₂', showShape: '1 × 1', digits: 1 }),
            S.text({ key: 'cnt0', x: 165, y: 410, anchor: 'top', text: '6', size: 22, bold: true, tone: 'purple' }),
            S.text({ key: 'cnt1', x: 363, y: 410, anchor: 'top', text: '3', size: 22, bold: true, tone: 'purple' }),
            S.text({ key: 'cnt2', x: 583, y: 410, anchor: 'top', text: '3', size: 22, bold: true, tone: 'purple' }),
            S.text({ key: 'cnt3', x: 801, y: 410, anchor: 'top', text: '1', size: 22, bold: true, tone: 'purple' }),
            cap('Everything else — x, z₁, h, out — is computed from these and the input. Only these 13 are learned.', 480, 760)
          ];
        }
      },
      {
        chapter: 'The forward pass',
        title: 'The forward pass in NumPy',
        text: '<p>Here is the whole network in NumPy. Each line of the forward pass is one step you have just watched.</p>' +
          '<ul><li><code>W1 @ x + b1</code> — the layer, as a matrix multiply plus a vector add</li><li><code>np.maximum(0, z1)</code> — ReLU, element-wise</li><li><code>w2 @ h + b2</code> — the output neuron, a dot product plus a bias</li></ul>' +
          '<p>The comments on the right are the values you get when you run it (rounded — floating point prints 0.9 as 0.9000000000000001).</p>',
        scene: function () {
          return [
            title('Three lines of NumPy'),
            S.code({
              key: 'code', x: 60, y: 76, w: 880, h: 410, title: 'tiny_mlp.py', lang: 'py', hl: [12, 13, 14],
              code: 'import numpy as np\n\n' +
                'x  = np.array([1.0, 2.0])               # input, shape (2,)\n' +
                'W1 = np.array([[ 0.5,  -0.25],\n' +
                '               [-1.0,   0.25],\n' +
                '               [ 0.75,  0.5 ]])         # (3, 2): one row per neuron\n' +
                'b1 = np.array([0.1, 0.2, -0.5])         # (3,)\n' +
                'w2 = np.array([1.0, -0.5, 0.8])         # (3,)\n' +
                'b2 = -0.2\n\n' +
                '# the forward pass\n' +
                'z1  = W1 @ x + b1         # [ 0.1  -0.3   1.25]   shape (3,)\n' +
                'h   = np.maximum(0, z1)   # [ 0.1   0.    1.25]   ReLU\n' +
                'out = w2 @ h + b2         # ' + f(FW.out).replace('−', '-') + '                   a single number'
            }),
            cap('Same numbers as the diagram, line for line.', 510, 700)
          ];
        }
      },
      {
        chapter: 'The forward pass',
        title: 'The same network in PyTorch',
        text: '<p>In PyTorch each dense layer is an <code>nn.Linear(in, out)</code>, and <code>nn.Sequential</code> chains them in order — which is the forward pass.</p>' +
          '<div class="note warn"><code>nn.Linear(2, 3)</code> stores its weight with shape <b>(3, 2)</b> — (out, in), like our W₁ — and computes <code>x @ W.T + b</code>, because PyTorch puts each example in a <b>row</b>. ' +
          'Same arithmetic, transposed layout. If shapes ever look "backwards" in real code, this is usually why.</div>' +
          '<p>Here we copy our 13 numbers in by hand; normally they start random and training sets them.</p>',
        scene: function () {
          return [
            title('nn.Linear + nn.ReLU + nn.Linear'),
            S.code({
              key: 'code', x: 60, y: 76, w: 880, h: 410, title: 'tiny_mlp_torch.py', lang: 'py', hl: [4, 5, 6, 15],
              code: 'import torch\nimport torch.nn as nn\n\n' +
                'net = nn.Sequential(\n' +
                '    nn.Linear(2, 3),   # W1: weight (3, 2), bias (3,)\n' +
                '    nn.ReLU(),\n' +
                '    nn.Linear(3, 1),   # w2: weight (1, 3), bias (1,)\n' +
                ')\n' +
                'with torch.no_grad():\n' +
                '    net[0].weight[:] = torch.tensor([[0.5, -0.25], [-1.0, 0.25], [0.75, 0.5]])\n' +
                '    net[0].bias[:]   = torch.tensor([0.1, 0.2, -0.5])\n' +
                '    net[2].weight[:] = torch.tensor([[1.0, -0.5, 0.8]])\n' +
                '    net[2].bias[:]   = torch.tensor([-0.2])\n\n' +
                'x = torch.tensor([[1.0, 2.0]])   # a batch of ONE example: shape (1, 2)\n' +
                'print(net(x))                    # tensor([[' + FW.out.toFixed(4) + ']])   shape (1, 1)'
            }),
            cap('sum(p.numel() for p in net.parameters())  →  ' + NPARAM, 510, 700)
          ];
        }
      },
      {
        chapter: 'The forward pass',
        title: 'A batch: many inputs in one multiply',
        text: '<p>Real networks never process one example at a time. Stack several inputs as the <b>rows</b> of a matrix — a <span class="term">batch</span> — and one matrix multiply runs them all.</p>' +
          '<p>Here are two examples: our <code>[1.0, 2.0]</code> and a new one, <code>[2.0, 0.5]</code>. ' +
          '<code>X (2 × 2) · W₁ᵀ (2 × 3) → (2 × 3)</code>, then add b₁ to every row and apply ReLU:</p>' +
          '<ul><li>row 1 is our familiar <code>h = [' + FW.h.map(f).join(', ') + '] → ' + f(FW.out) + '</code></li>' +
          '<li>row 2 is <code>[' + FW2.h.map(f).join(', ') + '] → ' + f(FW2.out) + '</code> — again n₂ is off, but n₁ is much stronger.</li></ul>' +
          '<p>The weights are transposed (W₁ᵀ, 2 × 3) so that the inner dimensions match: rows of X have 2 numbers, columns of W₁ᵀ have 2 numbers.</p>',
        deeper: '<p>Batching is why GPUs are so effective here: instead of 32 separate small matrix–vector products, the hardware gets one big matrix–matrix product, which it can parallelise far better. ' +
          'The result for each row is identical to running that example alone — examples in a batch never mix.</p>',
        scene: function () {
          var Xb = [X, X2];
          var W1T = [0, 1].map(function (j) { return W1.map(function (row) { return row[j]; }); });
          return [
            title('X (2 × 2) · W₁ᵀ (2 × 3) + b₁ → ReLU → H (2 × 3)'),
            S.matrix({ key: 'Xb', x: 40, y: 260, anchor: 'left', data: Xb, cell: 54, cellH: CH, tone: 'accent', label: 'X (batch)', showShape: '2 × 2', rowLabels: ['ex 1', 'ex 2'], rowLabelW: 44, digits: 1, hl: { rows: [0], tone: 'orange' } }),
            S.text({ key: 'op1', x: 235, y: 271, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix({ key: 'W1T', x: 255, y: 260, anchor: 'left', data: W1T, cell: 58, cellH: CH, tone: 'purple', label: 'W₁ᵀ', showShape: '2 × 3', digits: 2 }),
            S.arrow({ key: 'ab1', from: 'W1T', to: 'Hb', tone: 'orange', label: '+ b₁, ReLU', width: 2.2 }),
            S.matrix({ key: 'Hb', x: 560, y: 260, anchor: 'left', data: [FW.h, FW2.h], cell: 60, cellH: CH, tone: 'green', label: 'H', showShape: '2 × 3', digits: 3, hl: { rows: [0], tone: 'orange' } }),
            S.arrow({ key: 'ab2', from: 'Hb', to: 'Ob', tone: 'green', label: '· w₂ + b₂', width: 2.2 }),
            S.vector({ key: 'Ob', x: 870, y: 271, anchor: 'left', values: [FW.out, FW2.out], vertical: true, cell: 70, cellH: CH, tone: 'green', label: 'out', showShape: '2 × 1', digits: 3, hl: { cells: [[0, 0]], tone: 'orange' } }),
            cap('Row 1 (orange) is exactly the forward pass you just watched. Row 2 is a different example going through the same 13 parameters at the same time.', 450, 800)
          ];
        }
      },
      {
        chapter: 'The forward pass',
        title: 'Try it: push your own input through',
        text: '<p>Drag the inputs and watch the whole forward pass recompute: the three hidden neurons, which of them ReLU switches off (<span class="c-red">red</span>), and the output.</p>' +
          '<ul><li>Set x = (2, 0.5): the batch example from the last step, output ' + f(FW2.out) + '.</li>' +
          '<li>Make x₁ negative: n₁ and n₃ fade, n₂ wakes up.</li>' +
          '<li>Set both to 0: every z is just its bias, so only n₁ and n₂ fire.</li></ul>' +
          '<p>The weights never move here. Only the input does — that is what using a trained model (inference) looks like.</p>',
        scene: function (S2, ctx) {
          var x = [ctx.state.x1 == null ? X[0] : ctx.state.x1, ctx.state.x2 == null ? X[1] : ctx.state.x2];
          var fw = forward(x);
          return [title('Live forward pass')].concat(network(fw, { x: x, flow: true, dimOff: true }), [
            S.html({
              key: 'ui', x: 120, y: 516, w: 760, h: 60,
              html: '<div style="display:flex;gap:40px">' +
                ['x1:x₁', 'x2:x₂'].map(function (s) {
                  var p = s.split(':');
                  return '<div style="flex:1"><div style="font-size:13px;font-weight:600;color:var(--t-accent)">' + p[1] + ' = <span id="v_' + p[0] + '" style="font-family:var(--mono)"></span></div>' +
                    '<input id="s_' + p[0] + '" type="range" min="-2" max="3" step="0.1" style="width:100%"></div>';
                }).join('') + '</div>'
            }),
            S.text({ key: 'zlist', x: 930, y: 420, anchor: 'right', text: 'z₁ = [' + fw.z1.map(f).join(', ') + ']', size: 13, mono: true, tone: 'muted' })
          ]);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var offs = [];
          ['x1', 'x2'].forEach(function (k, i) {
            var s = el.querySelector('#s_' + k), v = el.querySelector('#v_' + k);
            if (!s) return;
            var cur = ctx.state[k] == null ? X[i] : ctx.state[k];
            s.value = String(cur); v.textContent = f1(cur);
            function on() { ctx.state[k] = parseFloat(s.value); v.textContent = f1(ctx.state[k]); ctx.refresh(); }
            s.addEventListener('input', on);
            offs.push(function () { s.removeEventListener('input', on); });
          });
          return function () { offs.forEach(function (o) { o(); }); };
        }
      },

      /* =============================== 6. Scale and what's next =============================== */
      {
        chapter: 'Real networks',
        title: 'Real networks are the same, only bigger',
        text: '<p>Nothing in a real network is more complicated than what you just did. It is the same <code>z = Wx + b</code>, the same activation, repeated — just with far bigger matrices.</p>' +
          '<p>Every transformer layer in GPT contains an <span class="term">MLP</span> block shaped exactly like ours: a dense layer that widens the vector, an activation, and a dense layer that narrows it back.</p>' +
          '<div class="note scale">GPT-2 small\'s MLP block: 768 → 3072 → 768. That is 768×3072 + 3072 + 3072×768 + 768 = <b>4,722,432</b> parameters, against our 13. ' +
          'GPT-2 small stacks 12 of them; large modern models have dozens of layers with vectors of 4096–16384 numbers.</div>',
        scene: function () {
          var gpt = 768 * 3072 + 3072 + 3072 * 768 + 768;
          return [
            title('Same recipe, different sizes'),
            S.region({ key: 'rgA', x: 60, y: 80, w: 880, h: 190, title: 'this lesson  ·  ' + NPARAM + ' parameters', tone: 'purple' }),
            S.box({ key: 'sa0', x: 190, y: 175, anchor: 'center', w: 120, h: 50, text: '2 inputs', tone: 'accent', bold: true }),
            S.box({ key: 'sa1', x: 500, y: 175, anchor: 'center', w: 130, h: 80, text: '3 hidden', tone: 'purple', bold: true }),
            S.box({ key: 'sa2', x: 810, y: 175, anchor: 'center', w: 120, h: 50, text: '1 output', tone: 'green', bold: true }),
            S.arrow({ key: 'sx0', from: 'sa0', to: 'sa1', tone: 'muted', label: 'W₁x + b₁, ReLU' }),
            S.arrow({ key: 'sx1', from: 'sa1', to: 'sa2', tone: 'muted', label: 'w₂·h + b₂' }),
            S.region({ key: 'rgB', x: 60, y: 300, w: 880, h: 210, title: 'GPT-2 small, one MLP block  ·  ' + gpt.toLocaleString('en-US') + ' parameters', tone: 'purple' }),
            S.box({ key: 'sb0', x: 190, y: 405, anchor: 'center', w: 120, h: 80, text: '768', tone: 'accent', bold: true, size: 16 }),
            S.box({ key: 'sb1', x: 500, y: 405, anchor: 'center', w: 130, h: 150, text: '3072', tone: 'purple', bold: true, size: 16 }),
            S.box({ key: 'sb2', x: 810, y: 405, anchor: 'center', w: 120, h: 80, text: '768', tone: 'green', bold: true, size: 16 }),
            S.arrow({ key: 'sy0', from: 'sb0', to: 'sb1', tone: 'muted', label: 'Wx + b, GELU' }),
            S.arrow({ key: 'sy1', from: 'sb1', to: 'sb2', tone: 'muted', label: 'Wx + b' }),
            cap('GELU is a smooth cousin of ReLU — the next lesson compares them.', 530, 700)
          ];
        }
      },
      {
        chapter: 'Real networks',
        title: 'A raw score, waiting to become an answer',
        text: '<p>Our network outputs <span class="c-green">' + f(FW.out) + '</span>, and our single neuron n₁ produced <span class="c-green">z = 0.1</span>. Neither is an answer yet. They are raw, unbounded scores: they could just as easily be −7 or 250.</p>' +
          '<p>Suppose the task is a yes/no question and the correct answer for <code>x = [1.0, 2.0]</code> is <b>yes</b> (target <code>y = 1</code>). We need three more things:</p>' +
          '<ul><li><b>Lesson 04:</b> squash the score into a probability between 0 and 1 (sigmoid, softmax), and see why activations matter.</li>' +
          '<li><b>Lesson 05:</b> measure how wrong that probability is (the loss) and move the weights downhill.</li>' +
          '<li><b>Lesson 06:</b> work out, for every weight, how much to move it (backpropagation).</li></ul>' +
          '<p>Those lessons follow the single neuron from the start of this one: <code>x = [1.0, 2.0]</code>, <code>w = [0.5, −0.25]</code>, <code>b = 0.1</code>, <code>z = 0.1</code>.</p>',
        scene: function () {
          return [
            title('z = 0.1 is a score, not yet a probability'),
            inputs(),
            circ('n0', 400, 290, 110, 'Σ + b\nz = ' + f(Z), 'purple', { size: 16 }),
            S.arrow({ key: 'e00', from: 'in0@right', to: 'n0@left', tone: 'accent', label: 'w₁ = 0.5', labelDy: -14 }),
            S.arrow({ key: 'e10', from: 'in1@right', to: 'n0@left', tone: 'accent', label: 'w₂ = −0.25', labelDy: 14 }),
            S.box({ key: 'nx', x: 610, y: 290, anchor: 'center', w: 130, h: 70, text: '?\nlesson 04', tone: 'orange', bold: true, pulse: true }),
            S.arrow({ key: 'az', from: 'n0', to: 'nx', tone: 'orange', width: 2.5, dashed: true }),
            S.box({ key: 'tgt', x: 890, y: 290, anchor: 'center', w: 110, h: 70, text: 'target\ny = 1', tone: 'green', bold: true }),
            S.arrow({ key: 'at', from: 'nx', to: 'tgt', tone: 'muted', dashed: true, label: 'how wrong?' }),
            cap('Next: turn z into a probability (lesson 04), compare it with the target (lesson 05), and fix the weights (lesson 06).', 470, 760)
          ];
        }
      }
    ],

    summary: [
      'A <b>neuron</b> computes <code>z = w · x + b</code>: multiply each input by its weight, add them up (a dot product), add a bias.',
      'Weights set how strongly and in which direction each input pushes; the bias is a push that is always there. Geometrically, one neuron splits input space with a straight line.',
      'A <b>layer</b> is many neurons reading the same inputs. Stack their weights as rows of W (outputs × inputs) and the whole layer is <code>z = Wx + b</code> — one matrix multiply.',
      'An activation such as <b>ReLU</b> = max(0, z) is applied element-wise between layers; it can switch neurons off for a given input.',
      'The <b>forward pass</b> runs x through every layer in order. Our 2 → 3 → 1 network maps [1.0, 2.0] → [0.1, −0.3, 1.25] → [0.1, 0, 1.25] → 0.9 using 13 learned parameters.',
      'Real models are the same recipe at scale: GPT-2\'s MLP block is 768 → 3072 → 768 with 4.7 million parameters.'
    ],

    quiz: [
      {
        q: 'A neuron has weights <code>[2, −1]</code> and bias <code>0.5</code>. What is z for input <code>[1, 3]</code>?',
        options: ['−0.5', '0.5', '5.5', '−1.5'],
        answer: 0,
        why: 'z = 2×1 + (−1)×3 + 0.5 = 2 − 3 + 0.5 = −0.5. Multiply each input by its weight, sum, then add the bias.'
      },
      {
        q: 'A dense layer takes 4 inputs and has 5 neurons. What is the shape of its weight matrix W (in the z = Wx + b convention), and how many parameters does it have?',
        options: ['4 × 5, 20 parameters', '5 × 4, 25 parameters', '5 × 4, 20 parameters', '5 × 5, 30 parameters'],
        answer: 1,
        why: 'W is (outputs × inputs) = 5 × 4: one row of 4 weights per neuron. That is 20 weights plus 5 biases = 25 parameters.'
      },
      {
        q: 'In our network, hidden neuron n₂ outputs h = 0 after ReLU. What does that mean?',
        options: ['n₂\'s weights are all zero', 'n₂ is broken and should be removed', 'For this particular input n₂\'s z was negative, so it contributes nothing to the next layer', 'The output neuron ignores n₂ for every input'],
        answer: 2,
        why: 'z₂ = −0.3 for x = [1.0, 2.0], and ReLU turns any negative z into 0. For other inputs (try x₁ negative) z₂ is positive and n₂ switches on. Its weights are not zero.'
      },
      {
        q: 'You change the bias of a single 2-input neuron and leave its weights alone. What happens to its decision boundary (the line where z = 0)?',
        options: ['It rotates around the origin', 'It slides sideways without changing angle', 'It disappears', 'Nothing — the bias does not affect the boundary'],
        answer: 1,
        why: 'The weights set the line\'s direction (w is perpendicular to it); the bias only shifts where z crosses 0, so the line moves parallel to itself.'
      },
      {
        q: 'Why is a whole layer computed as one matrix multiply instead of neuron by neuron?',
        options: ['It gives a different, more accurate answer', 'Each row of W·x is exactly one neuron\'s weighted sum, so it is the same arithmetic — just expressed so hardware can do it all at once', 'Matrices are needed for ReLU to work', 'Because neurons in a layer share their weights'],
        answer: 1,
        why: 'Row i of W holds neuron i\'s weights, so (Wx)ᵢ is neuron i\'s dot product. Same numbers; the matrix form lets GPUs compute every neuron (and every example in a batch) in parallel.'
      }
    ]
  });
})();
