/* Lesson 01-foundations / 04 — Activations & Softmax.
   Continues lesson 03: the 2 -> 3 -> 1 network (z1 = [0.1, -0.3, 1.25]) and the single neuron
   x = [1.0, 2.0], w = [0.5, -0.25], b = 0.1 -> z = 0.1 (docs/TOY-NUMBERS.md), whose sigmoid
   output lesson 05 picks up. Every number is computed below from those inputs. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ maths */
  function r4(v) { var r = Math.round(v * 10000) / 10000; return r === 0 ? 0 : r; }
  function f(v, d) { if (arguments.length > 2) d = null; var s = d == null ? String(r4(v)) : v.toFixed(d); if (/^-0(\.0+)?$/.test(s)) s = s.slice(1); return s.replace('-', '−'); }
  function erf(x) {             /* Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 */
    var s = x < 0 ? -1 : 1; x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  var ACT = {
    relu: function (z) { return Math.max(0, z); },
    sigmoid: function (z) { return 1 / (1 + Math.exp(-z)); },
    tanh: function (z) { return Math.tanh(z); },
    gelu: function (z) { return 0.5 * z * (1 + erf(z / Math.SQRT2)); }
  };
  function softmax(z, T) {
    T = T || 1;
    var m = Math.max.apply(null, z);
    var e = z.map(function (v) { return Math.exp((v - m) / T); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }

  /* lesson 03's network */
  var X = [1.0, 2.0];
  var W1 = [[0.5, -0.25], [-1.0, 0.25], [0.75, 0.5]], B1 = [0.1, 0.2, -0.5];
  var W2 = [1.0, -0.5, 0.8], B2 = -0.2;
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  var Z1 = W1.map(function (row, i) { return r4(dot(row, X) + B1[i]); });     // [0.1, -0.3, 1.25]
  var H = Z1.map(ACT.relu);                                                   // [0.1, 0, 1.25]
  var OUT_RELU = r4(dot(W2, H) + B2);                                         // 0.9
  var OUT_LIN = r4(dot(W2, Z1) + B2);                                         // 1.05 (no activation)
  var WC = [0, 1].map(function (j) { return r4(dot(W2, W1.map(function (r) { return r[j]; }))); }); // [1.6, 0.025]
  var BC = r4(dot(W2, B1) + B2);                                              // -0.6
  var OUT_COL = r4(dot(WC, X) + BC);                                          // 1.05 again

  /* the single neuron */
  var Z = r4(0.5 * X[0] - 0.25 * X[1] + 0.1);          // 0.1
  var EXPN = Math.exp(-Z), SIG = ACT.sigmoid(Z);       // 0.9048, 0.5250

  /* softmax example */
  var CL = ['cat', 'dog', 'bird'];
  var LG = [2.0, 1.0, 0.1];
  var EX = LG.map(Math.exp);
  var ESUM = EX.reduce(function (a, b) { return a + b; }, 0);
  var PR = EX.map(function (v) { return v / ESUM; });
  var SHIFT = LG.map(function (v) { return v + 10; });
  var EXS = SHIFT.map(Math.exp);

  /* LLM vocabulary (docs/TOY-NUMBERS.md) */
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var VLOG = [-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5];
  var VPR = softmax(VLOG);

  /* ------------------------------------------------------------------ drawing helpers */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function cap(t, y, w, x) {
    return S.text({ key: 'cap', x: x || 500, y: y || 500, anchor: 'top', w: w || 760, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function copy(o, extra) { var r = {}, k; for (k in o) r[k] = o[k]; for (k in extra || {}) r[k] = extra[k]; return r; }

  /* a function plot as inline SVG.
     o = {w, h, xr:[a,b], yr:[c,d], curves:[{fn, tone, width, dash, opacity, label}], points:[{x, y, tone, label, r, dx, dy}], vline} */
  function plot(o) {
    var W = o.w, Hh = o.h, P = 34, xr = o.xr, yr = o.yr;
    function px(x) { return P + (x - xr[0]) / (xr[1] - xr[0]) * (W - 2 * P); }
    function py(y) { return Hh - P - (y - yr[0]) / (yr[1] - yr[0]) * (Hh - 2 * P); }
    var s = '<svg width="' + W + '" height="' + Hh + '" viewBox="0 0 ' + W + ' ' + Hh + '">';
    s += '<rect x="' + px(xr[0]) + '" y="' + py(yr[1]) + '" width="' + (px(xr[1]) - px(xr[0])) + '" height="' + (py(yr[0]) - py(yr[1])) + '" style="fill:var(--surface-2);stroke:var(--border)"/>';
    var g, xs = o.xstep || 1, ys = o.ystep || 1;
    for (g = Math.ceil(xr[0] / xs) * xs; g <= xr[1] + 1e-9; g += xs) {
      s += '<line x1="' + px(g) + '" x2="' + px(g) + '" y1="' + py(yr[0]) + '" y2="' + py(yr[1]) + '" style="stroke:var(--border-2)"/>';
      s += '<text x="' + px(g) + '" y="' + (py(yr[0]) + 16) + '" text-anchor="middle" style="fill:var(--muted);font-size:11.5px;font-family:var(--mono)">' + f(g) + '</text>';
    }
    for (g = Math.ceil(yr[0] / ys) * ys; g <= yr[1] + 1e-9; g += ys) {
      s += '<line y1="' + py(g) + '" y2="' + py(g) + '" x1="' + px(xr[0]) + '" x2="' + px(xr[1]) + '" style="stroke:var(--border-2)"/>';
      s += '<text x="' + (px(xr[0]) - 7) + '" y="' + (py(g) + 4) + '" text-anchor="end" style="fill:var(--muted);font-size:11.5px;font-family:var(--mono)">' + f(g) + '</text>';
    }
    if (xr[0] < 0 && xr[1] > 0) s += '<line x1="' + px(0) + '" x2="' + px(0) + '" y1="' + py(yr[0]) + '" y2="' + py(yr[1]) + '" style="stroke:var(--muted)"/>';
    if (yr[0] < 0 && yr[1] > 0) s += '<line y1="' + py(0) + '" y2="' + py(0) + '" x1="' + px(xr[0]) + '" x2="' + px(xr[1]) + '" style="stroke:var(--muted)"/>';
    (o.hlines || []).forEach(function (y) {
      s += '<line y1="' + py(y) + '" y2="' + py(y) + '" x1="' + px(xr[0]) + '" x2="' + px(xr[1]) + '" style="stroke:var(--muted);stroke-dasharray:4 4"/>';
    });
    if (o.vline != null) s += '<line x1="' + px(o.vline) + '" x2="' + px(o.vline) + '" y1="' + py(yr[0]) + '" y2="' + py(yr[1]) + '" style="stroke:var(--t-orange);stroke-width:1.5;stroke-dasharray:5 4"/>';
    s += '<defs><clipPath id="clp' + (o.id || '') + '"><rect x="' + px(xr[0]) + '" y="' + py(yr[1]) + '" width="' + (px(xr[1]) - px(xr[0])) + '" height="' + (py(yr[0]) - py(yr[1])) + '"/></clipPath></defs>';
    (o.curves || []).forEach(function (c) {
      var pts = [], N = 240;
      for (var i = 0; i <= N; i++) { var x = xr[0] + (xr[1] - xr[0]) * i / N; pts.push(px(x).toFixed(1) + ',' + py(c.fn(x)).toFixed(1)); }
      s += '<polyline clip-path="url(#clp' + (o.id || '') + ')" points="' + pts.join(' ') + '" style="fill:none;stroke:var(--t-' + c.tone + ');stroke-width:' + (c.width || 3) + ';opacity:' + (c.opacity == null ? 1 : c.opacity) +
        (c.dash ? ';stroke-dasharray:' + c.dash : '') + ';stroke-linejoin:round"/>';
      if (c.label) s += '<text x="' + (px(c.lx) + (c.ldx || 0)) + '" y="' + (py(c.fn(c.lx)) + (c.ldy || -8)) + '" style="fill:var(--t-' + c.tone + ');font-size:12.5px;font-weight:700">' + c.label + '</text>';
    });
    (o.points || []).forEach(function (p) {
      s += '<circle cx="' + px(p.x) + '" cy="' + py(p.y) + '" r="' + (p.r || 6) + '" style="fill:var(--t-' + (p.tone || 'orange') + ');stroke:var(--surface);stroke-width:2"/>';
      if (p.label) s += '<text x="' + (px(p.x) + (p.dx == null ? 10 : p.dx)) + '" y="' + (py(p.y) + (p.dy == null ? -9 : p.dy)) + '"' + (p.anchor ? ' text-anchor="' + p.anchor + '"' : '') +
        ' style="fill:var(--t-' + (p.tone || 'orange') + ');font-size:12px;font-weight:700;font-family:var(--mono)">' + p.label + '</text>';
    });
    if (o.xlabel) s += '<text x="' + (px(xr[1]) - 2) + '" y="' + (py(yr[0]) - 6) + '" text-anchor="end" style="fill:var(--muted);font-size:12px;font-weight:700">' + o.xlabel + '</text>';
    return s + '</svg>';
  }

  /* a row of value boxes, used for the activation "lookup" steps */
  function valRow(key, x, y, vals, tone, o) {
    o = o || {};
    return S.vector(copy({ key: key, x: x, y: y, values: vals, cell: 66, cellH: 40, tone: tone, digits: o.digits == null ? 2 : o.digits, label: o.label, showShape: o.shape }, o.extra));
  }

  /* ---- softmax stage geometry ---- */
  var GL = { key: 'lg', x: 60, y: 120, values: LG, cell: 64, cellH: 40, tone: 'accent', label: 'logits z', labels: CL, digits: 1, showShape: '(3,)' };
  var GE = { key: 'ex', x: 360, y: 120, values: ['', '', ''], cell: 76, cellH: 40, tone: 'orange', label: 'eᶻ', labels: CL, showShape: '(3,)' };
  var GP = { key: 'pb', x: 680, y: 100, w: 270, h: 250, values: [0, 0, 0], labels: CL, max: 1, tone: 'green', digits: 3, label: 'probabilities' };
  function softmaxStage(o) {
    o = o || {};
    var items = [];
    items.push(S.vector(copy(GL, o.lg)));
    items.push(S.vector(copy(GE, o.ex)));
    items.push(S.arrow({ key: 'aexp', from: 'lg@right', to: 'ex@left', tone: 'orange', label: 'eᶻ', width: 2.2, dim: o.dimExp }));
    items.push(S.bars(copy(GP, o.pb)));
    return items;
  }
  function sliderHtml(defs, tone) {
    return '<div style="display:flex;flex-direction:column;gap:10px">' + defs.map(function (d) {
      return '<div><div style="font-size:13px;font-weight:600;color:var(--t-' + tone + ')">' + d.label + ' = <span id="v_' + d.id + '" style="font-family:var(--mono)"></span></div>' +
        '<input id="s_' + d.id + '" type="range" min="' + d.min + '" max="' + d.max + '" step="' + d.step + '" style="width:100%"></div>';
    }).join('') + '</div>';
  }
  function wire(ctx, defs, digits) {
    var el = ctx.el('ui');
    if (!el) return;
    var offs = [];
    defs.forEach(function (d) {
      var s = el.querySelector('#s_' + d.id), v = el.querySelector('#v_' + d.id);
      if (!s) return;
      var cur = ctx.state[d.id] == null ? d.def : ctx.state[d.id];
      s.value = String(cur); v.textContent = f(cur, digits);
      function on() { ctx.state[d.id] = parseFloat(s.value); v.textContent = f(ctx.state[d.id], digits); ctx.refresh(); }
      s.addEventListener('input', on);
      offs.push(function () { s.removeEventListener('input', on); });
    });
    return function () { offs.forEach(function (o) { o(); }); };
  }
  function st(ctx, d) { return ctx.state[d.id] == null ? d.def : ctx.state[d.id]; }

  var ZDEF = [{ id: 'zz', label: 'z', min: -4, max: 4, step: 0.05, def: 0.1 }];
  var TDEF = [{ id: 'T', label: 'temperature T', min: 0.2, max: 3, step: 0.05, def: 1 }];
  var LDEF = CL.map(function (c, i) { return { id: 'l' + i, label: 'z(' + c + ')', min: -3, max: 4, step: 0.1, def: LG[i] }; });

  /* ------------------------------------------------------------------ lesson */
  LV.create({
    glossary: {
      'activation function': 'A fixed, simple function applied to every neuron\'s z on its own. It has no learned parameters; its job is to bend the otherwise straight-line maths.',
      'linear': 'A function made only of multiply-by-a-constant and add. Its graph is a straight line (or flat plane). Chaining linear functions always gives another linear function.',
      'non-linearity': 'Any function whose graph is not a straight line — ReLU, sigmoid, tanh, GELU. Placed between layers, it stops them collapsing into one.',
      'ReLU': 'Rectified Linear Unit: max(0, z). Negative in, 0 out; positive in, unchanged out.',
      'sigmoid': 'σ(z) = 1 / (1 + e^−z). Squashes any number into the range 0 to 1, so it can be read as a probability.',
      'tanh': 'Hyperbolic tangent. An S-curve like sigmoid, but from −1 to 1 and centred on 0.',
      'GELU': 'Gaussian Error Linear Unit: z · Φ(z), where Φ is the normal distribution\'s CDF. A smooth version of ReLU used in GPT-2 and BERT.',
      'saturation': 'When an S-shaped function is on its flat part, so changing z barely changes the output. Gradients there are close to zero.',
      'logit': 'A raw, unnormalised score for one class. Any real number. Softmax turns a vector of logits into probabilities.',
      'softmax': 'softmax(z)ᵢ = e^zᵢ / Σⱼ e^zⱼ. Turns any vector into positive numbers that sum to 1.',
      'probability distribution': 'A list of non-negative numbers that add up to exactly 1, one per possible outcome.',
      'temperature': 'A number T that logits are divided by before softmax. T < 1 sharpens the distribution, T > 1 flattens it.',
      'element-wise': 'Applied to each number of a vector separately, with no interaction between them.'
    },

    steps: [
      /* =============================== 1. Why bend at all =============================== */
      {
        chapter: 'Why bend at all?',
        title: 'Where lesson 03 left off',
        text: '<p>This is the network from lesson 03: <span class="c-accent">x = [1.0, 2.0]</span> goes in, the hidden layer computes <code>z₁ = W₁x + b₁ = [' + Z1.map(f).join(', ') + ']</code>, ' +
          '<span class="term">ReLU</span> turns that into <code>h = [' + H.map(f).join(', ') + ']</code>, and the output neuron produces <span class="c-green">' + f(OUT_RELU) + '</span>.</p>' +
          '<p>Lesson 03 slipped that <span class="c-orange">ReLU</span> in "between layers" and promised to explain it. This lesson keeps that promise, and then deals with the other end of the network: turning raw scores into probabilities.</p>',
        scene: function () {
          return [
            title('x → W₁x + b₁ → ReLU → w₂·h + b₂'),
            valRow('xv', 60, 230, X, 'accent', { label: 'x', shape: '(2,)', digits: 1 }),
            valRow('z1', 250, 230, Z1, 'purple', { label: 'z₁ = W₁x + b₁', shape: '(3,)' }),
            S.box({ key: 'act', x: 560, y: 254, anchor: 'center', w: 110, h: 54, text: 'ReLU', tone: 'orange', bold: true, size: 16, glow: true }),
            valRow('hv', 650, 230, H, 'purple', { label: 'h', shape: '(3,)' }),
            S.box({ key: 'ov', x: 940, y: 254, anchor: 'center', w: 70, h: 44, text: f(OUT_RELU), tone: 'green', mono: true, bold: true, size: 16, label: 'out' }),
            S.arrow({ key: 'a1', from: 'xv', to: 'z1', tone: 'muted' }),
            S.arrow({ key: 'a2', from: 'z1', to: 'act', tone: 'muted' }),
            S.arrow({ key: 'a3', from: 'act', to: 'hv', tone: 'muted' }),
            S.arrow({ key: 'a4', from: 'hv', to: 'ov', tone: 'muted' }),
            cap('The orange box is an activation function. What would happen if we just deleted it?', 400)
          ];
        }
      },
      {
        chapter: 'Why bend at all?',
        title: 'Delete the activation and see what happens',
        text: '<p>Take ReLU out. Now the output neuron reads z₁ directly:</p>' +
          '<div class="formula">out = w₂ · z₁ + b₂ = 1.0×0.1 + (−0.5)×(−0.3) + 0.8×1.25 − 0.2 = ' + f(OUT_LIN) + '</div>' +
          '<p>A different number, fine. But the real problem is not this one number. It is that the two layers have become <b>secretly one layer</b>. The next step shows it.</p>',
        scene: function () {
          return [
            title('Without an activation: out = ' + f(OUT_LIN)),
            valRow('xv', 60, 230, X, 'accent', { label: 'x', shape: '(2,)', digits: 1 }),
            valRow('z1', 250, 230, Z1, 'purple', { label: 'z₁ = W₁x + b₁', shape: '(3,)' }),
            S.box({ key: 'act', x: 560, y: 254, anchor: 'center', w: 110, h: 54, text: 'ReLU', tone: 'red', bold: true, size: 16, dim: true, style: 'text-decoration:line-through' }),
            S.box({ key: 'ov', x: 940, y: 254, anchor: 'center', w: 70, h: 44, text: f(OUT_LIN), tone: 'green', mono: true, bold: true, size: 16, label: 'out' }),
            S.arrow({ key: 'a5', points: ['z1@bottom', [367, 360], [940, 360], 'ov@bottom'], tone: 'orange', width: 2.2, label: 'w₂ · z₁ + b₂', labelDy: 0 }),
            S.arrow({ key: 'a1', from: 'xv', to: 'z1', tone: 'muted' }),
            cap('−0.3 is no longer clipped to 0, so it now contributes (−0.5)×(−0.3) = +0.15.', 420)
          ];
        }
      },
      {
        chapter: 'Why bend at all?',
        title: 'Two linear layers are just one linear layer',
        text: '<p>Write the two layers out and multiply through:</p>' +
          '<div class="formula">out = w₂(W₁x + b₁) + b₂ = (w₂W₁) x + (w₂·b₁ + b₂)</div>' +
          '<p><code>w₂W₁</code> is a <code>(1 × 3)·(3 × 2) → (1 × 2)</code> matrix multiply: <span class="c-purple">[' + WC.map(f).join(', ') + ']</span>. ' +
          'And <code>w₂·b₁ + b₂ = ' + f(BC) + '</code>. So the whole 13-parameter network is the <b>single neuron</b> <code>w = [' + WC.map(f).join(', ') + '], b = ' + f(BC) + '</code>:</p>' +
          '<div class="formula">1.6×1.0 + 0.025×2.0 − 0.6 = ' + f(OUT_COL) + '</div>' +
          '<p>Same answer, ' + f(OUT_COL) + '. The hidden layer did nothing a single neuron could not.</p>' +
          '<div class="note key">Stacking <span class="term">linear</span> layers never adds power: 2 layers, 100 layers, it always collapses into one <code>Wx + b</code>. An activation function between them is what stops the collapse.</div>',
        scene: function () {
          return [
            title('w₂(W₁x + b₁) + b₂  =  (w₂W₁)x + (w₂·b₁ + b₂)'),
            S.region({ key: 'rgA', x: 60, y: 90, w: 400, h: 300, title: 'two layers, 13 parameters', tone: 'purple' }),
            S.matrix({ key: 'W1m', x: 90, y: 140, data: W1, cell: 58, cellH: 36, tone: 'purple', label: 'W₁', showShape: '3 × 2', digits: 2 }),
            S.vector({ key: 'b1m', x: 260, y: 140, values: B1, vertical: true, cell: 58, cellH: 36, tone: 'purple', label: 'b₁', showShape: '3 × 1', digits: 1 }),
            S.matrix({ key: 'W2m', x: 90, y: 310, data: [W2], cell: 58, cellH: 36, tone: 'purple', label: 'w₂', showShape: '1 × 3', digits: 1 }),
            S.vector({ key: 'b2m', x: 330, y: 310, values: [B2], cell: 58, cellH: 36, tone: 'purple', label: 'b₂', digits: 1 }),
            S.arrow({ key: 'col', from: 'rgA', to: 'rgB', tone: 'orange', width: 2.5, label: 'multiply out' }),
            S.region({ key: 'rgB', x: 590, y: 150, w: 350, h: 180, title: 'one neuron, 3 parameters', tone: 'orange' }),
            S.vector({ key: 'wc', x: 620, y: 200, values: WC, cell: 72, cellH: 40, tone: 'orange', label: 'w = w₂W₁', showShape: '(2,)', digits: 3, glow: true }),
            S.box({ key: 'bc', x: 860, y: 240, anchor: 'center', w: 90, h: 40, text: f(BC), tone: 'orange', mono: true, bold: true, label: 'b' }),
            S.box({ key: 'chk', x: 500, y: 440, anchor: 'top', w: 600, h: 46, text: '1.6×1.0 + 0.025×2.0 − 0.6 = ' + f(OUT_COL) + '   ✓ same as before', tone: 'green', mono: true, bold: true })
          ];
        }
      },
      {
        chapter: 'Why bend at all?',
        title: 'With ReLU, lines can bend',
        text: '<p>Now put the activation back. Here is a network with <b>one</b> input x, three hidden ReLU neurons and an output, drawn as a graph of output against input:</p>' +
          '<div class="formula">out = ReLU(x) − 2·ReLU(x − 1) + ReLU(x − 2)</div>' +
          '<p>Each <span class="c-muted">dashed</span> ReLU is a straight line with one kink. Added together they make a <span class="c-orange">bump</span> — up from 0 to 1, back down to 0, then flat. No single straight line can do that.</p>' +
          '<div class="note analogy">Think of each ReLU neuron as a hinge. A linear layer can only give you a straight ruler; a layer of ReLUs gives you a ruler with hinges, and with enough hinges you can bend it to follow any curve you like.</div>' +
          '<div class="note scale">This is why networks can learn almost anything: with enough ReLU neurons, a network can approximate any reasonable function as closely as you want. Real models use thousands of these hinges per layer.</div>',
        scene: function () {
          var R = ACT.relu;
          return [
            title('Three ReLUs add up to a bump'),
            S.html({
              key: 'plotB', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 'b', w: 560, h: 420, xr: [-1, 4], yr: [-1.5, 2.5], xlabel: 'input x',
                curves: [
                  { fn: function (x) { return R(x); }, tone: 'accent', width: 2, dash: '6 5', opacity: 0.8, label: 'ReLU(x)', lx: 1.7, ldx: -78, ldy: 0 },
                  { fn: function (x) { return -2 * R(x - 1); }, tone: 'red', width: 2, dash: '6 5', opacity: 0.8, label: '−2·ReLU(x−1)', lx: 1.5, ldx: 8, ldy: 18 },
                  { fn: function (x) { return R(x - 2); }, tone: 'teal', width: 2, dash: '6 5', opacity: 0.8, label: 'ReLU(x−2)', lx: 3.4, ldx: -10, ldy: 22 },
                  { fn: function (x) { return R(x) - 2 * R(x - 1) + R(x - 2); }, tone: 'orange', width: 4 }
                ],
                points: [{ x: 1, y: 1, tone: 'orange', label: 'peak (1, 1)', dx: -12, dy: -6, anchor: 'end' }]
              })
            }),
            S.text({ key: 'side', x: 660, y: 140, w: 300, cls: 'wrap neutraltext', size: 14.5, text: 'Orange = the network\'s output.\n\nAt x = 0 the first hinge starts the climb. At x = 1 the second hinge (weight −2) turns it downward. At x = 2 the third hinge flattens it out.\n\nWithout ReLU all three would be plain lines, and their sum would be one more plain line.' })
          ];
        }
      },

      /* =============================== 2. ReLU =============================== */
      {
        chapter: 'ReLU',
        title: 'ReLU: keep positives, zero negatives',
        text: '<p><span class="term">ReLU</span> is the simplest <span class="term">non-linearity</span> there is:</p>' +
          '<div class="formula">ReLU(z) = max(0, z)</div>' +
          '<p>Left of zero the graph is flat at 0; right of zero it is the line <i>y = z</i>. One kink, at z = 0. The three dots are our hidden layer\'s values: ' +
          '<span class="c-orange">0.1 → 0.1</span>, <span class="c-red">−0.3 → 0</span>, <span class="c-orange">1.25 → 1.25</span>.</p>' +
          '<p>It is applied <span class="term">element-wise</span>: each of the 3 numbers goes through on its own, so a <code>(3,)</code> vector comes out as a <code>(3,)</code> vector.</p>',
        scene: function () {
          return [
            title('ReLU(z) = max(0, z)'),
            S.html({
              key: 'plotR', x: 60, y: 70, w: 500, h: 420, html: plot({
                id: 'r', w: 500, h: 420, xr: [-2, 2], yr: [-1, 2], xlabel: 'z',
                curves: [{ fn: ACT.relu, tone: 'orange', width: 4 }],
                points: [{ x: Z1[0], y: H[0], tone: 'orange', label: '0.1→0.1', dx: -8, dy: -12, anchor: 'end' }, { x: Z1[1], y: H[1], tone: 'red', label: '−0.3→0', dy: 22, anchor: 'middle', dx: 0 }, { x: Z1[2], y: H[2], tone: 'orange', label: '1.25→1.25', dx: -10, anchor: 'end' }]
              })
            }),
            valRow('z1', 620, 140, Z1, 'purple', { label: 'z₁', shape: '(3,)', extra: { hl: { cells: [[0, 1]], tone: 'red' } } }),
            S.arrow({ key: 'ar', from: 'z1@bottom', to: 'hv@top', tone: 'orange', label: 'ReLU', width: 2.2 }),
            valRow('hv', 620, 320, H, 'green', { label: 'h = ReLU(z₁)', shape: '(3,)', extra: { hl: { cells: [[0, 1]], tone: 'red' } } })
          ];
        }
      },
      {
        chapter: 'ReLU',
        title: 'Why ReLU became the default',
        text: '<p>ReLU took over hidden layers around 2011–2012 (it was a key ingredient of AlexNet) for three plain reasons:</p>' +
          '<ul><li><b>It is cheap.</b> One comparison. No exponentials.</li>' +
          '<li><b>Its slope is simple.</b> 1 for positive z, 0 for negative z. When lesson 06 sends error signals backwards, a slope of 1 passes them through undiminished, however many layers deep.</li>' +
          '<li><b>It switches neurons off.</b> Many neurons output exactly 0 for a given input, which makes each input use a different subset of the network.</li></ul>' +
          '<div class="note warn"><b>Dead ReLUs.</b> If a neuron\'s z is negative for <i>every</i> training example, its output is always 0 and its slope is always 0 — so training can never change its weights. It is "dead". Smooth variants like GELU (next chapter) avoid this.</div>',
        scene: function () {
          return [
            title('The slope of ReLU is 0 or 1'),
            S.html({
              key: 'plotR', x: 60, y: 70, w: 500, h: 420, html: plot({
                id: 'r', w: 500, h: 420, xr: [-2, 2], yr: [-1, 2], xlabel: 'z',
                curves: [{ fn: ACT.relu, tone: 'orange', width: 4 }, { fn: function (z) { return z > 0 ? 1 : 0; }, tone: 'purple', width: 2.5, dash: '6 4', label: 'slope', lx: 1.2, ldy: -10 }]
              })
            }),
            S.box({ key: 'sl0', x: 760, y: 170, anchor: 'center', w: 300, h: 60, text: 'z < 0:  output 0,  slope 0', tone: 'red', mono: true, bold: true }),
            S.box({ key: 'sl1', x: 760, y: 260, anchor: 'center', w: 300, h: 60, text: 'z > 0:  output z,  slope 1', tone: 'green', mono: true, bold: true }),
            S.text({ key: 'side', x: 610, y: 320, w: 310, cls: 'wrap neutraltext', size: 14, text: 'The dashed purple line is the slope (derivative). It is a step: flat 0, then flat 1. Lesson 06 uses exactly this when it pushes errors back through the network.' })
          ];
        }
      },

      /* =============================== 3. Sigmoid & tanh =============================== */
      {
        chapter: 'Sigmoid & tanh',
        title: 'Sigmoid squashes any number into (0, 1)',
        text: '<p>The <span class="term">sigmoid</span> is an S-shaped curve:</p>' +
          '<div class="formula">σ(z) = 1 / (1 + e^(−z))</div>' +
          '<ul><li>Very negative z → e^(−z) is huge → σ close to <b>0</b>.</li><li>z = 0 → e⁰ = 1 → σ = 1/2 = <b>0.5</b>.</li><li>Very positive z → e^(−z) is nearly 0 → σ close to <b>1</b>.</li></ul>' +
          '<p>It never quite reaches 0 or 1, and it never goes outside them. That is exactly what you want from a <b>probability</b>.</p>',
        scene: function () {
          return [
            title('σ(z) = 1 / (1 + e^(−z))'),
            S.html({
              key: 'plotS', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 's', w: 560, h: 420, xr: [-6, 6], yr: [-0.2, 1.2], xstep: 2, ystep: 0.5, xlabel: 'z', hlines: [1],
                curves: [{ fn: ACT.sigmoid, tone: 'green', width: 4 }],
                points: [{ x: 0, y: 0.5, tone: 'green', label: 'σ(0) = 0.5', dx: 10, dy: 16 }, { x: -4, y: ACT.sigmoid(-4), tone: 'muted', label: 'σ(−4) = ' + f(ACT.sigmoid(-4), 3), dy: -12, dx: -4 }, { x: 4, y: ACT.sigmoid(4), tone: 'muted', label: 'σ(4) = ' + f(ACT.sigmoid(4), 3), dy: 22, dx: -50 }]
              })
            }),
            S.text({ key: 'side', x: 660, y: 150, w: 300, cls: 'wrap neutraltext', size: 14.5, text: 'Input: any real number, from −∞ to +∞.\n\nOutput: always strictly between 0 and 1.\n\nOrder is preserved: a bigger z always gives a bigger σ(z).' })
          ];
        }
      },
      {
        chapter: 'Sigmoid & tanh',
        title: 'Our neuron says "52.5% yes"',
        text: '<p>Now apply sigmoid to the single neuron from lesson 03, <span class="c-accent">x = [1.0, 2.0]</span>, <span class="c-purple">w = [0.5, −0.25], b = 0.1</span>, which gave <code>z = ' + f(Z) + '</code>:</p>' +
          '<ol><li><code>e^(−0.1) = ' + f(EXPN, 4) + '</code></li><li><code>1 + ' + f(EXPN, 4) + ' = ' + f(1 + EXPN, 4) + '</code></li><li><code>1 / ' + f(1 + EXPN, 4) + ' = ' + f(SIG, 4) + '</code></li></ol>' +
          '<p>So the neuron\'s answer is <span class="c-green">σ(0.1) ≈ ' + f(SIG, 3) + '</span>: a <b>' + f(SIG * 100, 1) + '%</b> probability that the answer is "yes".</p>' +
          '<p>The correct answer for this example is yes (target <code>y = 1</code>). 52.5% is barely better than a coin flip. How bad is that, exactly, and how do we fix it? That is lesson 05, which starts from this number.</p>',
        scene: function () {
          return [
            title('σ(0.1) = ' + f(SIG, 4)),
            S.html({
              key: 'plotS', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 's', w: 560, h: 420, xr: [-6, 6], yr: [-0.2, 1.2], xstep: 2, ystep: 0.5, xlabel: 'z', hlines: [1],
                curves: [{ fn: ACT.sigmoid, tone: 'green', width: 4 }], vline: Z,
                points: [{ x: Z, y: SIG, tone: 'orange', label: 'σ(0.1) = ' + f(SIG, 3), r: 7, dx: 12, dy: 18 }]
              })
            }),
            S.box({ key: 'st1', x: 800, y: 120, anchor: 'center', w: 290, h: 42, text: 'z = 0.1', tone: 'accent', mono: true, bold: true }),
            S.box({ key: 'st2', x: 800, y: 195, anchor: 'center', w: 290, h: 42, text: 'e^(−0.1) = ' + f(EXPN, 4), tone: 'orange', mono: true }),
            S.box({ key: 'st3', x: 800, y: 270, anchor: 'center', w: 290, h: 42, text: '1 + ' + f(EXPN, 4) + ' = ' + f(1 + EXPN, 4), tone: 'orange', mono: true }),
            S.box({ key: 'st4', x: 800, y: 345, anchor: 'center', w: 290, h: 42, text: '1 / ' + f(1 + EXPN, 4) + ' = ' + f(SIG, 4), tone: 'green', mono: true, bold: true, glow: true }),
            S.arrow({ key: 'q1', from: 'st1', to: 'st2', tone: 'muted' }),
            S.arrow({ key: 'q2', from: 'st2', to: 'st3', tone: 'muted' }),
            S.arrow({ key: 'q3', from: 'st3', to: 'st4', tone: 'muted' }),
            S.box({ key: 'tg', x: 800, y: 440, anchor: 'center', w: 290, h: 46, text: 'target y = 1   →   lesson 05', tone: 'neutral', bold: true })
          ];
        }
      },
      {
        chapter: 'Sigmoid & tanh',
        title: 'The flat ends: saturation',
        text: '<p>Look at the ends of the S. Between z = 4 and z = 6 the curve barely moves: σ(4) = ' + f(ACT.sigmoid(4), 4) + ', σ(6) = ' + f(ACT.sigmoid(6), 4) + '. ' +
          'When a sigmoid sits out there, nudging z changes almost nothing. This is called <span class="term">saturation</span>.</p>' +
          '<p>The slope (dashed) is highest in the middle, where it is exactly <b>0.25</b>, and falls towards 0 on both sides.</p>' +
          '<div class="note warn">Why it matters: training (lesson 06) multiplies slopes together layer by layer. Stack ten sigmoid layers and you multiply numbers ≤ 0.25 ten times — the learning signal all but vanishes. ' +
          'This "vanishing gradient" is why hidden layers moved from sigmoid to ReLU. Sigmoid is still the right choice at the <b>output</b> of a yes/no model.</div>',
        scene: function () {
          var sg = ACT.sigmoid;
          return [
            title('Flat ends, slope at most 0.25'),
            S.html({
              key: 'plotS', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 's', w: 560, h: 420, xr: [-6, 6], yr: [-0.2, 1.2], xstep: 2, ystep: 0.5, xlabel: 'z', hlines: [1],
                curves: [{ fn: sg, tone: 'green', width: 4 }, { fn: function (z) { return sg(z) * (1 - sg(z)); }, tone: 'purple', width: 2.5, dash: '6 4', label: 'slope = σ(1−σ)', lx: 1.3, ldx: 4, ldy: -6 }],
                points: [{ x: 0, y: 0.25, tone: 'purple', label: '0.25', dx: -10, anchor: 'end' }, { x: 5, y: sg(5), tone: 'red', label: 'flat', dx: -6, dy: 20, anchor: 'middle' }, { x: -5, y: sg(-5), tone: 'red', label: 'flat', dx: 0, dy: -12, anchor: 'middle' }]
              })
            }),
            S.text({ key: 'side', x: 660, y: 140, w: 300, cls: 'wrap neutraltext', size: 14.5, text: 'σ(4) = ' + f(sg(4), 4) + '\nσ(6) = ' + f(sg(6), 4) + '\n\nTwo whole units of z bought only ' + f(sg(6) - sg(4), 4) + ' of output.\n\nOur z = 0.1 sits in the steep middle, so a small change in z still moves σ noticeably — good news for lesson 05.' })
          ];
        }
      },
      {
        chapter: 'Sigmoid & tanh',
        title: 'tanh: the same S, centred on zero',
        text: '<p><span class="term">tanh</span> is the sigmoid\'s sibling. Same S shape, but it runs from <b>−1 to 1</b> and passes through 0 at z = 0. In fact it is a stretched, shifted sigmoid:</p>' +
          '<div class="formula">tanh(z) = 2·σ(2z) − 1</div>' +
          '<p>For our neuron, <code>tanh(0.1) = ' + f(ACT.tanh(Z), 4) + '</code> — close to z itself, because near 0 the curve is almost the line y = z.</p>' +
          '<p>Being centred on 0 made tanh popular in older recurrent networks (LSTMs). It saturates at both ends just like sigmoid, so it shares the vanishing-gradient problem.</p>',
        scene: function () {
          return [
            title('tanh(z) runs from −1 to 1'),
            S.html({
              key: 'plotS', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 's', w: 560, h: 420, xr: [-4, 4], yr: [-1.3, 1.3], xstep: 1, ystep: 0.5, xlabel: 'z', hlines: [1, -1],
                curves: [{ fn: ACT.sigmoid, tone: 'green', width: 2.5, opacity: 0.45, label: 'sigmoid', lx: -3.8, ldy: -10 }, { fn: ACT.tanh, tone: 'teal', width: 4, label: 'tanh', lx: 1.6, ldx: -42, ldy: -8 }],
                points: [{ x: Z, y: ACT.tanh(Z), tone: 'orange', label: 'tanh(0.1) = ' + f(ACT.tanh(Z), 3), dx: 12, dy: 18 }]
              })
            }),
            S.box({ key: 'cmp0', x: 800, y: 170, anchor: 'center', w: 290, h: 56, text: 'sigmoid:  0 … 1\nσ(0) = 0.5', tone: 'green', mono: true }),
            S.box({ key: 'cmp1', x: 800, y: 260, anchor: 'center', w: 290, h: 56, text: 'tanh:  −1 … 1\ntanh(0) = 0', tone: 'teal', mono: true, bold: true })
          ];
        }
      },

      /* =============================== 4. GELU & the modern zoo =============================== */
      {
        chapter: 'GELU & friends',
        title: 'GELU: a smooth ReLU',
        text: '<p>Transformers mostly use <span class="term">GELU</span> instead of ReLU (GPT-2, BERT and many others):</p>' +
          '<div class="formula">GELU(z) = z · Φ(z)</div>' +
          '<p>Φ(z) is the probability that a standard normal random number is below z — another S-curve from 0 to 1. So GELU multiplies z by a soft "how positive is it?" gate, instead of ReLU\'s hard on/off switch.</p>' +
          '<p>Through our hidden values: <code>GELU(0.1) = ' + f(ACT.gelu(0.1), 4) + '</code>, <code>GELU(−0.3) = ' + f(ACT.gelu(-0.3), 4) + '</code>, <code>GELU(1.25) = ' + f(ACT.gelu(1.25), 4) + '</code>. ' +
          'Notice −0.3 is no longer exactly 0: small negatives leak through a little, so the neuron is never completely dead.</p>',
        deeper: '<p>Φ(z) = ½(1 + erf(z/√2)). GPT-2 actually uses the fast approximation 0.5·z·(1 + tanh(√(2/π)·(z + 0.044715·z³))), which agrees with the exact form to about 3 decimal places. ' +
          'GELU dips to a minimum of about −0.17 near z = −0.75 before returning to 0 — a small "negative bump" that ReLU does not have.</p>',
        scene: function () {
          return [
            title('GELU(z) = z · Φ(z)'),
            S.html({
              key: 'plotG', x: 60, y: 70, w: 560, h: 420, html: plot({
                id: 'g', w: 560, h: 420, xr: [-3, 3], yr: [-1, 3], xstep: 1, ystep: 1, xlabel: 'z',
                curves: [{ fn: ACT.relu, tone: 'orange', width: 2.5, opacity: 0.45, dash: '6 4', label: 'ReLU', lx: 2.3, ldx: -46, ldy: -10 }, { fn: ACT.gelu, tone: 'purple', width: 4, label: 'GELU', lx: 2.6, ldx: 6, ldy: 18 }],
                points: Z1.map(function (z, i) { return { x: z, y: ACT.gelu(z), tone: i === 1 ? 'red' : 'purple', r: 6 }; })
              })
            }),
            valRow('z1', 650, 140, Z1, 'purple', { label: 'z₁', shape: '(3,)' }),
            S.arrow({ key: 'ar', from: 'z1@bottom', to: 'gv@top', tone: 'purple', label: 'GELU', width: 2.2 }),
            S.vector({ key: 'gv', x: 650, y: 300, values: Z1.map(ACT.gelu), cell: 76, cellH: 40, tone: 'green', digits: 4, label: 'GELU(z₁)', showShape: '(3,)', hl: { cells: [[0, 1]], tone: 'red' } }),
            S.text({ key: 'side', x: 650, y: 410, w: 300, cls: 'wrap neutraltext', size: 13.5, text: 'Compare ReLU(z₁) = [0.1, 0, 1.25]. GELU is a touch smaller for positives and slightly negative for −0.3.' })
          ];
        }
      },
      {
        chapter: 'GELU & friends',
        title: 'Try it: one z, four activations',
        text: '<p>Drag <b>z</b>. The orange line marks it on all four curves, and the boxes show each activation\'s output.</p>' +
          '<ul><li>Far right: ReLU, GELU and z itself almost agree; sigmoid and tanh are pinned near 1.</li>' +
          '<li>Far left: ReLU and GELU go to 0, sigmoid to 0, tanh to −1.</li>' +
          '<li>Around 0 they differ the most — and that is where most neurons spend their time.</li></ul>' +
          '<p>Start position is our neuron\'s z = 0.1.</p>',
        scene: function (S2, ctx) {
          var z = st(ctx, ZDEF[0]);
          var names = [['relu', 'ReLU', 'orange'], ['gelu', 'GELU', 'purple'], ['sigmoid', 'sigmoid', 'green'], ['tanh', 'tanh', 'teal']];
          var items = [
            title('Four activations at z = ' + f(z, 2)),
            S.html({
              key: 'plotZ', x: 40, y: 70, w: 560, h: 420, html: plot({
                id: 'z', w: 560, h: 420, xr: [-4, 4], yr: [-1.5, 4], xstep: 1, ystep: 1, xlabel: 'z', vline: z,
                curves: names.map(function (n) { return { fn: ACT[n[0]], tone: n[2], width: 3 }; }),
                points: names.map(function (n) { return { x: z, y: ACT[n[0]](z), tone: n[2], r: 5.5 }; })
              })
            }),
            S.html({ key: 'ui', x: 650, y: 84, w: 300, h: 60, html: sliderHtml(ZDEF, 'orange') })
          ];
          names.forEach(function (n, i) {
            items.push(S.box({ key: 'av' + i, x: 650, y: 170 + i * 64, w: 300, h: 50, text: n[1] + '(' + f(z, 2) + ') = ' + f(ACT[n[0]](z), 4), tone: n[2], mono: true, bold: true }));
          });
          return items;
        },
        onEnter: function (ctx) { return wire(ctx, ZDEF, 2); }
      },
      {
        chapter: 'GELU & friends',
        title: 'Which activation goes where',
        text: '<p>The choice depends on <b>where in the network</b> the function sits:</p>' +
          '<ul><li><b>Hidden layers</b> need cheap, non-saturating bends: ReLU, GELU, or SiLU (z·σ(z), used inside the SwiGLU blocks of Llama and Mistral).</li>' +
          '<li><b>A yes/no output</b> needs one probability: sigmoid.</li>' +
          '<li><b>A pick-one-of-many output</b> needs a whole <span class="term">probability distribution</span>: softmax — the rest of this lesson.</li></ul>' +
          '<div class="note scale">In a transformer, the activation lives in the MLP block from lesson 03 (768 → 3072 → 768 in GPT-2), applied to all 3072 hidden numbers, for every token, in every layer. Softmax appears at the very end, over the whole vocabulary, and inside attention.</div>',
        scene: function () {
          return [
            title('Hidden layers bend, output layers decide'),
            S.box({ key: 'r0', x: 90, y: 100, w: 230, h: 300, text: '', tone: 'neutral', label: 'input', style: 'background:transparent' }),
            S.box({ key: 'h0', x: 110, y: 220, w: 190, h: 60, text: 'x', tone: 'accent', mono: true, bold: true, size: 16 }),
            S.box({ key: 'h1', x: 380, y: 100, w: 250, h: 300, text: '', tone: 'purple', label: 'hidden layers', style: 'background:transparent' }),
            S.box({ key: 'hl0', x: 400, y: 130, w: 210, h: 60, text: 'ReLU', tone: 'orange', bold: true, sub: 'classic MLPs, CNNs' }),
            S.box({ key: 'hl1', x: 400, y: 230, w: 210, h: 60, text: 'GELU', tone: 'purple', bold: true, sub: 'GPT-2, BERT' }),
            S.box({ key: 'hl2', x: 400, y: 330, w: 210, h: 50, text: 'SiLU / SwiGLU', tone: 'purple', bold: true }),
            S.box({ key: 'o0', x: 690, y: 100, w: 260, h: 300, text: '', tone: 'green', label: 'output layer', style: 'background:transparent' }),
            S.box({ key: 'ol0', x: 710, y: 150, w: 220, h: 70, text: 'sigmoid\none yes/no probability', tone: 'green', bold: true }),
            S.box({ key: 'ol1', x: 710, y: 270, w: 220, h: 70, text: 'softmax\none of many classes', tone: 'green', bold: true, glow: true }),
            S.arrow({ key: 'aa0', from: 'r0', to: 'h1', tone: 'muted' }),
            S.arrow({ key: 'aa1', from: 'h1', to: 'o0', tone: 'muted' }),
            cap('Next: softmax, the function at the end of every classifier and every LLM.', 470)
          ];
        }
      },

      /* =============================== 5. Softmax =============================== */
      {
        chapter: 'Softmax',
        title: 'Three classes, three raw scores',
        text: '<p>Suppose a network looks at a picture and must answer <b>cat, dog or bird</b>. Its last layer has 3 neurons, one per class, and their raw outputs are <span class="c-accent">z = [2.0, 1.0, 0.1]</span>, shape <code>(3,)</code>.</p>' +
          '<p>These raw scores are called <span class="term">logit</span>s. They can be any real number, negative or bigger than 1, and they do not add up to anything in particular. "Cat" is clearly ahead — but by how much?</p>' +
          '<p>Sigmoid on each score separately would not help: σ(2.0), σ(1.0) and σ(0.1) are ' + LG.map(function (v) { return f(ACT.sigmoid(v), 3); }).join(', ') + ', which add up to ' + f(LG.reduce(function (a, v) { return a + ACT.sigmoid(v); }, 0), 3) + ', not 1. ' +
          'We need the three answers to compete for a single unit of probability.</p>',
        scene: function () {
          return softmaxStage({ dimExp: true, ex: { dim: true } }).concat([
            title('Logits: raw scores, one per class'),
            cap('Logits are any real numbers. We want probabilities: all positive, summing to exactly 1.', 470)
          ]);
        }
      },
      {
        chapter: 'Softmax',
        title: 'Step 1: exponentiate every logit',
        text: '<p><span class="term">softmax</span> works in two moves. First, raise e (≈ 2.718) to the power of each logit:</p>' +
          '<ul><li><code>e^2.0 = ' + f(EX[0], 3) + '</code></li><li><code>e^1.0 = ' + f(EX[1], 3) + '</code></li><li><code>e^0.1 = ' + f(EX[2], 3) + '</code></li></ul>' +
          '<p><b>Why e?</b> Three reasons. e<sup>z</sup> is <b>always positive</b>, even for negative z, so no probability can be negative. It <b>keeps the order</b>: bigger logit, bigger result. And it <b>stretches gaps</b>: a 1-point lead in logits becomes a 2.718× lead.</p>',
        scene: function () {
          return softmaxStage({ ex: { values: EX, digits: 3, cellFrom: 'lg', glow: true } }).concat([
            title('eᶻ makes everything positive'),
            cap('Each logit independently: e^2.0 = ' + f(EX[0], 3) + ',  e^1.0 = ' + f(EX[1], 3) + ',  e^0.1 = ' + f(EX[2], 3) + '.', 470)
          ]);
        }
      },
      {
        chapter: 'Softmax',
        title: 'Step 2: divide by the total',
        text: '<p>Add the three exponentials: <code>' + EX.map(function (v) { return f(v, 3); }).join(' + ') + ' = ' + f(ESUM, 3) + '</code>. Then divide each one by that total:</p>' +
          '<div class="formula">softmax(z)ᵢ = e^zᵢ / Σⱼ e^zⱼ</div>' +
          '<ul>' + CL.map(function (c, i) { return '<li><code>' + c + ': ' + f(EX[i], 3) + ' / ' + f(ESUM, 3) + ' = ' + f(PR[i], 3) + '</code></li>'; }).join('') + '</ul>' +
          '<p>Each one is now a share of the whole. <span class="c-green">Cat ' + f(PR[0] * 100, 1) + '%, dog ' + f(PR[1] * 100, 1) + '%, bird ' + f(PR[2] * 100, 1) + '%</span>.</p>',
        scene: function () {
          return softmaxStage({ ex: { values: EX, digits: 3 }, pb: { values: PR, hl: 0, label: 'probabilities (sum = 1.000)' } }).concat([
            title('Divide by the sum: e^zᵢ / Σ e^z'),
            S.box({ key: 'sum', x: 490, y: 290, anchor: 'center', w: 190, h: 46, text: 'Σ = ' + f(ESUM, 3), tone: 'orange', mono: true, bold: true, size: 16 }),
            S.arrow({ key: 'asum', from: 'ex@bottom', to: 'sum@top', tone: 'orange' }),
            S.arrow({ key: 'adiv', from: 'sum@right', to: 'pb@left', tone: 'green', label: '÷ Σ', width: 2.2 }),
            cap(CL.map(function (c, i) { return c + ' ' + f(EX[i], 3) + '/' + f(ESUM, 3) + ' = ' + f(PR[i], 3); }).join('    '), 470, 860)
          ]);
        }
      },
      {
        chapter: 'Softmax',
        title: 'What softmax guarantees',
        text: '<p>Look at what came out: <code>[' + PR.map(function (v) { return f(v, 3); }).join(', ') + ']</code>.</p>' +
          '<ul><li>Every value is <b>between 0 and 1</b>.</li><li>They <b>sum to exactly 1</b> (' + PR.map(function (v) { return f(v, 3); }).join(' + ') + ' = 1.000).</li>' +
          '<li>The <b>order</b> of the logits is kept: cat > dog > bird.</li><li>The winner gets the most, but <b>not everything</b> — dog and bird keep a real share. That is the "soft" in softmax; a hard max would give [1, 0, 0].</li></ul>' +
          '<p>So the output is a <span class="term">probability distribution</span> over the classes, shape <code>(3,)</code> in, <code>(3,)</code> out.</p>' +
          '<div class="note warn">Softmax output is <b>not</b> "how far apart" the logits are in a linear sense. Logits 2.0 vs 1.0 is a gap of 1, but 0.659 vs 0.242 is a ratio of e¹ ≈ 2.718. Each extra point of logit multiplies the odds by 2.718.</div>',
        scene: function () {
          return softmaxStage({ ex: { values: EX, digits: 3, dim: true }, lg: { dim: true }, pb: { values: PR, hl: [0, 1, 2], label: 'probabilities (sum = 1.000)' } }).concat([
            title('Positive, sum to 1, order kept'),
            S.box({ key: 'g1', x: 60, y: 300, w: 270, h: 46, text: 'all in (0, 1)', tone: 'green', bold: true }),
            S.box({ key: 'g2', x: 60, y: 360, w: 270, h: 46, text: 'sum = ' + f(PR.reduce(function (a, b) { return a + b; }, 0), 3), tone: 'green', bold: true, mono: true }),
            S.box({ key: 'g3', x: 360, y: 300, w: 270, h: 46, text: 'order kept: cat > dog > bird', tone: 'green', bold: true }),
            S.box({ key: 'g4', x: 360, y: 360, w: 270, h: 46, text: 'ratio cat/dog = e¹ = ' + f(PR[0] / PR[1], 3), tone: 'orange', bold: true, mono: true })
          ]);
        }
      },
      {
        chapter: 'Softmax',
        title: 'Only the differences between logits matter',
        text: '<p>Add 10 to every logit: <code>[12.0, 11.0, 10.1]</code>. The exponentials explode — e^12 = ' + f(EXS[0], 1) + ' — but every one is multiplied by the same factor e^10, which cancels in the division. ' +
          'The probabilities are <b>identical</b>: <code>[' + softmax(SHIFT).map(function (v) { return f(v, 3); }).join(', ') + ']</code>.</p>' +
          '<p>Real code uses this on purpose. With logits like 1000, e^1000 overflows to infinity. So libraries first <b>subtract the largest logit</b>: <code>[2.0, 1.0, 0.1] − 2.0 = [0, −1.0, −1.9]</code>. ' +
          'Now the biggest exponent is e⁰ = 1, nothing can overflow, and the answer is unchanged.</p>',
        code: 'def softmax(z):\n    z = z - z.max()          # shift: same answer, no overflow\n    e = np.exp(z)\n    return e / e.sum()',
        codeTitle: 'numerically stable softmax',
        scene: function () {
          var stable = LG.map(function (v) { return r4(v - 2.0); });
          return softmaxStage({ lg: { values: SHIFT, label: 'logits + 10', hl: { cells: [[0, 0], [0, 1], [0, 2]], tone: 'orange' } }, ex: { values: EXS, digits: 0, cell: 92, label: 'eᶻ (huge)' }, pb: { values: softmax(SHIFT), hl: 0, label: 'probabilities (unchanged)' } }).concat([
            title('softmax(z + c) = softmax(z)'),
            S.vector({ key: 'stb', x: 60, y: 330, values: stable, cell: 64, cellH: 40, tone: 'teal', label: 'stable trick: z − max(z)', labels: CL, digits: 1 }),
            S.box({ key: 'stb2', x: 360, y: 360, w: 300, h: 46, text: 'largest exponent = e⁰ = 1', tone: 'teal', bold: true, mono: true }),
            cap('Shift all logits by the same amount and the probabilities do not move.', 490)
          ]);
        }
      },
      {
        chapter: 'Softmax',
        title: 'Sigmoid is softmax with two classes',
        text: '<p>Here is a satisfying connection. Give softmax two logits, our neuron\'s <code>z = 0.1</code> for "yes" and a fixed <code>0</code> for "no":</p>' +
          '<div class="formula">softmax([0.1, 0]) = [e^0.1, e^0] / (e^0.1 + 1) = [' + softmax([0.1, 0]).map(function (v) { return f(v, 4); }).join(', ') + ']</div>' +
          '<p>The "yes" share is <b>' + f(softmax([0.1, 0])[0], 4) + '</b> — exactly σ(0.1) from earlier. Divide top and bottom by e^0.1 and you get <code>1 / (1 + e^(−0.1))</code>, the sigmoid formula.</p>' +
          '<p>So sigmoid is not a separate idea: it is softmax for the special case of two options, where only the difference between the two logits matters.</p>',
        scene: function () {
          var p2 = softmax([Z, 0]);
          return [
            title('softmax([z, 0])₀ = σ(z)'),
            S.vector({ key: 'lg', x: 60, y: 140, values: [Z, 0], cell: 64, cellH: 40, tone: 'accent', label: 'logits', labels: ['yes', 'no'], digits: 1, showShape: '(2,)' }),
            S.vector({ key: 'ex', x: 300, y: 140, values: [Math.exp(Z), 1], cell: 76, cellH: 40, tone: 'orange', label: 'eᶻ', labels: ['yes', 'no'], digits: 4, showShape: '(2,)' }),
            S.arrow({ key: 'aexp', from: 'lg@right', to: 'ex@left', tone: 'orange', label: 'eᶻ', width: 2.2 }),
            S.bars({ key: 'pb', x: 680, y: 100, w: 200, h: 250, values: p2, labels: ['yes', 'no'], max: 1, tone: 'green', digits: 4, hl: 0, label: 'softmax' }),
            S.arrow({ key: 'adiv', from: 'ex@right', to: 'pb@left', tone: 'green', label: '÷ ' + f(Math.exp(Z) + 1, 4), width: 2.2 }),
            S.box({ key: 'eqv', x: 60, y: 330, w: 520, h: 50, text: 'σ(0.1) = 1 / (1 + e^(−0.1)) = ' + f(SIG, 4), tone: 'green', mono: true, bold: true, glow: true }),
            cap('Same number, two routes. A yes/no model can use either one sigmoid output or a two-way softmax.', 470)
          ];
        }
      },
      {
        chapter: 'Softmax',
        title: 'Try it: temperature',
        text: '<p>Before softmax, logits are often divided by a <span class="term">temperature</span> T: <code>softmax(z / T)</code>. Drag T and watch the bars.</p>' +
          '<ul><li><b>T = 1</b>: plain softmax, ' + PR.map(function (v) { return f(v, 3); }).join(' / ') + '.</li>' +
          '<li><b>T → 0</b>: the gaps are magnified; cat takes nearly everything (at T = 0.2, ' + f(softmax(LG, 0.2)[0], 3) + ').</li>' +
          '<li><b>T large</b>: the gaps shrink; the bars level out towards 1/3 each.</li></ul>' +
          '<p>Temperature never changes the <b>order</b>, only how confident the distribution is. This is the same temperature knob you set when calling an LLM API.</p>',
        scene: function (S2, ctx) {
          var T = st(ctx, TDEF[0]);
          var scaled = LG.map(function (v) { return v / T; });
          var p = softmax(LG, T);
          return softmaxStage({ lg: { values: scaled, digits: 2, label: 'logits / T' }, ex: { values: scaled.map(Math.exp), digits: 2, label: 'e^(z/T)', cell: 84 }, pb: { values: p, hl: 0, label: 'softmax(z / T)' } }).concat([
            title('softmax(z / T) at T = ' + f(T, 2)),
            S.html({ key: 'ui', x: 60, y: 320, w: 380, h: 60, html: sliderHtml(TDEF, 'orange') }),
            cap('Low T = confident, high T = flat. The ranking never changes.', 470)
          ]);
        },
        onEnter: function (ctx) { return wire(ctx, TDEF, 2); }
      },
      {
        chapter: 'Softmax',
        title: 'Try it: drag the logits',
        text: '<p>Now move the logits themselves (T is back to 1).</p>' +
          '<ul><li>Raise <b>bird</b> above cat: it takes the lead, and the others shrink to make room — the sum stays 1.</li>' +
          '<li>Set all three equal: every class gets exactly 1/3, whatever the value.</li>' +
          '<li>Drag all three up together by the same amount: nothing changes. Only differences matter.</li></ul>',
        scene: function (S2, ctx) {
          var z = LDEF.map(function (d) { return st(ctx, d); });
          var p = softmax(z);
          var top = p.indexOf(Math.max.apply(null, p));
          return softmaxStage({ lg: { values: z, digits: 1 }, ex: { values: z.map(Math.exp), digits: 2, cell: 84 }, pb: { values: p, hl: top, label: 'probabilities (sum = ' + f(p.reduce(function (a, b) { return a + b; }, 0), 3) + ')' } }).concat([
            title('Logits compete for one unit of probability'),
            S.html({ key: 'ui', x: 60, y: 290, w: 380, h: 200, html: sliderHtml(LDEF, 'accent') })
          ]);
        },
        onEnter: function (ctx) { return wire(ctx, LDEF, 1); }
      },

      /* =============================== 6. In code & in LLMs =============================== */
      {
        chapter: 'In code & in LLMs',
        title: 'Every function in this lesson, in NumPy',
        text: '<p>Each activation is one line. Softmax is three, because of the max-subtraction trick.</p>' +
          '<p>The last block runs them on our numbers so you can check every value from this lesson.</p>',
        scene: function () {
          return [
            title('Activations and softmax in NumPy'),
            S.code({
              key: 'code', x: 60, y: 70, w: 880, h: 440, title: 'activations.py', lang: 'py', hl: [10, 11, 12, 13],
              code: 'import numpy as np\nfrom scipy.special import erf\n\n' +
                'def relu(z):    return np.maximum(0, z)\n' +
                'def sigmoid(z): return 1 / (1 + np.exp(-z))\n' +
                'def tanh(z):    return np.tanh(z)\n' +
                'def gelu(z):    return 0.5 * z * (1 + erf(z / np.sqrt(2)))\n\n' +
                '# softmax over the last axis, shifted for stability\n' +
                'def softmax(z):\n' +
                '    z = z - z.max(axis=-1, keepdims=True)\n' +
                '    e = np.exp(z)\n' +
                '    return e / e.sum(axis=-1, keepdims=True)\n\n' +
                'z1 = np.array([0.1, -0.3, 1.25])\n' +
                'relu(z1)                         # [0.1, 0., 1.25]\n' +
                'gelu(z1)                         # [' + Z1.map(function (v) { return ACT.gelu(v).toFixed(4); }).join(', ') + ']\n' +
                'sigmoid(0.1)                     # ' + SIG.toFixed(4) + '\n' +
                'softmax(np.array([2.0, 1.0, 0.1]))  # [' + PR.map(function (v) { return v.toFixed(4); }).join(', ') + ']'
            })
          ];
        }
      },
      {
        chapter: 'In code & in LLMs',
        title: 'In PyTorch, and a trap',
        text: '<p>PyTorch ships all of these, both as functions (<code>torch.relu</code>, <code>F.gelu</code>, <code>torch.sigmoid</code>, <code>torch.softmax</code>) and as layers (<code>nn.ReLU()</code>, <code>nn.GELU()</code>) you can drop into an <code>nn.Sequential</code>.</p>' +
          '<p><code>dim=-1</code> tells softmax which axis must sum to 1. For a batch of shape <code>(batch, classes)</code> you want each <b>row</b> to sum to 1, so it is the last axis.</p>' +
          '<div class="note warn"><b>Do not apply softmax twice.</b> <code>nn.CrossEntropyLoss</code> (lesson 05) expects <b>raw logits</b> and applies softmax internally. Feeding it probabilities squashes them a second time and quietly ruins training. Same for <code>BCEWithLogitsLoss</code> and sigmoid.</div>',
        scene: function () {
          return [
            title('torch: functions, layers, and dim=-1'),
            S.code({
              key: 'code', x: 60, y: 70, w: 880, h: 440, title: 'activations_torch.py', lang: 'py', hl: [12, 16, 17],
              code: 'import torch\nimport torch.nn.functional as F\n\n' +
                'z1 = torch.tensor([0.1, -0.3, 1.25])\n' +
                'torch.relu(z1)          # tensor([0.1000, 0.0000, 1.2500])\n' +
                'F.gelu(z1)              # tensor([' + Z1.map(function (v) { return ACT.gelu(v).toFixed(4); }).join(', ') + '])\n' +
                'torch.sigmoid(torch.tensor(0.1))   # tensor(' + SIG.toFixed(4) + ')\n\n' +
                'logits = torch.tensor([[2.0, 1.0, 0.1],     # batch of 2 examples,\n' +
                '                       [0.1, 0.0, 3.0]])    # shape (2, 3)\n\n' +
                'probs = torch.softmax(logits, dim=-1)      # each ROW sums to 1\n' +
                '# tensor([[' + PR.map(function (v) { return v.toFixed(4); }).join(', ') + '],\n#         [' + softmax([0.1, 0.0, 3.0]).map(function (v) { return v.toFixed(4); }).join(', ') + ']])\n\n' +
                'loss = F.cross_entropy(logits, torch.tensor([0, 2]))   # pass LOGITS,\n' +
                '# not probs: cross_entropy applies softmax itself'
            })
          ];
        }
      },
      {
        chapter: 'In code & in LLMs',
        title: 'Softmax picks the next word in an LLM',
        text: '<p>An LLM\'s last layer is exactly this, at scale. For the sentence <b>"the cat sat on the"</b>, the model produces one logit for <b>every token in its vocabulary</b>, and softmax turns them into a probability for each possible next token.</p>' +
          '<p>With our 8-token toy vocabulary the logits are <code>[' + VLOG.map(function (v) { return f(v, 1); }).join(', ') + ']</code>, and softmax gives <span class="c-green">"mat" ' + f(VPR[5] * 100, 1) + '%</span>, "dog" ' + f(VPR[6] * 100, 1) + '%, and the rest smaller shares — summing to 1.</p>' +
          '<div class="note scale">GPT-2 has a vocabulary of 50,257 tokens, so its final softmax turns 50,257 logits into 50,257 probabilities — for every token it generates. Softmax also appears inside every attention layer, deciding how much each word looks at each other word (section 2).</div>',
        scene: function () {
          var top = VPR.indexOf(Math.max.apply(null, VPR));
          return [
            title('"the cat sat on the" → ?'),
            S.vector({ key: 'vl', x: 500, y: 80, anchor: 'top', values: VLOG, cell: 72, cellH: 38, tone: 'accent', digits: 1, label: 'logits, one per vocabulary token', labels: VOCAB, showShape: '(8,)' }),
            S.arrow({ key: 'vs', from: 'vl@bottom', to: 'vp@top', tone: 'orange', label: 'softmax', width: 2.5 }),
            S.bars({ key: 'vp', x: 110, y: 240, w: 780, h: 230, values: VPR, labels: VOCAB, max: 0.6, tone: 'green', digits: 3, hl: top, label: 'P(next token)' })
          ];
        }
      },
      {
        chapter: 'In code & in LLMs',
        title: 'From a probability to a lesson in being wrong',
        text: '<p>Back to our single neuron. The full pipeline is now complete:</p>' +
          '<div class="formula">x = [1.0, 2.0] → z = w·x + b = 0.1 → σ(z) = ' + f(SIG, 4) + '</div>' +
          '<p>The model says <b>52.5% yes</b>. The truth is <b>yes</b> (y = 1). Clearly it should be more confident — but to improve it we first need a single number that says <i>how wrong</i> 0.525 is, and a way to change w and b to make that number smaller.</p>' +
          '<p>That number is the <b>loss</b>, and the way to shrink it is <b>gradient descent</b>: lesson 05, starting from exactly this <span class="c-green">' + f(SIG, 4) + '</span>.</p>',
        scene: function () {
          return [
            title('z = 0.1  →  σ  →  0.525  vs  y = 1'),
            S.box({ key: 'p0', x: 110, y: 260, anchor: 'center', w: 140, h: 60, text: 'x = [1.0, 2.0]', tone: 'accent', mono: true, bold: true }),
            S.box({ key: 'p1', x: 330, y: 260, anchor: 'center', w: 150, h: 60, text: 'z = w·x + b\n= 0.1', tone: 'purple', mono: true, bold: true }),
            S.box({ key: 'p2', x: 545, y: 260, anchor: 'center', w: 130, h: 60, text: 'σ(z)\n= ' + f(SIG, 3), tone: 'green', mono: true, bold: true, glow: true }),
            S.box({ key: 'p3', x: 860, y: 260, anchor: 'center', w: 130, h: 60, text: 'target\ny = 1', tone: 'green', bold: true }),
            S.arrow({ key: 'pa0', from: 'p0', to: 'p1', tone: 'muted' }),
            S.arrow({ key: 'pa1', from: 'p1', to: 'p2', tone: 'muted' }),
            S.arrow({ key: 'pa2', from: 'p2', to: 'p3', tone: 'orange', dashed: true, label: 'how wrong?', width: 2.2 }),
            S.bars({ key: 'pb', x: 360, y: 350, w: 280, h: 150, values: [SIG, 1 - SIG], labels: ['P(yes)', 'P(no)'], max: 1, tone: 'green', digits: 3, hl: 0 }),
            cap('Lesson 05 measures the gap between 0.525 and 1 with cross-entropy, and walks w and b downhill to close it.', 540)
          ];
        }
      }
    ],

    summary: [
      'Without an activation, stacked layers collapse into one: our 2 → 3 → 1 network became the single neuron w = [1.6, 0.025], b = −0.6. Activations stop the collapse.',
      '<b>ReLU</b> = max(0, z) is a hinge: cheap, slope 0 or 1. Enough hinges can bend a network\'s output into any shape. <b>GELU</b> is its smooth cousin used in transformers.',
      '<b>Sigmoid</b> squashes z into (0, 1); our neuron\'s σ(0.1) = 0.525 is a probability. Its flat ends saturate, which is why hidden layers moved away from it.',
      '<b>Softmax</b> = exponentiate, then divide by the sum. [2.0, 1.0, 0.1] → [0.659, 0.242, 0.099]: positive, sums to 1, order kept.',
      'Only logit <b>differences</b> matter: subtract the max for numerical safety; sigmoid is softmax with two classes; temperature T rescales the gaps.',
      'An LLM ends in a softmax over its whole vocabulary. Pass <b>logits</b>, not probabilities, to cross-entropy loss.'
    ],

    quiz: [
      {
        q: 'A network has three linear layers and no activation functions. Compared with a single linear layer, it can represent…',
        options: ['far more complex functions', 'exactly the same set of functions', 'only functions that pass through the origin', 'nothing — it will not run'],
        answer: 1,
        why: 'Multiplying out linear layers gives one W and one b, as we did with w₂W₁ = [1.6, 0.025] and b = −0.6. Depth only helps when non-linearities sit between the layers.'
      },
      {
        q: 'What is softmax([1, 1, 1, 1])?',
        options: ['[1, 1, 1, 1]', '[0.25, 0.25, 0.25, 0.25]', '[0.731, 0.731, 0.731, 0.731]', 'It depends on the temperature only'],
        answer: 1,
        why: 'All four exponentials are equal (e¹), so each gets 1/4 of the total. Equal logits always give a uniform distribution, whatever their value.'
      },
      {
        q: 'Why do softmax implementations subtract the largest logit before exponentiating?',
        options: ['To make the largest probability exactly 1', 'To avoid overflow: it gives the same answer because softmax only depends on differences between logits', 'To make the result sum to 1', 'Because negative logits are not allowed'],
        answer: 1,
        why: 'softmax(z − c) = softmax(z) for any constant c, since e^(−c) cancels top and bottom. Subtracting the max keeps every exponent ≤ 0, so nothing can overflow to infinity.'
      },
      {
        q: 'Our neuron outputs z = 0.1, and σ(0.1) ≈ 0.525. If training pushed z up to 3, roughly what would σ(z) become, and why are later gains harder?',
        options: ['0.95, and the curve flattens (saturates) as it nears 1, so each extra unit of z adds less', '3.0, because sigmoid passes positives through', '0.75, the curve is a straight line', '1.0 exactly'],
        answer: 0,
        why: 'σ(3) ≈ 0.953. Sigmoid never reaches 1, and near the top its slope σ(1−σ) is small, so the same nudge to z buys less and less probability.'
      },
      {
        q: 'You train a classifier with <code>nn.CrossEntropyLoss</code>. What should the last layer of your model output?',
        options: ['Softmax probabilities', 'Raw logits — the loss applies softmax itself', 'ReLU outputs', 'Sigmoid of each logit'],
        answer: 1,
        why: 'CrossEntropyLoss combines log-softmax and the loss in one numerically stable step. Applying softmax yourself first squashes the values twice and harms training.'
      },
      {
        q: 'GELU(−0.3) ≈ −0.115 while ReLU(−0.3) = 0. What practical benefit does that small negative output bring?',
        options: ['It makes the network linear again', 'The neuron still has a non-zero slope for slightly negative z, so it keeps learning instead of going "dead"', 'It guarantees outputs sum to 1', 'It makes GELU cheaper than ReLU'],
        answer: 1,
        why: 'ReLU\'s slope is exactly 0 for every negative z, so a neuron stuck there gets no learning signal. GELU is smooth, with a small non-zero slope just below 0, which avoids dead neurons.'
      }
    ]
  });
})();
