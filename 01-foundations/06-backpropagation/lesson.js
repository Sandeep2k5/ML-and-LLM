/* Lesson 01-06 — Backpropagation.
   Continues lesson 05's numbers exactly:
   x = [1.0, 2.0], w = [0.5, -0.25], b = 0.1, y = 1  ->  z = 0.1, p = 0.525, L = 0.644,
   gradient [-0.475, -0.950, -0.475].
   The "going deeper" chapter adds one output neuron (v = 2, c = 0) after a ReLU. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the numbers                                                         */
  /* ------------------------------------------------------------------ */
  var X = [1.0, 2.0], Y = 1;
  function sigm(z) { return 1 / (1 + Math.exp(-z)); }

  /* forward + backward through the one-neuron graph */
  function run(w1, w2, b) {
    var r = {};
    r.w1 = w1; r.w2 = w2; r.b = b;
    r.m1 = w1 * X[0]; r.m2 = w2 * X[1];
    r.z = r.m1 + r.m2 + b;
    r.p = sigm(r.z);
    r.L = -Math.log(r.p);
    /* backward */
    r.gL = 1;
    r.gp = -1 / r.p;                 /* d(-ln p)/dp */
    r.lsig = r.p * (1 - r.p);        /* dσ/dz */
    r.gz = r.gp * r.lsig;            /* = p - y */
    r.gm1 = r.gz; r.gm2 = r.gz; r.gb = r.gz;
    r.gw1 = r.gm1 * X[0]; r.gw2 = r.gm2 * X[1];
    r.gx1 = r.gm1 * w1; r.gx2 = r.gm2 * w2;
    return r;
  }
  var R = run(0.5, -0.25, 0.1);
  var EPS = 0.001;
  var NUM_W2 = (run(0.5, -0.25 + EPS, 0.1).L - R.L) / EPS;

  /* the two-layer version */
  var V = 2.0, Cb = 0.0;
  var D = (function () {
    var d = {};
    d.z1 = R.z; d.h = Math.max(0, d.z1);
    d.m3 = V * d.h; d.z2 = d.m3 + Cb; d.p = sigm(d.z2); d.L = -Math.log(d.p);
    d.gz2 = d.p - Y;
    d.gv = d.gz2 * d.h; d.gc = d.gz2;
    d.gh = d.gz2 * V;
    d.gz1 = d.z1 > 0 ? d.gh : 0;
    d.gw1 = d.gz1 * X[0]; d.gw2 = d.gz1 * X[1]; d.gb = d.gz1;
    return d;
  })();

  function f(v, d) {
    d = d == null ? 3 : d;
    var s = Math.abs(v).toFixed(d);
    return (v < 0 && +s !== 0 ? '−' : '') + s;
  }

  /* ------------------------------------------------------------------ */
  /* scene helpers                                                       */
  /* ------------------------------------------------------------------ */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function caption(t, y) {
    return S.text({ key: 'cap', x: 500, y: y || 500, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function work(t, o) {
    o = o || {};
    return S.box({ key: 'work', x: 500, y: o.y || 500, anchor: 'top', w: o.w || 780, h: o.h || 62, text: t, tone: o.tone || 'orange', mono: true, size: o.size || 15, bold: true });
  }
  function node(key, cx, cy, text, tone, o) {
    o = o || {};
    return S.box({ key: key, x: cx, y: cy, anchor: 'center', w: o.w || 62, h: o.h || 62, text: text, tone: tone || 'neutral', mono: true, bold: true,
      size: o.size || 22, style: o.square ? undefined : 'border-radius:50%', glow: o.glow, dim: o.dim, tip: o.tip, sub: o.sub, label: o.label });
  }
  function leaf(key, cy, text, tone, o) {
    o = o || {};
    return S.box({ key: key, x: 150, y: cy, anchor: 'left', w: 104, h: 40, text: text, tone: tone, mono: true, bold: true, size: 14, dim: o.dim, glow: o.glow });
  }
  function grad(key, x, y, text, o) {
    o = o || {};
    return S.token({ key: key, x: x, y: y, anchor: o.anchor || 'center', text: text, tone: o.tone || 'orange', size: 13, bold: true, glow: o.glow, dim: o.dim, from: o.from, delay: o.delay });
  }
  function local(key, x, y, text, o) {
    o = o || {};
    return S.text({ key: key, x: x, y: y, anchor: 'center', text: text, size: 12.5, mono: true, tone: 'purple', italic: true, dim: o.dim });
  }

  /* --- the one-neuron computational graph --- */
  var GY = { x1: 118, w1: 183, x2: 293, w2: 358, b: 440, m1: 150, m2: 326, main: 298 };
  var GX = { m: 350, add: 490, sig: 630, loss: 770, L: 905 };

  /* o.fwd: show forward values. o.bw: how many backward stages are done (0..6).
     o.focus: which node to glow. o.local: show local derivatives. o.r: the numbers. */
  function graph(o) {
    o = o || {};
    var r = o.r || R, bw = o.bw || 0, fw = !!o.fwd, fc = o.focus || '';
    var lbl = function (t) { return fw ? t : ''; };
    var els = [
      leaf('x1', GY.x1, 'x₁ = ' + f(X[0], 1), 'accent'),
      leaf('w1', GY.w1, 'w₁ = ' + f(r.w1, 2), 'purple', { glow: fc === 'w' }),
      leaf('x2', GY.x2, 'x₂ = ' + f(X[1], 1), 'accent'),
      leaf('w2', GY.w2, 'w₂ = ' + f(r.w2, 2), 'purple', { glow: fc === 'w' }),
      leaf('b', GY.b, 'b = ' + f(r.b, 2), 'purple', { glow: fc === 'add' }),
      node('m1', GX.m, GY.m1, '×', 'neutral', { glow: fc === 'mul' }),
      node('m2', GX.m, GY.m2, '×', 'neutral', { glow: fc === 'mul' }),
      node('add', GX.add, GY.main, '+', 'neutral', { glow: fc === 'add' }),
      node('sig', GX.sig, GY.main, 'σ', 'neutral', { glow: fc === 'sig' }),
      node('lossn', GX.loss, GY.main, '−ln', 'neutral', { size: 15, glow: fc === 'loss' }),
      S.box({ key: 'L', x: GX.L, y: GY.main, anchor: 'center', w: 118, h: 56, text: fw ? 'L = ' + f(r.L) : 'L', tone: 'green', mono: true, bold: true, size: 14, glow: fc === 'L' }),
      S.arrow({ key: 'e1', from: 'x1@right', to: 'm1', tone: 'muted', flow: !!o.flow }),
      S.arrow({ key: 'e2', from: 'w1@right', to: 'm1', tone: 'muted', flow: !!o.flow }),
      S.arrow({ key: 'e3', from: 'x2@right', to: 'm2', tone: 'muted', flow: !!o.flow }),
      S.arrow({ key: 'e4', from: 'w2@right', to: 'm2', tone: 'muted', flow: !!o.flow }),
      S.arrow({ key: 'e5', from: 'm1', to: 'add', tone: 'muted', label: lbl(f(r.m1, 2)), flow: !!o.flow, labelDy: -6 }),
      S.arrow({ key: 'e6', from: 'm2', to: 'add', tone: 'muted', label: lbl(f(r.m2, 2)), flow: !!o.flow, labelDy: 8 }),
      S.arrow({ key: 'e7', from: 'b@right', to: 'add', tone: 'muted', flow: !!o.flow }),
      S.arrow({ key: 'e8', from: 'add', to: 'sig', tone: 'muted', label: lbl('z=' + f(r.z, 2)), flow: !!o.flow }),
      S.arrow({ key: 'e9', from: 'sig', to: 'lossn', tone: 'muted', label: lbl('p=' + f(r.p)), flow: !!o.flow }),
      S.arrow({ key: 'e10', from: 'lossn', to: 'L', tone: 'muted', flow: !!o.flow })
    ];
    if (o.local) {
      els.push(local('lc_loss', GX.loss, GY.main - 52, '−1/p'));
      els.push(local('lc_sig', GX.sig, GY.main - 52, 'p(1−p)'));
      els.push(local('lc_add', GX.add + 34, GY.main - 50, '1, 1, 1'));
      els.push(local('lc_m1', GX.m + 62, GY.m1 - 30, 'swap'));
      els.push(local('lc_m2', GX.m + 56, GY.m2 - 38, 'swap'));
    }
    /* gradients, right to left */
    var gy = GY.main + 56;
    if (bw >= 1) els.push(grad('gL', GX.L, gy, '∂L/∂L = 1', { glow: bw === 1 }));
    if (bw >= 2) els.push(grad('gp', GX.loss + 4, gy, '∂L/∂p = ' + f(r.gp), { glow: bw === 2, from: 'gL' }));
    if (bw >= 3) els.push(grad('gz', GX.sig - 4, gy, '∂L/∂z = ' + f(r.gz), { glow: bw === 3, from: 'gp' }));
    if (bw >= 4) {
      els.push(grad('gm1', GX.m + 70, GY.m1 + 44, f(r.gm1), { glow: bw === 4, from: 'gz' }));
      els.push(grad('gm2', GX.m + 70, GY.m2 + 50, f(r.gm2), { glow: bw === 4, from: 'gz' }));
      els.push(grad('gb', 128, GY.b, f(r.gb), { glow: bw === 4, from: 'gz', anchor: 'right' }));
    }
    if (bw >= 4) els.push(S.text({ key: 'ghdr', x: 80, y: 92, anchor: 'center', text: '∂L/∂(leaf)', size: 12, bold: true, tone: 'orange' }));
    if (bw >= 5) {
      els.push(grad('gw1', 128, GY.w1, f(r.gw1), { glow: bw === 5, from: 'gm1', anchor: 'right' }));
      els.push(grad('gw2', 128, GY.w2, f(r.gw2), { glow: bw === 5, from: 'gm2', anchor: 'right' }));
    }
    if (bw >= 6) {
      els.push(grad('gx1', 128, GY.x1, f(r.gx1, 4), { glow: bw === 6, from: 'gm1', anchor: 'right', tone: 'accent' }));
      els.push(grad('gx2', 128, GY.x2, f(r.gx2, 4), { glow: bw === 6, from: 'gm2', anchor: 'right', tone: 'accent' }));
    }
    if (bw >= 1 && o.back !== false) {
      els.push(S.arrow({ key: 'back', points: [[GX.L + 50, 76], [170, 76]], tone: 'orange', width: 2.5, flow: true, allowOverlap: true }));
    }
    return els;
  }

  /* --- the two-layer graph for "going deeper" --- */
  var DY = 300, DX = { lay1: 135, relu: 300, m3: 430, add2: 560, sig: 690, loss: 810, L: 917 };
  function deep(o) {
    o = o || {};
    var bw = o.bw || 0, fc = o.focus || '';
    var els = [
      S.box({ key: 'lay1', x: DX.lay1, y: DY, anchor: 'center', w: 190, h: 96, tone: 'purple', mono: true, size: 13,
        text: 'w₁x₁ + w₂x₂ + b\nz₁ = ' + f(D.z1, 2), label: 'layer 1 (our neuron)', glow: fc === 'lay1' }),
      node('relu', DX.relu, DY, 'ReLU', 'neutral', { w: 74, h: 50, size: 13, square: true, glow: fc === 'relu' }),
      node('m3', DX.m3, DY, '×', 'neutral', { glow: fc === 'm3' }),
      node('add2', DX.add2, DY, '+', 'neutral', { glow: fc === 'add2' }),
      node('sig', DX.sig, DY, 'σ', 'neutral'),
      node('lossn', DX.loss, DY, '−ln', 'neutral', { size: 15 }),
      S.box({ key: 'L', x: DX.L, y: DY, anchor: 'center', w: 112, h: 56, text: 'L = ' + f(D.L), tone: 'green', mono: true, bold: true, size: 14 }),
      S.box({ key: 'v', x: DX.m3, y: 150, anchor: 'center', w: 92, h: 40, text: 'v = ' + f(V, 1), tone: 'purple', mono: true, bold: true, size: 14, glow: fc === 'v' }),
      S.box({ key: 'c', x: DX.add2, y: 150, anchor: 'center', w: 92, h: 40, text: 'c = ' + f(Cb, 1), tone: 'purple', mono: true, bold: true, size: 14 }),
      S.arrow({ key: 'd1', from: 'lay1', to: 'relu', tone: 'muted', label: 'z₁' }),
      S.arrow({ key: 'd2', from: 'relu', to: 'm3', tone: 'muted', label: 'h=' + f(D.h, 1) }),
      S.arrow({ key: 'd3', from: 'v@bottom', to: 'm3@top', tone: 'muted' }),
      S.arrow({ key: 'd4', from: 'm3', to: 'add2', tone: 'muted', label: f(D.m3, 1) }),
      S.arrow({ key: 'd5', from: 'c@bottom', to: 'add2@top', tone: 'muted' }),
      S.arrow({ key: 'd6', from: 'add2', to: 'sig', tone: 'muted', label: 'z₂' }),
      S.arrow({ key: 'd7', from: 'sig', to: 'lossn', tone: 'muted', label: 'p=' + f(D.p) }),
      S.arrow({ key: 'd8', from: 'lossn', to: 'L', tone: 'muted' })
    ];
    var gy = DY + 58;
    if (bw >= 1) els.push(grad('gz2', DX.sig - 64, gy, '∂L/∂z₂ = ' + f(D.gz2, 4), { glow: bw === 1 }));
    if (bw >= 2) {
      els.push(grad('gv', DX.m3, 100, '∂L/∂v = ' + f(D.gv, 4), { glow: bw === 2, from: 'gz2' }));
      els.push(grad('gc', DX.add2 + 70, 100, '∂L/∂c = ' + f(D.gc, 4), { glow: bw === 2, from: 'gz2' }));
    }
    if (bw >= 3) els.push(grad('gh', DX.m3 - 64, gy + 40, '∂L/∂h = ' + f(D.gh, 4), { glow: bw === 3, from: 'gz2' }));
    if (bw >= 4) els.push(grad('gz1', DX.relu - 70, gy + 80, '∂L/∂z₁ = ' + f(D.gz1, 4), { glow: bw === 4, from: 'gh' }));
    if (bw >= 1) els.push(S.arrow({ key: 'back', points: [[DX.L + 46, 70], [80, 70]], tone: 'orange', width: 2.5, flow: true, allowOverlap: true }));
    return els;
  }

  /* ------------------------------------------------------------------ */
  LV.create({
    glossary: {
      'backpropagation': 'The algorithm that computes the gradient of the loss with respect to every parameter, by applying the chain rule backwards from the loss, one operation at a time.',
      'gradient': 'The list of slopes of the loss with respect to every parameter (lesson 05). Gradient descent steps against it.',
      'derivative': 'How much an output changes per tiny unit change of an input — an exchange rate between two quantities.',
      'chain rule': 'If a affects b and b affects c, then (rate of c per a) = (rate of c per b) × (rate of b per a). Exchange rates along a chain multiply.',
      'computational graph': 'A model written as a network of tiny operations (×, +, σ, …). Values flow forward through it; gradients flow backward.',
      'local derivative': 'The derivative of one node\'s output with respect to one of its own inputs — something each tiny operation knows by itself.',
      'upstream gradient': 'The gradient arriving at a node from the loss side: ∂L/∂(this node\'s output).',
      'forward pass': 'Running the model from inputs to loss, computing (and remembering) every intermediate value.',
      'backward pass': 'Walking the graph from the loss back to the inputs, multiplying local derivatives to get every gradient.',
      'ReLU': 'max(0, z). Passes positive values through unchanged and turns negatives into 0. Its derivative is 1 for z > 0 and 0 for z < 0.',
      'vanishing gradient': 'When a gradient is multiplied by many small numbers on its way back through many layers, it shrinks towards zero and the early layers stop learning.',
      'autograd': 'Automatic differentiation: PyTorch records the graph during the forward pass and runs backpropagation for you when you call .backward().',
      'activation memory': 'The intermediate values saved during the forward pass so the backward pass can use them. Usually the biggest memory cost in training.'
    },

    steps: [
      /* ============ chapter 1: the blame question ============ */
      {
        chapter: 'The blame question',
        title: 'Where did the gradient come from?',
        text: '<p>In <b>lesson 05</b> our neuron predicted <code>p = ' + f(R.p) + '</code> for a target of 1, giving a loss of <code>' + f(R.L, 4) + '</code>. ' +
          'Gradient descent then needed the <span class="term">gradient</span>:</p>' +
          '<div class="formula">∇L = [∂L/∂w₁, ∂L/∂w₂, ∂L/∂b] = [' + f(R.gw1) + ', ' + f(R.gw2) + ', ' + f(R.gb) + ']</div>' +
          '<p>We took those numbers from a shortcut formula, <code>p − y</code>, and promised to explain it. This lesson keeps that promise.</p>' +
          '<p>The question behind it: when the prediction is wrong, <b>how much is each weight to blame?</b> The gradient is exactly that blame, as a number per parameter.</p>',
        scene: function () {
          return [title('Each parameter gets a share of the blame'),
            S.box({ key: 'neu', x: 80, y: 170, w: 300, h: 150, tone: 'purple', mono: true, size: 15, label: 'the neuron from lessons 03–05',
              text: 'z = w₁x₁ + w₂x₂ + b = ' + f(R.z, 1) + '\np = σ(z) = ' + f(R.p) + '\nL = −ln(p) = ' + f(R.L) }),
            S.vector({ key: 'gvec', x: 600, y: 170, values: [R.gw1, R.gw2, R.gb], vertical: true, cell: 110, cellH: 50, digits: 3, tone: 'orange',
              labels: ['∂L/∂w₁', '∂L/∂w₂', '∂L/∂b'], label: 'the gradient (lesson 05)', showShape: '(3,)' }),
            S.arrow({ key: 'q', from: 'neu', to: 'gvec', tone: 'orange', dashed: true, label: 'how?', width: 2.5 }),
            caption('Backpropagation is the method for getting from the left to the right — for any model, of any size.', 470)
          ];
        }
      },
      {
        chapter: 'The blame question',
        title: 'The brute-force way: nudge every weight',
        text: '<p>Lesson 05 showed one way to get a slope: nudge a weight a tiny bit, rerun the model, and see how much the loss changed.</p>' +
          '<p>That works, but it costs <b>one extra forward pass per parameter</b>. For our 3 parameters that is 4 passes in total — fine.</p>' +
          '<p>For a model with 7 billion parameters it is 7 billion forward passes <i>for a single training step</i>. Training would never finish.</p>' +
          '<div class="note scale">GPT-3 has 175 billion parameters. Even at a full forward pass per millisecond, nudging each one once would take about 5½ years — per step.</div>',
        scene: function () {
          return [title('Nudging costs one forward pass per parameter'),
            S.box({ key: 'neu', x: 80, y: 150, w: 260, h: 110, tone: 'purple', mono: true, size: 14, label: 'our neuron', text: '3 parameters\n→ 1 + 3 = 4 forward passes' }),
            S.box({ key: 'big', x: 80, y: 320, w: 260, h: 110, tone: 'red', mono: true, size: 14, label: 'a 7B-parameter LLM', text: '7,000,000,000 parameters\n→ 7 billion forward passes\n   per training step' }),
            S.bars({ key: 'cost', x: 430, y: 140, w: 480, h: 280, values: [4, 1, 2], labels: ['nudging (ours)', '1 forward', 'backprop'], max: 4.5, tone: 'muted', hl: 2, hlTone: 'green', digits: 0, label: 'cost of one gradient, in forward passes' })
          ];
        }
      },
      {
        chapter: 'The blame question',
        title: 'Backprop: every gradient in one backward sweep',
        text: '<p><span class="term">Backpropagation</span> gets <b>every</b> gradient at once, for roughly the cost of two forward passes — whether the model has 3 parameters or 3 hundred billion.</p>' +
          '<p>It has two halves:</p>' +
          '<ul><li>The <span class="term">forward pass</span> (<span class="c-accent">left → right</span>): compute the prediction and loss, and remember every intermediate value.</li>' +
          '<li>The <span class="term">backward pass</span> (<span class="c-orange">right → left</span>): starting at the loss, hand blame back through each operation until every parameter has its share.</li></ul>' +
          '<p>The only maths it needs is one rule from calculus: the chain rule. That is the next chapter.</p>',
        scene: function () {
          var st = ['input', 'layer 1', 'layer 2', 'output', 'loss'], els = [title('Forward to the loss, then backward to every weight')], i;
          for (i = 0; i < st.length; i++) els.push(S.box({ key: 'st' + i, x: 70 + i * 185, y: 250, w: 125, h: 64, text: st[i], tone: i === 4 ? 'green' : (i === 0 ? 'accent' : 'purple'), bold: true, size: 15 }));
          for (i = 0; i < st.length - 1; i++) els.push(S.arrow({ key: 'sa' + i, from: 'st' + i, to: 'st' + (i + 1), tone: 'muted' }));
          els.push(S.arrow({ key: 'fw', points: [[100, 200], [880, 200]], tone: 'accent', width: 3, flow: true, label: 'forward pass: values', labelDy: -14 }));
          els.push(S.arrow({ key: 'bk', points: [[880, 370], [100, 370]], tone: 'orange', width: 3, flow: true, label: 'backward pass: gradients', labelDy: 18 }));
          els.push(caption('Same graph, walked twice: once for values, once for blame.', 460));
          return els;
        }
      },

      /* ============ chapter 2: the chain rule ============ */
      {
        chapter: 'Chain rule',
        title: 'A derivative is an exchange rate',
        text: '<p>A <span class="term">derivative</span> answers: "if this goes up a little, how much does that move?" Think of it as an <b>exchange rate</b> between two quantities.</p>' +
          '<p>From lesson 05: <code>∂L/∂z = ' + f(R.gz, 3) + '</code>. So if z rises by 0.01, the loss changes by about <code>0.01 × (' + f(R.gz, 3) + ') = ' + f(0.01 * R.gz, 5) + '</code>.</p>' +
          '<p>Negative rate: z up, loss down. That is why lesson 05 pushed z up.</p>',
        scene: function () {
          return [title('∂L/∂z = ' + f(R.gz, 3) + ':  z up 0.01  →  L down 0.00475'),
            S.box({ key: 'ga', x: 150, y: 230, w: 160, h: 80, text: 'z', tone: 'purple', mono: true, bold: true, size: 22, sub: '+0.01' }),
            S.box({ key: 'gc', x: 690, y: 230, w: 160, h: 80, text: 'L', tone: 'green', mono: true, bold: true, size: 22, sub: f(0.01 * R.gz, 5) }),
            S.arrow({ key: 'ga1', from: 'ga', to: 'gc', tone: 'orange', width: 3, label: 'rate × ' + f(R.gz, 3) }),
            caption('Every derivative in this lesson is one of these: "per unit of this, you get that much of that".', 430)
          ];
        }
      },
      {
        chapter: 'Chain rule',
        title: 'Rates along a chain multiply',
        text: '<p>Now a chain. Suppose <code>b = 3a</code> and <code>c = 2b</code>. Nudge a by 0.01:</p>' +
          '<ul><li>b moves 3 × 0.01 = 0.03 (rate 3)</li><li>c moves 2 × 0.03 = 0.06 (rate 2)</li></ul>' +
          '<p>So c moves 6 times as much as a: the total rate is <b>3 × 2 = 6</b>. You never had to look at a and c together — each link only needed to know its own rate.</p>' +
          '<div class="note analogy">Gears: if gear A turns gear B 3 times per turn, and B turns C 2 times per turn, then C turns 6 times for every turn of A. Each gear only knows its neighbour; the totals multiply.</div>',
        scene: function () {
          return [title('∂c/∂a = ∂c/∂b × ∂b/∂a = 2 × 3 = 6'),
            S.box({ key: 'ga', x: 80, y: 230, w: 160, h: 80, text: 'a', tone: 'accent', mono: true, bold: true, size: 22, sub: '+0.01' }),
            S.box({ key: 'gb', x: 420, y: 230, w: 160, h: 80, text: 'b = 3a', tone: 'purple', mono: true, bold: true, size: 20, sub: '+0.03' }),
            S.box({ key: 'gc', x: 760, y: 230, w: 160, h: 80, text: 'c = 2b', tone: 'green', mono: true, bold: true, size: 20, sub: '+0.06' }),
            S.arrow({ key: 'ga1', from: 'ga', to: 'gb', tone: 'orange', width: 3, label: 'rate × 3' }),
            S.arrow({ key: 'ga2', from: 'gb', to: 'gc', tone: 'orange', width: 3, label: 'rate × 2' }),
            S.arrow({ key: 'gtot', points: [[160, 345], [160, 410], [840, 410], [840, 345]], tone: 'orange', dashed: true, label: 'total rate × 6', labelDy: 16 })
          ];
        }
      },
      {
        chapter: 'Chain rule',
        title: 'The chain rule, for our neuron',
        text: '<p>That is the <span class="term">chain rule</span>: along a chain, derivatives multiply.</p>' +
          '<p>Our neuron is a chain too: <code>w₁ → z → p → L</code>. So the blame for w₁ is</p>' +
          '<div class="formula">∂L/∂w₁ = ∂L/∂p × ∂p/∂z × ∂z/∂w₁</div>' +
          '<p>Each factor is a <span class="term">local derivative</span> — the rate across one single step, which that step can work out on its own without knowing anything about the rest of the model.</p>' +
          '<p>Backprop is just this multiplication, organised cleverly.</p>',
        scene: function () {
          return [title('∂L/∂w₁ = ∂L/∂p × ∂p/∂z × ∂z/∂w₁'),
            S.box({ key: 'ga', x: 60, y: 230, w: 140, h: 80, text: 'w₁', tone: 'purple', mono: true, bold: true, size: 22 }),
            S.box({ key: 'gb', x: 310, y: 230, w: 140, h: 80, text: 'z', tone: 'purple', mono: true, bold: true, size: 22 }),
            S.box({ key: 'gp2', x: 560, y: 230, w: 140, h: 80, text: 'p', tone: 'green', mono: true, bold: true, size: 22 }),
            S.box({ key: 'gc', x: 810, y: 230, w: 140, h: 80, text: 'L', tone: 'green', mono: true, bold: true, size: 22 }),
            S.arrow({ key: 'ga1', from: 'ga', to: 'gb', tone: 'orange', width: 3, label: '∂z/∂w₁' }),
            S.arrow({ key: 'ga2', from: 'gb', to: 'gp2', tone: 'orange', width: 3, label: '∂p/∂z' }),
            S.arrow({ key: 'ga3', from: 'gp2', to: 'gc', tone: 'orange', width: 3, label: '∂L/∂p' }),
            caption('Three links, three local rates, multiplied together.', 420)
          ];
        }
      },
      {
        chapter: 'Chain rule',
        title: 'Why go backwards?',
        text: '<p>Write out the chains for all three parameters:</p>' +
          '<div class="formula">∂L/∂w₁ = <span class="c-orange">∂L/∂p · ∂p/∂z</span> · ∂z/∂w₁<br>∂L/∂w₂ = <span class="c-orange">∂L/∂p · ∂p/∂z</span> · ∂z/∂w₂<br>∂L/∂b  = <span class="c-orange">∂L/∂p · ∂p/∂z</span> · ∂z/∂b</div>' +
          '<p>The orange part is <b>the same</b> in all three. It is the stretch of chain nearest the loss, and every parameter has to pass through it.</p>' +
          '<p>So start at the loss and work backwards: compute the shared part <b>once</b> (it is ∂L/∂z), then hand it to each parameter, which multiplies in just its own last link.</p>' +
          '<div class="note key">In a deep network almost all of the chain is shared. Going backwards and reusing each partial result is what turns billions of separate calculations into one sweep.</div>',
        scene: function () {
          var rows = ['w₁', 'w₂', 'b'], els = [title('The part near the loss is shared — compute it once')], i;
          for (i = 0; i < 3; i++) {
            els.push(S.box({ key: 'cr' + i, x: 80, y: 150 + i * 100, w: 120, h: 60, text: rows[i], tone: 'purple', mono: true, bold: true, size: 18 }));
            els.push(S.arrow({ key: 'cra' + i, from: 'cr' + i + '@right', to: 'shared@left', tone: 'muted', label: '∂z/∂' + rows[i] }));
          }
          els.push(S.box({ key: 'shared', x: 450, y: 220, w: 220, h: 100, tone: 'orange', mono: true, bold: true, size: 15, text: '∂L/∂p · ∂p/∂z\n= ∂L/∂z', label: 'shared by all three', glow: true }));
          els.push(S.box({ key: 'gc', x: 800, y: 240, w: 120, h: 60, text: 'L', tone: 'green', mono: true, bold: true, size: 20 }));
          els.push(S.arrow({ key: 'sha', from: 'shared', to: 'gc', tone: 'muted' }));
          return els;
        }
      },

      /* ============ chapter 3: computational graph ============ */
      {
        chapter: 'The graph',
        title: 'The neuron as a graph of tiny operations',
        text: '<p>To run the chain rule mechanically, break the neuron into its smallest pieces. This is a <span class="term">computational graph</span>:</p>' +
          '<ul><li>two <b>×</b> nodes: w₁·x₁ and w₂·x₂</li><li>one <b>+</b> node: adds them and b, giving z</li><li>a <b>σ</b> node: the sigmoid, giving p</li><li>a <b>−ln</b> node: the cross-entropy loss for y = 1</li></ul>' +
          '<p>Same neuron as lessons 03–05, just drawn so every arrow is one link of the chain.</p>' +
          '<div class="note">Inputs <span class="c-accent">x</span> are blue and parameters <span class="c-purple">w, b</span> purple. Both are just leaves of the graph; the only difference is that we will update the purple ones.</div>',
        scene: function () {
          return [title('A computational graph: one node per operation')].concat(graph({}));
        }
      },
      {
        chapter: 'The graph',
        title: 'Forward pass: values flow left to right',
        text: '<p>Run it forward. Each node takes its inputs and passes one value on:</p>' +
          '<div class="formula">w₁·x₁ = 0.5 × 1.0 = ' + f(R.m1, 2) + '<br>w₂·x₂ = −0.25 × 2.0 = ' + f(R.m2, 2) + '<br>z = 0.5 + (−0.5) + 0.1 = ' + f(R.z, 2) + '<br>p = σ(0.1) = ' + f(R.p, 4) + '<br>L = −ln(' + f(R.p, 4) + ') = ' + f(R.L, 4) + '</div>' +
          '<p>Exactly the numbers from lesson 05. The important extra: the graph <b>keeps</b> every one of these intermediate values. The backward pass is about to need them.</p>',
        scene: function () {
          return [title('Forward pass: L = ' + f(R.L, 4), 'accent')].concat(graph({ fwd: true, flow: true }));
        }
      },
      {
        chapter: 'The graph',
        title: 'Each node knows its own local derivative',
        text: '<p>Every operation knows how its output responds to each of its inputs — its <span class="term">local derivative</span>. There are only four kinds here:</p>' +
          '<ul><li><b>−ln p</b>: ∂/∂p = <code>−1/p</code></li>' +
          '<li><b>σ(z)</b>: ∂/∂z = <code>σ(z)·(1 − σ(z)) = p(1 − p)</code></li>' +
          '<li><b>a + b + c</b>: ∂/∂(each input) = <code>1</code></li>' +
          '<li><b>a × b</b>: ∂/∂a = <code>b</code> and ∂/∂b = <code>a</code> — the <i>other</i> input ("swap")</li></ul>' +
          '<p>Each of these uses only values the node saw during the forward pass. That is why they were kept.</p>' +
          '<div class="note">You do not need to derive these yourself. Every deep-learning library has the local derivative of every operation built in, and backprop just multiplies them.</div>',
        scene: function () {
          return [title('Local derivatives, written above each node')].concat(graph({ fwd: true, local: true }));
        }
      },

      /* ============ chapter 4: backward pass ============ */
      {
        chapter: 'Backward pass',
        title: 'Start at the end: ∂L/∂L = 1',
        text: '<p>The backward pass starts at the loss. How much does L change per unit change of L? Trivially, <b>1</b>.</p>' +
          '<p>This 1 is the seed. From here, each step multiplies the gradient arriving from the right — the <span class="term">upstream gradient</span> — by the node\'s local derivative, and passes the result left.</p>' +
          '<div class="formula">gradient going left = upstream gradient × local derivative</div>' +
          '<p>That one rule, applied node by node, is the whole algorithm.</p>',
        scene: function () {
          return [title('Seed the backward pass with 1', 'orange')].concat(graph({ fwd: true, local: true, bw: 1, focus: 'L' }), [
            work('∂L/∂L = 1')
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Through the loss node: ∂L/∂p',
        text: '<p>The −ln node\'s local derivative is <code>−1/p</code>, and p = ' + f(R.p, 4) + ' was saved in the forward pass:</p>' +
          '<div class="formula">∂L/∂p = 1 × (−1 / ' + f(R.p, 4) + ') = ' + f(R.gp, 4) + '</div>' +
          '<p>Read it as: "if p went up by 0.01, the loss would drop by about 0.019". Raising p is good, which makes sense — the target is 1.</p>',
        scene: function () {
          return [title('∂L/∂p = −1/p = ' + f(R.gp, 4))].concat(graph({ fwd: true, local: true, bw: 2, focus: 'loss' }), [
            work('∂L/∂p = 1 × (−1/' + f(R.p, 4) + ') = ' + f(R.gp, 4))
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Through the sigmoid: ∂L/∂z',
        text: '<p>The σ node\'s local derivative is <code>p(1 − p) = ' + f(R.p, 4) + ' × ' + f(1 - R.p, 4) + ' = ' + f(R.lsig, 4) + '</code>.</p>' +
          '<p>Multiply by the upstream gradient:</p>' +
          '<div class="formula">∂L/∂z = ' + f(R.gp, 4) + ' × ' + f(R.lsig, 4) + ' = ' + f(R.gz, 4) + '</div>' +
          '<p>And that is <b>p − y = ' + f(R.p, 4) + ' − 1 = ' + f(R.p - 1, 4) + '</b> — the shortcut lesson 05 used. Next step shows it is no coincidence.</p>',
        scene: function () {
          return [title('∂L/∂z = ' + f(R.gp, 3) + ' × ' + f(R.lsig, 3) + ' = ' + f(R.gz, 4))].concat(graph({ fwd: true, local: true, bw: 3, focus: 'sig' }), [
            work('∂L/∂z = ' + f(R.gp, 4) + ' × ' + f(R.lsig, 4) + ' = ' + f(R.gz, 4) + '   ( = p − y )')
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Why it always comes out as p − y',
        text: '<p>Multiply the two local derivatives as symbols instead of numbers:</p>' +
          '<div class="formula">∂L/∂z = (−1/p) × p(1 − p) = −(1 − p) = p − 1 = p − y</div>' +
          '<p>The p cancels. The sigmoid\'s derivative and the log\'s derivative undo each other\'s awkwardness, leaving the simplest possible answer: <b>prediction minus target</b>.</p>' +
          '<p>The same cancellation happens for softmax + cross-entropy over many classes: the gradient on each logit is <code>p − (1 if correct else 0)</code>. This is a big reason those pairs are used together everywhere, including the output layer of every LLM.</p>',
        deeper: '<p>For y = 0 the loss is −ln(1 − p), with local derivative 1/(1 − p). Times p(1 − p) gives p = p − 0. So <code>p − y</code> holds for both targets.</p>',
        scene: function () {
          return [title('(−1/p) · p(1 − p) = p − y')].concat(graph({ fwd: true, local: true, bw: 3, focus: 'sig' }), [
            work('(−1/p) × p(1 − p)  =  p − 1  =  ' + f(R.p, 4) + ' − 1  =  ' + f(R.gz, 4), { tone: 'green' })
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Through the + node: copy to every input',
        text: '<p>The + node\'s local derivative is 1 for each input: if any one input goes up by 0.01, z goes up by 0.01.</p>' +
          '<p>So the + node simply <b>copies</b> the upstream gradient to all three inputs:</p>' +
          '<div class="formula">∂L/∂(w₁x₁) = ∂L/∂(w₂x₂) = ∂L/∂b = ' + f(R.gz, 3) + ' × 1 = ' + f(R.gz, 3) + '</div>' +
          '<p>And b is a leaf, so <span class="c-orange">∂L/∂b = ' + f(R.gb, 3) + '</span> is finished: the first parameter has its blame.</p>',
        scene: function () {
          return [title('Addition hands the same gradient to every input')].concat(graph({ fwd: true, local: true, bw: 4, focus: 'add' }), [
            work('× 1 to each input  →  ' + f(R.gz, 3) + ', ' + f(R.gz, 3) + ', ' + f(R.gz, 3) + '      ∂L/∂b = ' + f(R.gb, 3))
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Through the × nodes: swap in the other input',
        text: '<p>For <code>w₁ × x₁</code>, the local derivative with respect to w₁ is the <i>other</i> input, x₁. So:</p>' +
          '<div class="formula">∂L/∂w₁ = ' + f(R.gm1, 3) + ' × x₁ (1.0) = ' + f(R.gw1, 3) + '<br>∂L/∂w₂ = ' + f(R.gm2, 3) + ' × x₂ (2.0) = ' + f(R.gw2, 3) + '</div>' +
          '<p>Every parameter now has its gradient: <span class="c-orange">[' + f(R.gw1) + ', ' + f(R.gw2) + ', ' + f(R.gb) + ']</span>.</p>' +
          '<div class="note warn">This is why w₂ gets twice the blame of w₁: not because of w₂ itself, but because the input it multiplies is twice as large. A weight attached to a big input has a big effect on the output, so it gets a big share of the blame.</div>',
        scene: function () {
          return [title('∂L/∂w = upstream × input', 'orange')].concat(graph({ fwd: true, local: true, bw: 5, focus: 'mul' }), [
            work('∂L/∂w₁ = ' + f(R.gm1, 3) + ' × 1.0 = ' + f(R.gw1, 3) + '      ∂L/∂w₂ = ' + f(R.gm2, 3) + ' × 2.0 = ' + f(R.gw2, 3))
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Inputs get gradients too',
        text: '<p>The × nodes can also send blame to the <span class="c-accent">inputs</span>, by swapping the other way:</p>' +
          '<div class="formula">∂L/∂x₁ = ' + f(R.gm1, 3) + ' × w₁ (0.5) = ' + f(R.gx1, 4) + '<br>∂L/∂x₂ = ' + f(R.gm2, 3) + ' × w₂ (−0.25) = ' + f(R.gx2, 4) + '</div>' +
          '<p>Our x is raw data, so nobody uses these. But in a deeper network, "x" is the output of the <b>previous layer</b> — and this is the gradient that keeps flowing backwards into it. That is how backprop reaches every layer, all the way down.</p>',
        scene: function () {
          return [title('∂L/∂x is what flows into the layer before')].concat(graph({ fwd: true, local: true, bw: 6 }), [
            work('∂L/∂x₁ = ' + f(R.gm1, 3) + ' × 0.5 = ' + f(R.gx1, 4) + '      ∂L/∂x₂ = ' + f(R.gm2, 3) + ' × −0.25 = ' + f(R.gx2, 4), { tone: 'accent' })
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Check it: the same as nudging',
        text: '<p>Always worth checking. Nudge w₂ by 0.001 and rerun the forward pass:</p>' +
          '<div class="formula">(L(w₂ + 0.001) − L(w₂)) / 0.001 = ' + f(NUM_W2, 4) + '</div>' +
          '<p>Backprop said <code>' + f(R.gw2, 4) + '</code>. They agree (the tiny difference is because 0.001 is not infinitely small).</p>' +
          '<p>This comparison is called <b>gradient checking</b>, and it is how people test hand-written backward passes. The difference in cost is the point: nudging needed a separate forward pass for w₂ alone; backprop got all five gradients (three parameters, two inputs) in one sweep.</p>',
        code: 'def L(w2):\n    p = 1 / (1 + np.exp(-(0.5*1.0 + w2*2.0 + 0.1)))\n    return -np.log(p)\n(L(-0.249) - L(-0.25)) / 0.001     # -0.9495  vs backprop -0.9500',
        codeTitle: 'gradient checking',
        scene: function () {
          return [title('Backprop ' + f(R.gw2, 4) + '  vs  nudging ' + f(NUM_W2, 4), 'green')].concat(graph({ fwd: true, bw: 5, back: false }), [
            work('backprop: ∂L/∂w₂ = ' + f(R.gw2, 4) + '     nudge 0.001: ' + f(NUM_W2, 4) + '   ✓', { tone: 'green' })
          ]);
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Two patterns to remember',
        text: '<p>Almost every network is built from additions and multiplications (that is what a matrix multiply is). Two patterns cover them:</p>' +
          '<ul><li><b>+ is a distributor</b>: it copies the upstream gradient unchanged to every input. Everything that was added together shares the blame equally.</li>' +
          '<li><b>× is a swapper</b>: each input gets the upstream gradient times the <i>other</i> input.</li></ul>' +
          '<p>Plus one rule for everything else (σ, ReLU, −ln, softmax…): multiply by the local derivative.</p>' +
          '<div class="note warn">A common mix-up: the gradient on a weight depends on the <b>input</b> it multiplies, and the gradient on an input depends on the <b>weight</b>. If an input is 0, its weight gets 0 gradient from that example and does not change at all.</div>',
        scene: function () {
          return [title('+ distributes · × swaps'),
            S.box({ key: 'pa', x: 110, y: 160, w: 340, h: 220, tone: 'neutral', mono: true, size: 15, label: 'addition  z = a + b',
              text: 'forward:   a, b → a + b\n\nbackward:  g → g to a\n                g to b\n\n(same gradient to each)' }),
            S.box({ key: 'pm', x: 550, y: 160, w: 340, h: 220, tone: 'neutral', mono: true, size: 15, label: 'multiplication  z = a × b',
              text: 'forward:   a, b → a · b\n\nbackward:  g → g · b to a\n                g · a to b\n\n(swap in the other input)' }),
            caption('g is the upstream gradient arriving from the loss side.', 430)
          ];
        }
      },
      {
        chapter: 'Backward pass',
        title: 'Try it: change w₂, watch the blame move',
        text: '<p>Drag the slider to change w₂. The whole graph is recomputed: forward pass first, then the backward pass, node by node.</p>' +
          '<p>Things to notice:</p>' +
          '<ul><li>Make w₂ large and p approaches 1: every gradient shrinks towards 0. A correct, confident model has little to fix.</li>' +
          '<li>Make w₂ very negative and p approaches 0: ∂L/∂z approaches −1, its largest size. The more wrong, the more blame.</li>' +
          '<li>∂L/∂w₂ is always exactly twice ∂L/∂w₁, because x₂ = 2 × x₁.</li></ul>',
        scene: function (S, ctx) {
          var w2 = ctx.state.w2 == null ? -0.25 : ctx.state.w2;
          var r = run(0.5, w2, 0.1);
          return [title('w₂ = ' + f(w2, 2) + '  →  p = ' + f(r.p) + ',  ∂L/∂z = ' + f(r.gz))].concat(graph({ fwd: true, bw: 5, r: r, back: false }), [
            S.html({ key: 'ui', x: 560, y: 470, w: 380, h: 80,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">w₂ = <span id="wv">−0.25</span></div>' +
                '<input id="ws" type="range" min="-3" max="3" step="0.05" value="-0.25" style="width:100%">' +
                '<div style="font-size:11.5px;color:var(--muted);margin-top:3px">−3 = confidently wrong · +3 = confidently right</div>' })
          ]);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#ws'), out = el.querySelector('#wv');
          if (!s) return;
          var v = ctx.state.w2 == null ? -0.25 : ctx.state.w2;
          s.value = String(v); out.textContent = f(v, 2);
          function onInput() { ctx.state.w2 = Math.round(parseFloat(s.value) * 100) / 100; out.textContent = f(ctx.state.w2, 2); ctx.refresh(); }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },

      /* ============ chapter 5: going deeper ============ */
      {
        chapter: 'Going deeper',
        title: 'Add a second layer',
        text: '<p>Real networks have many layers. Put one more neuron after ours:</p>' +
          '<div class="formula">h = ReLU(z₁)      z₂ = v·h + c      p = σ(z₂)      L = −ln p</div>' +
          '<p>Layer 1 is our neuron exactly, so <code>z₁ = 0.1</code>. <span class="term">ReLU</span> (lesson 04) keeps it: <code>h = 0.1</code>. ' +
          'The new neuron has its own parameters <span class="c-purple">v = 2.0</span> and <span class="c-purple">c = 0.0</span> (made-up values for this chapter).</p>' +
          '<div class="formula">z₂ = 2.0 × 0.1 + 0 = ' + f(D.z2, 1) + '    p = σ(0.2) = ' + f(D.p, 4) + '    L = ' + f(D.L, 4) + '</div>' +
          '<p>Now five parameters share the blame: w₁, w₂, b in layer 1 and v, c in layer 2.</p>',
        scene: function () {
          return [title('Two layers: L = ' + f(D.L, 4), 'accent')].concat(deep({}), [
            caption('Layer 1 is shrunk into one box; inside it is exactly the graph from the last chapter.', 470)
          ]);
        }
      },
      {
        chapter: 'Going deeper',
        title: 'The output layer: p − y again',
        text: '<p>The end of the graph is the same σ + −ln pair, so the shortcut applies:</p>' +
          '<div class="formula">∂L/∂z₂ = p − y = ' + f(D.p, 4) + ' − 1 = ' + f(D.gz2, 4) + '</div>' +
          '<p>The + node copies it to c, and the × node swaps in h for v:</p>' +
          '<div class="formula">∂L/∂c = ' + f(D.gc, 4) + '      ∂L/∂v = ' + f(D.gz2, 4) + ' × h (0.1) = ' + f(D.gv, 4) + '</div>' +
          '<p>v gets little blame because the value it multiplied, h = 0.1, was small.</p>',
        scene: function () {
          return [title('Output layer: ∂L/∂v = ' + f(D.gv, 4) + ',  ∂L/∂c = ' + f(D.gc, 4))].concat(deep({ bw: 2, focus: 'v' }), [
            work('∂L/∂z₂ = p − y = ' + f(D.gz2, 4) + '     ∂L/∂v = ' + f(D.gz2, 4) + ' × 0.1 = ' + f(D.gv, 4), { y: 480 })
          ]);
        }
      },
      {
        chapter: 'Going deeper',
        title: 'Blame for a hidden value: ∂L/∂h',
        text: '<p>Here is what makes it <i>back</i>propagation. The same × node also swaps the other way, sending blame to h, the output of layer 1:</p>' +
          '<div class="formula">∂L/∂h = ' + f(D.gz2, 4) + ' × v (2.0) = ' + f(D.gh, 4) + '</div>' +
          '<p>h is not a parameter, so we never update it directly. But this number says how much layer 1\'s output was to blame — and layer 1 can now work out its own weights\' share from it.</p>',
        scene: function () {
          return [title('∂L/∂h = ' + f(D.gz2, 4) + ' × 2.0 = ' + f(D.gh, 4))].concat(deep({ bw: 3, focus: 'm3' }), [
            work('∂L/∂h = ∂L/∂z₂ × v = ' + f(D.gz2, 4) + ' × 2.0 = ' + f(D.gh, 4), { y: 480 })
          ]);
        }
      },
      {
        chapter: 'Going deeper',
        title: 'Through ReLU: an open gate',
        text: '<p>ReLU\'s local derivative is simple: <b>1</b> if its input was positive, <b>0</b> if it was negative.</p>' +
          '<p>In the forward pass z₁ = 0.1 > 0, so the gate is open and the gradient passes through unchanged:</p>' +
          '<div class="formula">∂L/∂z₁ = ' + f(D.gh, 4) + ' × 1 = ' + f(D.gz1, 4) + '</div>' +
          '<div class="note warn">If z₁ had been negative, ReLU would have output 0 <i>and</i> passed back a gradient of 0, so w₁, w₂ and b would learn nothing from this example. A neuron whose z is negative for <b>every</b> input never learns again — a "dead ReLU".</div>',
        scene: function () {
          return [title('ReLU: z₁ > 0, so the gradient passes (× 1)')].concat(deep({ bw: 4, focus: 'relu' }), [
            work('∂L/∂z₁ = ∂L/∂h × 1 = ' + f(D.gz1, 4) + '    (would be 0 if z₁ < 0)', { y: 480 })
          ]);
        }
      },
      {
        chapter: 'Going deeper',
        title: 'Down into layer 1',
        text: '<p>∂L/∂z₁ arrives at layer 1 — and from there it is <b>exactly the previous chapter</b>, with ' + f(D.gz1, 4) + ' in place of ' + f(R.gz, 4) + ':</p>' +
          '<div class="formula">∂L/∂w₁ = ' + f(D.gz1, 4) + ' × 1.0 = ' + f(D.gw1, 4) + '<br>∂L/∂w₂ = ' + f(D.gz1, 4) + ' × 2.0 = ' + f(D.gw2, 4) + '<br>∂L/∂b  = ' + f(D.gb, 4) + '</div>' +
          '<p>All five parameters have their gradient. Layer 1 never needed to know what layer 2 was; it only needed the one number handed back to it.</p>' +
          '<div class="note key">That is backpropagation in full: each layer receives ∂L/∂(its output), computes gradients for its own parameters, and passes ∂L/∂(its input) to the layer before. Repeat for 100 layers.</div>',
        scene: function () {
          return [title('Every parameter has its blame')].concat(deep({ bw: 4 }), [
            S.vector({ key: 'allg', x: 500, y: 480, anchor: 'top', values: [D.gw1, D.gw2, D.gb, D.gv, D.gc], cell: 92, cellH: 40, digits: 4, tone: 'orange',
              colLabels: ['∂L/∂w₁', '∂L/∂w₂', '∂L/∂b', '∂L/∂v', '∂L/∂c'], showShape: '5 parameters, 5 gradients' })
          ]);
        }
      },
      {
        chapter: 'Going deeper',
        title: 'Vanishing gradients',
        text: '<p>Each node on the way back multiplies the gradient by its local derivative. The sigmoid\'s is <code>p(1 − p)</code>, which is at most <b>0.25</b>.</p>' +
          '<p>Stack ten sigmoid layers and the gradient reaching the first one has been multiplied by at most 0.25 ten times: <code>0.25¹⁰ ≈ ' + Math.pow(0.25, 10).toExponential(1).replace('e-', ' × 10^-') + '</code>. ' +
          'The early layers get almost no signal and barely learn. This is the <span class="term">vanishing gradient</span> problem.</p>' +
          '<div class="note scale">This is why modern networks use ReLU-family activations (local derivative 1 when active) inside the network, and why transformers have <b>residual connections</b>: an extra + path around every block. Since + copies gradients unchanged, every layer gets a clean gradient no matter how deep the model is.</div>',
        scene: function () {
          var vals = [], lbls = [], i;
          for (i = 1; i <= 8; i++) { vals.push(Math.pow(0.25, i)); lbls.push(i + (i === 1 ? ' layer' : '')); }
          return [title('×0.25 per sigmoid: the signal fades'),
            S.bars({ key: 'van', x: 120, y: 120, w: 760, h: 300, values: vals, labels: lbls, max: 0.26, tone: 'orange', digits: 5,
              label: 'largest possible gradient factor after n sigmoid layers  (0.25ⁿ)' }),
            caption('By layer 8 the factor is 0.000015. Through a residual (+) path it would still be 1.', 490)
          ];
        }
      },

      /* ============ chapter 6: in practice ============ */
      {
        chapter: 'In practice',
        title: 'The same thing with matrices',
        text: '<p>Real layers compute <code>Z = X · W</code> for a whole batch at once (lesson 02). The backward pass is matrix multiplication too:</p>' +
          '<div class="formula">∂L/∂W = Xᵀ · ∂L/∂Z</div>' +
          '<p>For our neuron, as matrices: X is <code>(1, 2)</code> — one example, two inputs — and ∂L/∂Z is <code>(1, 1)</code>. Then</p>' +
          '<div class="formula">(2, 1) · (1, 1) → (2, 1)  =  [[' + f(R.gw1) + '], [' + f(R.gw2) + ']]</div>' +
          '<p>— the same two weight gradients, and the same shape as W. With a batch of 32, X becomes (32, 2) and the multiply sums the 32 examples\' blame automatically.</p>',
        code: 'X = np.array([[1.0, 2.0]])        # (1, 2)\ndZ = np.array([[-0.475]])         # (1, 1)  = p - y\ndW = X.T @ dZ                      # (2, 1)  [[-0.475], [-0.950]]',
        scene: function () {
          return [title('∂L/∂W = Xᵀ · ∂L/∂Z'),
            S.matrix({ key: 'Xt', x: 140, y: 190, data: [[1.0], [2.0]], cell: 70, cellH: 50, digits: 1, tone: 'accent', label: 'Xᵀ', showShape: '2 × 1' }),
            S.text({ key: 'dt', x: 290, y: 245, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.matrix({ key: 'dZ', x: 330, y: 220, data: [[R.gz]], cell: 90, cellH: 50, digits: 3, tone: 'orange', label: '∂L/∂Z', showShape: '1 × 1' }),
            S.text({ key: 'eqm', x: 490, y: 245, anchor: 'center', text: '=', size: 28, bold: true, tone: 'muted' }),
            S.matrix({ key: 'dW', x: 540, y: 190, data: [[R.gw1], [R.gw2]], cell: 100, cellH: 50, digits: 3, tone: 'orange', label: '∂L/∂W', showShape: '2 × 1', rowLabels: ['w₁', 'w₂'] }),
            S.box({ key: 'shp', x: 720, y: 190, w: 230, h: 120, tone: 'neutral', size: 14, label: 'shape check', mono: true, text: 'W is (2, 1)\n∂L/∂W is (2, 1)\n\nalways the same shape' }),
            caption('A gradient always has the same shape as the thing it is the gradient of.', 420)
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Why training needs so much memory',
        text: '<p>Look back at the local derivatives: −1/p needed p, σ needed p, × needed the other input. Every one of them uses a value from the forward pass.</p>' +
          '<p>So training must <b>keep every intermediate value</b> of the forward pass until the backward pass has used it. This is called <span class="term">activation memory</span>.</p>' +
          '<p>Inference (just generating) can throw each value away as soon as the next layer has it. Training cannot.</p>' +
          '<div class="note scale">For large models, activation memory often exceeds the memory for the weights themselves. A standard trick, <b>gradient checkpointing</b>, saves only some activations and recomputes the rest during the backward pass — trading extra compute for less memory.</div>',
        scene: function () {
          return [title('Training stores the forward pass for the backward pass'),
            S.box({ key: 'inf', x: 90, y: 150, w: 360, h: 180, tone: 'neutral', size: 15, label: 'inference', text: 'weights\n+ the current layer\'s values\n\n(everything else discarded)' }),
            S.box({ key: 'trn', x: 550, y: 150, w: 360, h: 180, tone: 'orange', size: 15, label: 'training', text: 'weights\n+ every saved activation\n+ every gradient\n+ optimizer state (Adam: 2 per weight)' }),
            S.bars({ key: 'mem', x: 300, y: 370, w: 400, h: 100, values: [1, 4], labels: ['inference', 'training (rough)'], max: 4.5, tone: 'muted', hl: 1, hlTone: 'orange', digits: 0, showValues: false })
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'PyTorch does all of this for you',
        text: '<p>You will almost never write a backward pass by hand. PyTorch\'s <span class="term">autograd</span> records the computational graph as the forward pass runs, and <code>loss.backward()</code> walks it backwards with exactly the rules from this lesson.</p>' +
          '<ul><li>Line 7: <code>backward()</code> fills <code>.grad</code> on every tensor with <code>requires_grad=True</code>.</li>' +
          '<li>Lines 8–9 print the same numbers we computed by hand.</li></ul>' +
          '<div class="note warn"><code>.grad</code> <b>adds up</b> across calls to <code>backward()</code> rather than being replaced. That is why training loops call <code>optimizer.zero_grad()</code> every step — forgetting it is one of the most common PyTorch bugs.</div>',
        scene: function () {
          return [title('loss.backward() = the backward pass'),
            S.code({ key: 'code', x: 70, y: 100, w: 560, h: 270, title: 'backprop.py', lang: 'py', hl: [7], size: 14,
              code: 'import torch\nx = torch.tensor([1.0, 2.0])\nw = torch.tensor([0.5, -0.25], requires_grad=True)\nb = torch.tensor(0.1, requires_grad=True)\np = torch.sigmoid(w @ x + b)\nloss = -torch.log(p)                 # 0.6444\nloss.backward()                      # the backward pass\nprint(w.grad)   # tensor([-0.4750, -0.9500])\nprint(b.grad)   # tensor(-0.4750)' }),
            S.box({ key: 'outp', x: 670, y: 130, w: 280, h: 130, tone: 'orange', mono: true, size: 14, label: 'w.grad, b.grad',
              text: '[' + f(R.gw1, 4) + ', ' + f(R.gw2, 4) + ']\n' + f(R.gb, 4) + '\n\nsame as by hand ✓' })
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'The full training step',
        text: '<p>Put lessons 05 and 06 together and you have one complete training step — the loop every neural network, from our neuron to the largest LLM, runs millions of times:</p>' +
          '<ol><li><b>Forward</b>: compute p = ' + f(R.p) + ' and save the intermediates.</li>' +
          '<li><b>Loss</b>: L = ' + f(R.L, 4) + '.</li>' +
          '<li><b>Backward</b>: backprop gives [' + f(R.gw1) + ', ' + f(R.gw2) + ', ' + f(R.gb) + '].</li>' +
          '<li><b>Update</b>: θ ← θ − 0.5·∇L gives [0.7375, 0.225, 0.3375], and the next forward pass has loss 0.197.</li></ol>' +
          '<p>That is how a network learns. Everything else — transformers, attention, LLMs — is a bigger graph, run through the same four steps.</p>',
        scene: function () {
          var lbl = ['1 · forward', '2 · loss', '3 · backward', '4 · update'], tx = ['p = ' + f(R.p), 'L = ' + f(R.L, 4), '∂L/∂w₁ ' + f(R.gw1) + '\n∂L/∂w₂ ' + f(R.gw2) + '\n∂L/∂b  ' + f(R.gb), 'w₁ 0.7375\nw₂ 0.225\nb 0.3375'];
          var tones = ['accent', 'green', 'orange', 'purple'], pos = [[150, 120], [600, 120], [600, 340], [150, 340]], els = [title('Forward → loss → backward → update → repeat')], i;
          for (i = 0; i < 4; i++) els.push(S.box({ key: 'cy' + i, x: pos[i][0], y: pos[i][1], w: 250, h: 110, text: tx[i], label: i < 2 ? lbl[i] : undefined, sub: i >= 2 ? lbl[i] : undefined, tone: tones[i], mono: true, bold: true, size: 15 }));
          els.push(S.arrow({ key: 'ca0', from: 'cy0', to: 'cy1', tone: 'muted', flow: true }));
          els.push(S.arrow({ key: 'ca1', from: 'cy1', to: 'cy2', tone: 'muted', flow: true }));
          els.push(S.arrow({ key: 'ca2', from: 'cy2', to: 'cy3', tone: 'muted', flow: true }));
          els.push(S.arrow({ key: 'ca3', from: 'cy3', to: 'cy0', tone: 'muted', flow: true, label: 'next step: L = 0.197', labelDx: -70 }));
          return els;
        }
      }
    ],

    summary: [
      '<b>Backpropagation</b> computes the gradient for every parameter in one backward sweep, costing about as much as a forward pass — instead of one forward pass per parameter.',
      'It rests on the <b>chain rule</b>: derivatives along a chain multiply, like exchange rates or gears.',
      'Write the model as a <b>computational graph</b>. Going backwards, each node multiplies the upstream gradient by its <b>local derivative</b>: + copies it, × swaps in the other input.',
      'For our neuron: ∂L/∂p = −1.905, ∂L/∂z = −1.905 × 0.249 = −0.475 = p − y, and then ∂L/∂w = [−0.475, −0.950], ∂L/∂b = −0.475 — the numbers lesson 05 used.',
      'In deeper networks each layer receives ∂L/∂(its output) and passes ∂L/∂(its input) back. ReLU gates the gradient; stacked sigmoids make it <b>vanish</b>, which residual connections fix.',
      'PyTorch\'s <b>autograd</b> does all of this on <code>loss.backward()</code>; training must store activations for it, which is why training needs far more memory than inference.'
    ],

    quiz: [
      {
        q: 'In the forward pass, a + node computed z = a + b + c. In the backward pass, the upstream gradient ∂L/∂z is −0.3. What gradient does b receive?',
        options: ['−0.1 (split three ways)', '−0.3', '−0.3 × b', '0, because only parameters get gradients'],
        answer: 1,
        why: 'Addition\'s local derivative is 1 for every input, so it copies the upstream gradient unchanged to each one. It does not split it.'
      },
      {
        q: 'A × node computed w × x with w = 0.5 and x = 4. The upstream gradient is 0.2. What is ∂L/∂w?',
        options: ['0.1', '0.8', '0.2', '2.0'],
        answer: 1,
        why: 'Multiplication swaps: ∂L/∂w = upstream × the other input = 0.2 × x = 0.2 × 4 = 0.8. (∂L/∂x would be 0.2 × 0.5 = 0.1.)'
      },
      {
        q: 'Why does backprop work from the loss backwards rather than from the inputs forwards?',
        options: ['Because the loss is computed first', 'Because the part of the chain near the loss is shared by every parameter, so computing it once and reusing it avoids repeating work', 'Because derivatives can only be computed in reverse', 'Because the inputs do not have gradients'],
        answer: 1,
        why: 'Every parameter\'s chain ends with the same links to the loss (like ∂L/∂z). Going backwards computes each shared partial result once and hands it on, so one sweep yields every gradient.'
      },
      {
        q: 'A hidden neuron\'s ReLU input z is −1.2 for this example. What happens to the gradients of that neuron\'s weights from this example?',
        options: ['They are multiplied by −1.2', 'They are 0 — ReLU\'s local derivative is 0 for negative inputs, so no blame passes through', 'They are doubled', 'They are unaffected by the ReLU'],
        answer: 1,
        why: 'ReLU output 0 and its derivative is 0 when z < 0, so the gate is closed: nothing upstream reaches that neuron\'s weights for this example.'
      },
      {
        q: 'You call loss.backward() twice in a row without zero_grad(). What is in w.grad?',
        options: ['The gradient from the second call only', 'The sum of both gradients — twice the real value', 'An error', 'Zero'],
        answer: 1,
        why: 'PyTorch accumulates into .grad. Two identical backward calls leave double the gradient, which is why training loops zero the gradients every step.'
      }
    ]
  });
})();
