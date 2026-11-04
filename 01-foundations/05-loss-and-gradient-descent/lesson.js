/* Lesson 01-05 — Loss & Gradient Descent.
   Continues the shared neuron from lessons 03-04:
   x = [1.0, 2.0], w = [0.5, -0.25], b = 0.1, target y = 1  ->  z = 0.1.
   Every number on the stage is computed below from those inputs. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the numbers                                                         */
  /* ------------------------------------------------------------------ */
  var X = [1.0, 2.0], W0 = [0.5, -0.25], B0 = 0.1, Y = 1;
  var ETA = 0.5;

  function sigm(z) { return 1 / (1 + Math.exp(-z)); }
  function fwd(w, b) {
    var z = w[0] * X[0] + w[1] * X[1] + b, p = sigm(z);
    return { z: z, p: p, L: -Math.log(p), mse: (Y - p) * (Y - p), g: p - Y };
  }
  var F0 = fwd(W0, B0);                       /* z 0.1, p 0.525, L 0.644 */
  var G0 = [F0.g * X[0], F0.g * X[1], F0.g];  /* [-0.475, -0.950, -0.475] */
  var W1 = [W0[0] - ETA * G0[0], W0[1] - ETA * G0[1]], B1 = B0 - ETA * G0[2];
  var F1 = fwd(W1, B1);

  /* a few iterations of gradient descent, for the loss-over-time chart */
  var HIST = (function () {
    var w = W0.slice(), b = B0, out = [];
    for (var i = 0; i < 6; i++) {
      var r = fwd(w, b);
      out.push({ w: w.slice(), b: b, L: r.L, p: r.p, g: r.g });
      w = [w[0] - ETA * r.g * X[0], w[1] - ETA * r.g * X[1]];
      b = b - ETA * r.g;
    }
    return out;
  })();

  /* loss as a function of w1 alone (w2 and b frozen) */
  function Lw1(w1) { return fwd([w1, W0[1]], B0).L; }
  var NUDGE = 0.01;
  var SLOPE_NUM = (Lw1(W0[0] + NUDGE) - Lw1(W0[0])) / NUDGE;

  /* a table of -ln(p) and (1-p)^2 */
  var PT = [0.99, 0.9, 0.7, F0.p, 0.3, 0.1, 0.01];
  var CE = PT.map(function (p) { return -Math.log(p); });
  var SQ = PT.map(function (p) { return (1 - p) * (1 - p); });
  var PT_LBL = PT.map(function (p, i) { return i === 3 ? 'ours' : String(p); });

  /* the 8-token softmax from the LLM section (T = 1) */
  var LOGITS = [-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5];
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var PROBS = (function () {
    var e = LOGITS.map(Math.exp), s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  })();
  var L_MAT = -Math.log(PROBS[5]);

  /* the bowl used for the learning-rate chapter: L(t) = (t - 2)^2 */
  var BOWL_MIN = 2, BOWL_START = -1;
  function bowl(t) { return (t - BOWL_MIN) * (t - BOWL_MIN); }
  function traj(eta, n) {
    var t = BOWL_START, out = [t];
    for (var i = 0; i < n; i++) { t = t - eta * 2 * (t - BOWL_MIN); out.push(t); }
    return out;
  }

  /* formatting: real minus signs */
  function f(v, d) {
    d = d == null ? 3 : d;
    var s = Math.abs(v).toFixed(d);
    return (v < 0 && +s !== 0 ? '−' : '') + s;
  }
  function sg(v, d) { return (v >= 0 ? '+' : '') + f(v, d); }

  /* ------------------------------------------------------------------ */
  /* shared scene pieces                                                 */
  /* ------------------------------------------------------------------ */
  var S = LV.S;
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function caption(t, y) {
    return S.text({ key: 'cap', x: 500, y: y || 520, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* chapter 1: the neuron, laid out left to right */
  function neuron(o) {
    o = o || {};
    var dimN = !!o.dimNeuron;
    return [
      S.box({ key: 'x1', x: 50, y: 165, w: 120, h: 50, text: 'x₁ = 1.0', tone: 'accent', mono: true, bold: true, dim: dimN }),
      S.box({ key: 'x2', x: 50, y: 285, w: 120, h: 50, text: 'x₂ = 2.0', tone: 'accent', mono: true, bold: true, dim: dimN }),
      S.box({ key: 'neu', x: 290, y: 185, w: 220, h: 130, tone: 'purple', mono: true, size: 14, dim: dimN,
        text: 'z = w₁x₁ + w₂x₂ + b\n= 0.5 − 0.5 + 0.1\n= ' + f(F0.z, 1), label: 'neuron (lesson 03)' }),
      S.arrow({ key: 'ax1', from: 'x1@right', to: 'neu@left', label: 'w₁ = 0.5', tone: 'purple', dim: dimN }),
      S.arrow({ key: 'ax2', from: 'x2@right', to: 'neu@left', label: 'w₂ = −0.25', tone: 'purple', dim: dimN, labelDy: 14 }),
      S.box({ key: 'sig', x: 565, y: 220, w: 110, h: 60, text: 'σ(z)', tone: 'neutral', mono: true, bold: true, size: 16, dim: dimN, label: 'sigmoid' }),
      S.arrow({ key: 'azs', from: 'neu@right', to: 'sig@left', tone: 'muted', dim: dimN }),
      S.box({ key: 'pred', x: 755, y: 210, w: 190, h: 80, text: 'p = ' + f(F0.p), tone: 'green', mono: true, bold: true, size: 20,
        label: 'prediction', glow: !!o.glowPred }),
      S.arrow({ key: 'asp', from: 'sig@right', to: 'pred@left', tone: 'green', dim: dimN })
    ];
  }
  function target(o) {
    o = o || {};
    return S.box({ key: 'tgt', x: 755, y: 400, w: 190, h: 60, text: 'y = 1', tone: 'neutral', mono: true, bold: true, size: 18,
      sub: 'target (the right answer)', glow: !!o.glow });
  }

  /* chapter 2: the left column after the neuron fades */
  function leftCol(lossText, o) {
    o = o || {};
    return [
      S.box({ key: 'pred', x: 50, y: 130, w: 200, h: 64, text: 'p = ' + f(o.p == null ? F0.p : o.p), tone: 'green', mono: true, bold: true, size: 18, label: 'prediction' }),
      S.box({ key: 'tgt', x: 50, y: 250, w: 200, h: 54, text: o.y == null ? 'y = 1' : 'y = ' + o.y, tone: 'neutral', mono: true, bold: true, size: 17,
        label: 'target', glow: !!o.glowT }),
      S.box({ key: 'loss', x: 50, y: 360, w: 200, h: 92, text: lossText, tone: 'orange', mono: true, bold: true, size: 15, label: o.lossLabel || 'cross-entropy loss', glow: true })
    ];
  }

  /* a line chart drawn as inline SVG; dots on it are separate keyed boxes */
  function Chart(x, y, w, h, xmin, xmax, ymin, ymax) {
    this.x = x; this.y = y; this.w = w; this.h = h;
    this.xmin = xmin; this.xmax = xmax; this.ymin = ymin; this.ymax = ymax;
  }
  Chart.prototype.sx = function (v) { return this.x + (v - this.xmin) / (this.xmax - this.xmin) * this.w; };
  Chart.prototype.sy = function (v) { return this.y + this.h - (v - this.ymin) / (this.ymax - this.ymin) * this.h; };
  Chart.prototype.svg = function (fn, xticks, yticks, xlabel, ylabel, stroke) {
    var c = this, pts = [], i, n = 160;
    for (i = 0; i <= n; i++) {
      var v = c.xmin + (c.xmax - c.xmin) * i / n;
      var yy = Math.min(fn(v), c.ymax * 1.02);
      pts.push((c.sx(v) - c.x).toFixed(1) + ',' + (c.sy(yy) - c.y).toFixed(1));
    }
    var g = '';
    xticks.forEach(function (t) {
      var px = (c.sx(t) - c.x).toFixed(1);
      g += '<line x1="' + px + '" y1="0" x2="' + px + '" y2="' + c.h + '" stroke="var(--border-2)" stroke-width="1"/>';
      g += '<text x="' + px + '" y="' + (c.h + 17) + '" text-anchor="middle" font-size="12" fill="var(--muted)" font-family="var(--mono)">' + f(t, 0) + '</text>';
    });
    yticks.forEach(function (t) {
      var py = (c.sy(t) - c.y).toFixed(1);
      g += '<line x1="0" y1="' + py + '" x2="' + c.w + '" y2="' + py + '" stroke="var(--border-2)" stroke-width="1"/>';
      g += '<text x="-8" y="' + (+py + 4) + '" text-anchor="end" font-size="12" fill="var(--muted)" font-family="var(--mono)">' + t + '</text>';
    });
    g += '<line x1="0" y1="' + c.h + '" x2="' + c.w + '" y2="' + c.h + '" stroke="var(--t-muted)" stroke-width="1.5"/>';
    g += '<line x1="0" y1="0" x2="0" y2="' + c.h + '" stroke="var(--t-muted)" stroke-width="1.5"/>';
    g += '<text x="' + c.w + '" y="' + (c.h + 36) + '" text-anchor="end" font-size="13" font-weight="600" fill="var(--fg-2)">' + xlabel + '</text>';
    g += '<text x="4" y="-10" font-size="13" font-weight="600" fill="var(--fg-2)">' + ylabel + '</text>';
    g += '<polyline points="' + pts.join(' ') + '" fill="none" stroke="' + (stroke || 'var(--t-purple)') + '" stroke-width="3" stroke-linejoin="round"/>';
    return '<svg width="' + c.w + '" height="' + c.h + '" style="overflow:visible;display:block">' + g + '</svg>';
  };
  Chart.prototype.el = function (key, html) {
    return S.html({ key: key, x: this.x, y: this.y, w: this.w, h: this.h, html: html });
  };
  function dot(key, x, y, tone, o) {
    o = o || {};
    return S.box({ key: key, x: x, y: y, anchor: 'center', w: o.r || 18, h: o.r || 18, text: '', tone: tone || 'orange',
      style: 'border-radius:50%;padding:0;min-width:0;border-width:3px', allowOverlap: true, glow: o.glow, opacity: o.opacity, z: 5, dur: o.dur });
  }

  /* chapter 3 chart: loss vs w1 */
  var C3 = new Chart(90, 110, 500, 360, -3, 4, 0, 3.6);
  var C3_HTML = C3.svg(Lw1, [-3, -2, -1, 0, 1, 2, 3, 4], [0, 1, 2, 3], 'w₁  (w₂ and b frozen)', 'loss L');
  function c3base() { return C3.el('c3', C3_HTML); }
  function c3dot(w1, o) { return dot('d3', C3.sx(w1), C3.sy(Lw1(w1)), 'orange', o); }
  function tangent(w1, slope, half, tone, key) {
    var a = w1 - half, b = w1 + half, L0 = Lw1(w1);
    return S.arrow({ key: key || 'tan', points: [[C3.sx(a), C3.sy(L0 + slope * (a - w1))], [C3.sx(b), C3.sy(L0 + slope * (b - w1))]],
      head: false, tone: tone || 'orange', width: 2.5, dashed: true, allowOverlap: true });
  }

  /* chapter 5 chart: the bowl */
  var C5 = new Chart(90, 110, 500, 360, -3, 7, 0, 25);
  var C5_HTML = C5.svg(bowl, [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7], [0, 5, 10, 15, 20, 25], 'θ', 'loss L(θ) = (θ − 2)²', 'var(--t-purple)');
  var NT = 6;
  function bowlTrail(eta) {
    var t = traj(eta, NT), out = [], diverged = false, i;
    for (i = 0; i <= NT; i++) {
      var inR = t[i] >= C5.xmin && t[i] <= C5.xmax && bowl(t[i]) <= C5.ymax;
      if (!inR) diverged = true;
      var cx = C5.sx(Math.max(C5.xmin, Math.min(C5.xmax, t[i])));
      var cy = C5.sy(Math.min(C5.ymax, bowl(t[i])));
      out.push({ t: t[i], x: cx, y: cy, show: !diverged });
    }
    var els = [];
    for (i = 0; i <= NT; i++) {
      var tone = i === 0 ? 'accent' : (out[i].show ? 'orange' : 'red');
      els.push(dot('tp' + i, out[i].x, out[i].y, tone, { r: i === 0 ? 18 : 14, opacity: out[i].show ? 1 : 0 }));
    }
    for (i = 1; i <= NT; i++) {
      var dx = out[i].x - out[i - 1].x, dy = out[i].y - out[i - 1].y;
      var vis = out[i].show && Math.sqrt(dx * dx + dy * dy) > 22;
      els.push(S.arrow({ key: 'ts' + i, points: [[out[i - 1].x, out[i - 1].y], [out[i].x, out[i].y]], gap: 10, tone: 'orange', width: 2,
        opacity: vis ? 0.85 : 0, allowOverlap: true }));
    }
    return { els: els, pts: out, diverged: diverged };
  }
  function trailTable(tr) {
    var s = tr.pts.map(function (p, i) { return 'step ' + i + ':  θ = ' + f(p.t, 3) + (p.show ? '' : '  off chart'); }).join('\n');
    return S.box({ key: 'trtab', x: 640, y: 150, w: 320, h: 200, text: s, tone: tr.diverged ? 'red' : 'neutral', mono: true, size: 14, label: 'where θ lands' });
  }

  /* chapter 4: the three parameters as vectors */
  var PLBL = ['w₁', 'w₂', 'b'];
  function theta(key, vals, x, label, tone, o) {
    o = o || {};
    return S.vector({ key: key, x: x, y: 170, values: vals, vertical: true, cell: 96, cellH: 50, digits: 4, tone: tone,
      label: label, labels: o.labels ? PLBL : undefined, showShape: '(3,)', hl: o.hl, focus: o.focus, dim: o.dim });
  }

  /* ------------------------------------------------------------------ */
  LV.create({
    glossary: {
      'loss': 'A single number measuring how wrong the model\'s prediction is. 0 means perfect; bigger means worse. Training means making it smaller.',
      'loss function': 'The formula that turns (prediction, right answer) into the loss number — for example squared error or cross-entropy.',
      'squared error': '(y − p)²: the gap between target and prediction, squared. The classic loss for predicting a quantity (regression).',
      'cross-entropy': 'The loss for predicting probabilities: −ln(probability the model gave to the right answer). It is what every LLM is trained on.',
      'natural log': 'ln(p) answers "e to what power gives p?". ln(1) = 0, and ln(p) heads to −∞ as p heads to 0.',
      'derivative': 'The slope of a function at one point: how much the output changes per tiny unit change of the input.',
      'gradient': 'The list of derivatives of the loss with respect to every parameter. It points uphill — the direction that increases the loss fastest.',
      'parameter': 'A number the model learns: here w₁, w₂ and b. An LLM has billions.',
      'gradient descent': 'Repeat: compute the gradient, take a small step in the opposite direction. Each step lowers the loss a little.',
      'learning rate': 'η (eta): how big a step gradient descent takes along the negative gradient. Too small = slow; too large = overshoot or blow up.',
      'mini-batch': 'A small random subset of the training data. The gradient is averaged over it instead of over the whole dataset.',
      'SGD': 'Stochastic gradient descent: gradient descent where each step uses the gradient from a random mini-batch rather than all the data.',
      'Adam': 'The most widely used optimizer. Gradient descent plus momentum and a separate, automatically tuned step size for every parameter.',
      'epoch': 'One full pass through the training data.'
    },

    steps: [
      /* ============ chapter 1: how wrong? ============ */
      {
        chapter: 'How wrong?',
        title: 'Our neuron makes a guess',
        text: '<p>This is the neuron from <b>lesson 03</b>, unchanged. Two inputs <span class="c-accent">x = [1.0, 2.0]</span> go in, ' +
          'get multiplied by the <span class="term">parameter</span>s <span class="c-purple">w = [0.5, −0.25]</span>, the bias <span class="c-purple">b = 0.1</span> is added, ' +
          'and we get <code>z = 0.1</code>.</p>' +
          '<p>The sigmoid from <b>lesson 04</b> squashes z into a probability: <span class="c-green">p = σ(0.1) = ' + f(F0.p) + '</span>. ' +
          'Read it as "the neuron is 52.5% sure the answer is yes".</p>' +
          '<p>Nothing in this lesson changes the forward pass. The question is what happens <i>after</i> it.</p>',
        code: 'import numpy as np\nx = np.array([1.0, 2.0]); w = np.array([0.5, -0.25]); b = 0.1\nz = w @ x + b                # 0.1\np = 1 / (1 + np.exp(-z))     # 0.525',
        codeTitle: 'the forward pass from lesson 03',
        scene: function () {
          return [title('A neuron guesses p = ' + f(F0.p))].concat(neuron({ glowPred: true }), [
            caption('The weights here were not chosen well — they are just where we start. This lesson is about how to make them better.', 470)
          ]);
        }
      },
      {
        chapter: 'How wrong?',
        title: 'The right answer was 1',
        text: '<p>For this training example we know the truth: the <span class="c-muted">target</span> is <code>y = 1</code> ("yes").</p>' +
          '<p>The neuron said 0.525. It leaned the right way, but only barely. The gap between them is ' +
          '<code>1 − ' + f(F0.p) + ' = ' + f(Y - F0.p) + '</code>.</p>' +
          '<p>To improve, the model needs that gap as <b>one number</b> it can push down. That number is called the loss.</p>',
        scene: function () {
          return [title('Prediction vs target: a gap of ' + f(Y - F0.p))].concat(neuron({ dimNeuron: true }), [
            target({ glow: true }),
            S.arrow({ key: 'gap', from: 'pred@bottom', to: 'tgt@top', both: true, tone: 'orange', width: 2.5, label: 'gap ' + f(Y - F0.p), labelDx: 52 }),
            caption('A model that said p = 0.99 would be nearly right. One that said p = 0.01 would be badly wrong. We want a number that captures that.', 470)
          ]);
        }
      },
      {
        chapter: 'How wrong?',
        title: 'A loss is one number for "how wrong"',
        text: '<p>A <span class="term">loss</span> is a single number with two rules:</p>' +
          '<ul><li><b>0</b> means the prediction was perfect.</li><li><b>Bigger</b> means more wrong.</li></ul>' +
          '<p>The formula that computes it is the <span class="term">loss function</span>. It takes the prediction and the target and returns the loss.</p>' +
          '<p>Why one number? Because "make the model better" is vague, while "make this number smaller" is something maths can do. ' +
          'Everything else in this lesson is about making it smaller.</p>' +
          '<div class="note analogy">The loss is a golf score: one number, lower is better, and it does not care <i>how</i> you got there.</div>',
        scene: function () {
          return [title('loss = how wrong, as one number')].concat(neuron({ dimNeuron: true }), [
            target(),
            S.arrow({ key: 'gap', from: 'pred@bottom', to: 'tgt@top', both: true, tone: 'orange', width: 2.5, label: 'gap ' + f(Y - F0.p), labelDx: 52 }),
            S.box({ key: 'loss', x: 400, y: 395, w: 260, h: 70, text: 'L = loss(p, y) = ?', tone: 'orange', mono: true, bold: true, size: 17, sub: 'the loss function', glow: true }),
            S.arrow({ key: 'apl', from: 'pred@left', to: 'loss@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'atl', from: 'tgt@left', to: 'loss@right', tone: 'orange', dashed: true }),
            caption('0 = perfect · bigger = worse', 500)
          ]);
        }
      },
      {
        chapter: 'How wrong?',
        title: 'First try: squared error',
        text: '<p>The obvious choice: take the gap and square it. This is <span class="term">squared error</span>:</p>' +
          '<div class="formula">L = (y − p)² = (1 − ' + f(F0.p) + ')² = ' + f(F0.mse, 4) + '</div>' +
          '<p>Squaring does two jobs: it makes the loss positive whichever side you miss on, and it punishes big misses more than small ones.</p>' +
          '<p>Averaged over many examples this is the <b>mean squared error</b> (MSE), the standard loss when a model predicts a <i>quantity</i> — a price, a temperature.</p>' +
          '<p>But our neuron predicts a <i>probability</i>. For that, there is a better loss. The next chapter shows why.</p>',
        code: 'mse = (y - p) ** 2     # 0.2256',
        scene: function () {
          return [title('Squared error: (1 − 0.525)² = ' + f(F0.mse, 4))].concat(neuron({ dimNeuron: true }), [
            target(),
            S.arrow({ key: 'gap', from: 'pred@bottom', to: 'tgt@top', both: true, tone: 'orange', width: 2.5, label: 'gap ' + f(Y - F0.p), labelDx: 52 }),
            S.box({ key: 'loss', x: 400, y: 395, w: 260, h: 70, text: '(1 − ' + f(F0.p) + ')²\n= ' + f(F0.mse, 4), tone: 'orange', mono: true, bold: true, size: 16, sub: 'squared error', glow: true }),
            S.arrow({ key: 'apl', from: 'pred@left', to: 'loss@top', tone: 'orange', dashed: true }),
            S.arrow({ key: 'atl', from: 'tgt@left', to: 'loss@right', tone: 'orange', dashed: true }),
            caption('Simple and sensible — but it barely notices when a probability is confidently wrong.', 500)
          ]);
        }
      },

      /* ============ chapter 2: cross-entropy ============ */
      {
        chapter: 'Cross-entropy',
        title: 'Cross-entropy: −ln of the right answer\'s probability',
        text: '<p>The loss used for probabilities — and for every LLM you have heard of — is <span class="term">cross-entropy</span>:</p>' +
          '<div class="formula">L = −ln(p of the right answer)</div>' +
          '<p>The right answer is y = 1, and the model gave it probability ' + f(F0.p) + ', so</p>' +
          '<div class="formula">L = −ln(' + f(F0.p) + ') = ' + f(F0.L, 4) + '</div>' +
          '<p><code>ln</code> is the <span class="term">natural log</span>. You only need two facts: <code>ln(1) = 0</code>, and <code>ln(p)</code> is negative for any p below 1. ' +
          'The minus sign flips it positive, so the loss obeys both rules: 0 when the model is certain and right, positive otherwise.</p>',
        code: 'ce = -np.log(p)        # 0.6444',
        scene: function () {
          return [title('L = −ln(' + f(F0.p) + ') = ' + f(F0.L, 4), 'orange')].concat(leftCol('−ln(' + f(F0.p) + ')\n= ' + f(F0.L, 4)), [
            S.box({ key: 'r1', x: 330, y: 140, w: 600, h: 54, text: 'p = 1.000  →  −ln(1.000) = 0       certain and right: no loss', tone: 'green', mono: true, size: 14 }),
            S.box({ key: 'r2', x: 330, y: 220, w: 600, h: 54, text: 'p = ' + f(F0.p) + '  →  −ln(' + f(F0.p) + ') = ' + f(F0.L) + '   our neuron', tone: 'orange', mono: true, size: 14, bold: true }),
            S.box({ key: 'r3', x: 330, y: 300, w: 600, h: 54, text: 'p = 0.010  →  −ln(0.010) = ' + f(-Math.log(0.01)) + '   confidently wrong: huge loss', tone: 'red', mono: true, size: 14 }),
            caption('Only one number matters: the probability the model put on the answer that was actually correct.', 490)
          ]);
        }
      },
      {
        chapter: 'Cross-entropy',
        title: 'The loss explodes as p → 0',
        text: '<p>These bars are <code>−ln(p)</code> for seven different predictions, from very right (p = 0.99) to very wrong (p = 0.01). Ours is the orange one.</p>' +
          '<p>Look at the shape: at p = 0.99 the loss is just 0.010; at p = 0.5 it is 0.693; at p = 0.01 it shoots up to 4.605. ' +
          'As p goes to 0, the loss goes to infinity.</p>' +
          '<p>That is exactly the behaviour we want. A model that put only 1% on the right answer was not "a bit off" — it was confident and wrong, and it should be punished hard.</p>',
        scene: function () {
          return [title('−ln(p): gentle near 1, brutal near 0')].concat(leftCol('−ln(' + f(F0.p) + ')\n= ' + f(F0.L, 4)), [
            S.bars({ key: 'ceb', x: 340, y: 120, w: 590, h: 300, values: CE, labels: PT_LBL, max: 5, tone: 'purple', hl: 3, digits: 3,
              label: 'cross-entropy  −ln(p)  for different predictions p' }),
            caption('x-axis: the probability given to the right answer. "ours" = ' + f(F0.p) + '.', 500)
          ]);
        }
      },
      {
        chapter: 'Cross-entropy',
        title: 'Why not squared error?',
        text: '<p>Same seven predictions, now with <span class="c-muted">squared error</span> beside cross-entropy.</p>' +
          '<p>Squared error can never exceed 1 here: being totally wrong (p = 0.01) costs 0.980, barely more than being half wrong (p = 0.3, 0.490). ' +
          'Cross-entropy says 4.605 vs 1.204 — a much louder alarm.</p>' +
          '<p>There is a second, deeper reason: with a sigmoid or softmax on the output, cross-entropy gives a beautifully simple <span class="term">gradient</span> ' +
          '(<code>p − y</code>, coming up in chapter 3), while squared error\'s gradient almost vanishes when the model is confidently wrong — exactly when it most needs to learn.</p>' +
          '<div class="note warn">"Loss" and "error" are often used loosely as synonyms. Here the <b>error</b> is the raw gap (0.475) and the <b>loss</b> is what we compute from it (0.644 or 0.226, depending on the loss function).</div>',
        scene: function () {
          return [title('Squared error caps out; cross-entropy keeps shouting')].concat(leftCol('−ln(' + f(F0.p) + ')\n= ' + f(F0.L, 4)), [
            S.bars({ key: 'ceb', x: 340, y: 110, w: 590, h: 150, values: CE, labels: PT_LBL, max: 5, tone: 'purple', hl: 3, digits: 3, label: 'cross-entropy  −ln(p)' }),
            S.bars({ key: 'sqb', x: 340, y: 320, w: 590, h: 150, values: SQ, labels: PT_LBL, max: 5, tone: 'muted', hl: 3, digits: 3, label: 'squared error  (1 − p)²  — same scale' }),
          ]);
        }
      },
      {
        chapter: 'Cross-entropy',
        title: 'When the target is 0',
        text: '<p>What if the right answer had been <code>y = 0</code> ("no")? The model said 0.525 for "yes", so it gave <code>1 − ' + f(F0.p) + ' = ' + f(1 - F0.p) + '</code> to "no". ' +
          'The rule is unchanged — <i>−ln of the probability on the right answer</i>:</p>' +
          '<div class="formula">L = −ln(1 − p) = −ln(' + f(1 - F0.p) + ') = ' + f(-Math.log(1 - F0.p), 4) + '</div>' +
          '<p>Both cases fit in one formula, called <b>binary cross-entropy</b>:</p>' +
          '<div class="formula">L = −[ y·ln(p) + (1 − y)·ln(1 − p) ]</div>' +
          '<p>When y = 1 the second term vanishes; when y = 0 the first one does. It is just a way of picking the right probability without an <code>if</code>.</p>',
        code: 'import torch.nn.functional as F\nF.binary_cross_entropy(torch.tensor(0.525), torch.tensor(1.0))  # 0.6444\nF.binary_cross_entropy(torch.tensor(0.525), torch.tensor(0.0))  # 0.7444',
        scene: function () {
          return [title('y = 0 → L = −ln(1 − p) = ' + f(-Math.log(1 - F0.p), 4))].concat(
            leftCol('−ln(1 − ' + f(F0.p) + ')\n= ' + f(-Math.log(1 - F0.p), 4), { y: 0, glowT: true }), [
              S.box({ key: 'r1', x: 330, y: 150, w: 600, h: 70, text: 'y = 1:  L = −ln(p)        = −ln(' + f(F0.p) + ') = ' + f(F0.L, 4), tone: 'neutral', mono: true, size: 15, dim: true }),
              S.box({ key: 'r2', x: 330, y: 250, w: 600, h: 70, text: 'y = 0:  L = −ln(1 − p)    = −ln(' + f(1 - F0.p) + ') = ' + f(-Math.log(1 - F0.p), 4), tone: 'orange', mono: true, size: 15, bold: true }),
              S.box({ key: 'r3', x: 330, y: 350, w: 600, h: 70, text: 'both:   L = −[ y·ln(p) + (1 − y)·ln(1 − p) ]', tone: 'purple', mono: true, size: 15 }),
              caption('For the rest of this lesson the target is back to y = 1.', 490)
            ]);
        }
      },
      {
        chapter: 'Cross-entropy',
        title: 'Many classes: the LLM case',
        text: '<p>An LLM chooses among many tokens, not two. The softmax from <b>lesson 04</b> gives a probability for every token in the vocabulary — here the 8-token toy vocabulary ' +
          'after "the cat sat on the".</p>' +
          '<p>The right next token is <span class="c-green">"mat"</span>, with probability ' + f(PROBS[5], 4) + '. The loss is, again, −ln of that one number:</p>' +
          '<div class="formula">L = −ln(' + f(PROBS[5], 4) + ') = ' + f(L_MAT, 4) + '</div>' +
          '<p>The other seven probabilities are not used directly — but because softmax makes them all add up to 1, pushing "mat" up automatically pushes them down.</p>' +
          '<div class="note scale">This is the <b>entire</b> pre-training objective of GPT, Claude and Llama: −ln(p of the actual next token), averaged over trillions of tokens. A model that guesses uniformly over 8 tokens scores ln 8 = ' + f(Math.log(8)) + '; over a 50,257-token vocabulary, ln 50257 = ' + f(Math.log(50257), 2) + '. Training starts near that and drives it down to around 2.</div>',
        code: 'import torch, torch.nn.functional as F\nlogits = torch.tensor([[-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5]])\nF.cross_entropy(logits, torch.tensor([5]))   # 0.7436  (softmax + -log in one)',
        scene: function () {
          return [title('Next token "mat": L = −ln(' + f(PROBS[5], 4) + ') = ' + f(L_MAT, 4))].concat(
            leftCol('−ln(' + f(PROBS[5], 4) + ')\n= ' + f(L_MAT, 4), { p: PROBS[5], y: '"mat"' }), [
              S.bars({ key: 'ceb', x: 340, y: 120, w: 590, h: 300, values: PROBS, labels: VOCAB, max: 0.6, tone: 'green', hl: 5, digits: 3,
                label: 'softmax over the vocabulary — the right answer is "mat" (id 5)' }),
              caption('The target is now a token id (5) instead of 0 or 1, but the loss is the same idea.', 500)
            ]);
        }
      },

      /* ============ chapter 3: the slope ============ */
      {
        chapter: 'The slope',
        title: 'Loss as a function of one weight',
        text: '<p>Back to our neuron, with y = 1. The loss depends on the parameters: change w₁ and p changes, so L changes.</p>' +
          '<p>Freeze w₂ = −0.25 and b = 0.1 and slide <b>only w₁</b>. This curve is the loss for every value of w₁. ' +
          'Our current w₁ = 0.5 sits at <span class="c-orange">L = ' + f(F0.L, 4) + '</span>.</p>' +
          '<p>Training means: <b>move w₁ to where the curve is lower</b>. From here the curve slopes down to the right, so bigger w₁ looks better.</p>' +
          '<div class="note">With all three parameters free the "curve" becomes a surface over 3 dimensions — impossible to draw, but the idea is identical. One weight at a time is the honest picture.</div>',
        scene: function () {
          return [title('L(w₁) = −ln σ(w₁·1 − 0.25·2 + 0.1)'), c3base(), c3dot(W0[0], { glow: true }),
            S.text({ key: 'd3l', x: C3.sx(W0[0]) + 16, y: C3.sy(F0.L) - 30, text: 'w₁ = 0.5\nL = ' + f(F0.L), size: 13, bold: true, tone: 'orange', allowOverlap: true, mono: true }),
            S.box({ key: 'info', x: 640, y: 150, w: 320, h: 180, tone: 'neutral', size: 14, text: 'Lower left of the curve: w₁ is so negative that p ≈ 0 — confidently wrong, huge loss.\n\nRight side: w₁ large, p ≈ 1, loss ≈ 0.', label: 'reading the curve' })
          ];
        }
      },
      {
        chapter: 'The slope',
        title: 'Which way is downhill?',
        text: '<p>We cannot see the whole curve in practice — computing it would mean running the model for every possible weight. We only know where we stand.</p>' +
          '<p>So probe nearby. Try w₁ a little smaller and a little bigger:</p>' +
          '<ul><li>w₁ = 0.0 → L = ' + f(Lw1(0), 4) + ' (worse)</li><li>w₁ = 1.0 → L = ' + f(Lw1(1), 4) + ' (better)</li></ul>' +
          '<p>Bigger w₁ is downhill. But this probing costs two extra forward passes for just one weight, and it only says <i>better or worse</i>. We want something sharper.</p>',
        scene: function () {
          return [title('Probe either side of w₁ = 0.5'), c3base(), c3dot(W0[0], { glow: true }),
            dot('pl', C3.sx(0), C3.sy(Lw1(0)), 'red', { r: 14 }), dot('pr', C3.sx(1), C3.sy(Lw1(1)), 'green', { r: 14 }),
            S.box({ key: 'info', x: 640, y: 150, w: 320, h: 180, tone: 'neutral', mono: true, size: 15,
              text: 'w₁ = 0.0  →  L = ' + f(Lw1(0), 4) + '\nw₁ = 0.5  →  L = ' + f(F0.L, 4) + '\nw₁ = 1.0  →  L = ' + f(Lw1(1), 4) + '\n\nbigger w₁ = lower loss', label: 'probing' })
          ];
        }
      },
      {
        chapter: 'The slope',
        title: 'Slope = change in loss ÷ change in weight',
        text: '<p>Better than "better or worse" is <b>how much</b>. Nudge w₁ by a tiny 0.01 and see how much the loss moves:</p>' +
          '<div class="formula">(L(0.51) − L(0.50)) / 0.01 = (' + f(Lw1(0.51), 5) + ' − ' + f(F0.L, 5) + ') / 0.01 = ' + f(SLOPE_NUM, 4) + '</div>' +
          '<p>That is the <b>slope</b> of the curve at our point, drawn as the dashed line. Negative means "going right goes down": every +0.01 in w₁ buys about −0.0047 in loss.</p>',
        code: 'def loss(w1):\n    z = w1 * 1.0 + (-0.25) * 2.0 + 0.1\n    return -np.log(1 / (1 + np.exp(-z)))\n(loss(0.51) - loss(0.50)) / 0.01      # -0.4738',
        codeTitle: 'measuring the slope by nudging',
        scene: function () {
          return [title('Slope at w₁ = 0.5 ≈ ' + f(SLOPE_NUM, 4)), c3base(), c3dot(W0[0], { glow: true }), tangent(W0[0], G0[0], 1.6),
            S.box({ key: 'info', x: 640, y: 150, w: 320, h: 180, tone: 'orange', mono: true, size: 15,
              text: 'ΔL / Δw₁\n= (' + f(Lw1(0.51), 4) + ' − ' + f(F0.L, 4) + ')\n  / 0.01\n= ' + f(SLOPE_NUM, 4), label: 'nudge by 0.01' })
          ];
        }
      },
      {
        chapter: 'The slope',
        title: 'The derivative is the exact slope',
        text: '<p>Make the nudge smaller and smaller (0.001, 0.0001, …) and the answer settles on one exact value, ' + f(G0[0], 4) + '. ' +
          'That limit is the <span class="term">derivative</span> of L with respect to w₁, written <code>∂L/∂w₁</code>.</p>' +
          '<p>Its <b>sign</b> says which way is uphill; its <b>size</b> says how steep. Here:</p>' +
          '<div class="formula">∂L/∂w₁ = ' + f(G0[0], 4) + '   →   increasing w₁ lowers the loss</div>' +
          '<p>So the rule for going downhill is: <b>move against the derivative</b>. Negative derivative → step right. Positive → step left.</p>' +
          '<div class="note">The curly <code>∂</code> (read "partial") just means "derivative with respect to this one parameter, holding the others fixed" — exactly what we did by freezing w₂ and b.</div>',
        scene: function () {
          return [title('∂L/∂w₁ = ' + f(G0[0], 4) + '  →  step right'), c3base(), c3dot(W0[0], { glow: true }), tangent(W0[0], G0[0], 1.6),
            S.arrow({ key: 'stepar', from: 'd3', to: [C3.sx(1.25), C3.sy(Lw1(0.5))], tone: 'green', width: 3, label: 'downhill', labelDy: -14, allowOverlap: true }),
            S.box({ key: 'info', x: 640, y: 150, w: 320, h: 180, tone: 'orange', mono: true, size: 14,
              text: 'nudge 0.01    → ' + f(SLOPE_NUM, 4) + '\nnudge 0.001   → ' + f((Lw1(0.501) - F0.L) / 0.001, 4) + '\nnudge 0.0001  → ' + f((Lw1(0.5001) - F0.L) / 0.0001, 4) + '\n\nexact ∂L/∂w₁ = ' + f(G0[0], 4), label: 'shrinking the nudge' })
          ];
        }
      },
      {
        chapter: 'The slope',
        title: 'The gradient: one slope per parameter',
        text: '<p>Do the same for every parameter and stack the answers into one vector. That vector is the <span class="term">gradient</span>, written <code>∇L</code> ("nabla L"):</p>' +
          '<div class="formula">∇L = [∂L/∂w₁, ∂L/∂w₂, ∂L/∂b] = [' + G0.map(function (g) { return f(g, 3); }).join(', ') + ']</div>' +
          '<p>Shape <code>(3,)</code> — exactly the same shape as the parameters, one slope for each.</p>' +
          '<p>All three are negative, so all three parameters should go <b>up</b>. And w₂\'s slope is twice as steep as w₁\'s, so changing w₂ matters twice as much.</p>' +
          '<div class="note key">The gradient points in the direction that increases the loss fastest. Gradient descent goes the opposite way: <code>−∇L</code>.</div>',
        scene: function () {
          return [title('∇L = [' + G0.map(function (g) { return f(g, 3); }).join(', ') + ']'), c3base(), c3dot(W0[0], { glow: true }), tangent(W0[0], G0[0], 1.6),
            S.vector({ key: 'grad', x: 690, y: 150, values: G0, vertical: true, cell: 110, cellH: 50, digits: 3, tone: 'orange', labels: ['∂L/∂w₁', '∂L/∂w₂', '∂L/∂b'], label: 'gradient ∇L', showShape: '(3,)', hl: { cells: [[0, 0]], tone: 'orange' } })
          ];
        }
      },
      {
        chapter: 'The slope',
        title: 'Where the slopes come from: p − y',
        text: '<p>You do not have to nudge. For a sigmoid followed by cross-entropy, the derivatives come out in a famously tidy form:</p>' +
          '<div class="formula">∂L/∂z = p − y = ' + f(F0.p, 4) + ' − 1 = ' + f(F0.g, 4) + '</div>' +
          '<p>Then each weight\'s slope is that number times its input, and the bias gets it as-is:</p>' +
          '<div class="formula">∂L/∂w₁ = (p − y)·x₁ = ' + f(F0.g, 3) + ' × 1 = ' + f(G0[0], 3) + '<br>∂L/∂w₂ = (p − y)·x₂ = ' + f(F0.g, 3) + ' × 2 = ' + f(G0[1], 3) + '<br>∂L/∂b = (p − y) = ' + f(G0[2], 3) + '</div>' +
          '<p><b>Lesson 06 (backpropagation)</b> derives exactly these numbers with the chain rule. For now, check that they agree with the slope we measured by nudging.</p>' +
          '<div class="note warn">Why is w₂\'s slope twice w₁\'s even though w₂ is smaller? Because the slope depends on the <b>input</b>, not on the weight: w₂ multiplies x₂ = 2, so a change in w₂ moves z twice as much.</div>',
        code: 'g = p - y                 # -0.4750\ngrad_w = g * x            # [-0.475, -0.950]\ngrad_b = g                # -0.475',
        scene: function () {
          return [title('∂L/∂z = p − y = ' + f(F0.g, 4)), c3base(), c3dot(W0[0], { glow: true }), tangent(W0[0], G0[0], 1.6),
            S.vector({ key: 'grad', x: 690, y: 150, values: G0, vertical: true, cell: 110, cellH: 50, digits: 3, tone: 'orange', labels: ['(p−y)·x₁', '(p−y)·x₂', '(p−y)'], label: 'gradient ∇L', showShape: '(3,)' })
          ];
        }
      },

      /* ============ chapter 4: gradient descent ============ */
      {
        chapter: 'Gradient descent',
        title: 'The update rule',
        text: '<p><span class="term">Gradient descent</span> is one line:</p>' +
          '<div class="formula">θ  ←  θ − η · ∇L</div>' +
          '<p><code>θ</code> (theta) is all the parameters together, here <code>[w₁, w₂, b]</code>. <code>η</code> (eta) is the <span class="term">learning rate</span>, a small positive number you choose — we will use <b>η = ' + ETA + '</b>.</p>' +
          '<p>Subtracting the gradient moves every parameter downhill. Multiplying by η controls how far.</p>' +
          '<div class="note analogy">You are on a foggy hillside and want to reach the valley. You cannot see it, but you can feel which way the ground slopes under your feet. Take a step that way. Feel again. Repeat. That is gradient descent.</div>',
        scene: function () {
          return [title('θ ← θ − η · ∇L      (η = ' + ETA + ')'),
            theta('th', [W0[0], W0[1], B0], 90, 'θ  (now)', 'purple', { labels: true }),
            S.text({ key: 'op1', x: 318, y: 252, anchor: 'center', text: '−  ' + ETA + ' ×', size: 22, bold: true, tone: 'muted' }),
            theta('gv', G0, 380, '∇L', 'orange'),
            S.text({ key: 'op2', x: 545, y: 252, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            theta('th2', ['', '', ''], 600, 'θ  (after one step)', 'purple'),
            caption('Three parameters, three slopes, three updates — all at the same time.', 470)
          ];
        }
      },
      {
        chapter: 'Gradient descent',
        title: 'One step, every number',
        text: '<p>Apply it to each parameter. Minus a negative number is plus, so all three go up:</p>' +
          '<div class="formula">w₁: 0.5 − 0.5 × (' + f(G0[0], 3) + ') = ' + f(W1[0], 4) + '<br>w₂: −0.25 − 0.5 × (' + f(G0[1], 3) + ') = ' + f(W1[1], 4) + '<br>b: 0.1 − 0.5 × (' + f(G0[2], 3) + ') = ' + f(B1, 4) + '</div>' +
          '<p>w₂ moved the most (+0.475), because its slope was the steepest. Gradient descent spends its effort where it pays off most.</p>',
        code: 'lr = 0.5\nw = w - lr * grad_w       # [0.7375, 0.225]\nb = b - lr * grad_b       # 0.3375',
        scene: function () {
          return [title('New parameters: [' + f(W1[0], 4) + ', ' + f(W1[1], 4) + ', ' + f(B1, 4) + ']'),
            theta('th', [W0[0], W0[1], B0], 90, 'θ  (now)', 'purple', { labels: true }),
            S.text({ key: 'op1', x: 318, y: 252, anchor: 'center', text: '−  ' + ETA + ' ×', size: 22, bold: true, tone: 'muted' }),
            theta('gv', G0, 380, '∇L', 'orange'),
            S.text({ key: 'op2', x: 545, y: 252, anchor: 'center', text: '=', size: 26, bold: true, tone: 'muted' }),
            theta('th2', [W1[0], W1[1], B1], 600, 'θ  (after one step)', 'green'),
            S.box({ key: 'chg', x: 760, y: 170, w: 200, h: 158, tone: 'neutral', mono: true, size: 14, label: 'change',
              text: 'w₁  ' + sg(W1[0] - W0[0], 4) + '\n\nw₂  ' + sg(W1[1] - W0[1], 4) + '\n\nb   ' + sg(B1 - B0, 4) }),
            caption('The parameter with the steepest slope moved the most.', 470)
          ];
        }
      },
      {
        chapter: 'Gradient descent',
        title: 'Run the neuron again',
        text: '<p>Now the real test: run the forward pass with the new parameters.</p>' +
          '<div class="formula">z = ' + f(W1[0], 4) + '×1 + ' + f(W1[1], 4) + '×2 + ' + f(B1, 4) + ' = ' + f(F1.z, 4) + '<br>p = σ(' + f(F1.z, 3) + ') = ' + f(F1.p, 4) + '<br>L = −ln(' + f(F1.p, 4) + ') = ' + f(F1.L, 4) + '</div>' +
          '<p>One step took the prediction from 0.525 to <span class="c-green">' + f(F1.p, 3) + '</span> and the loss from 0.644 to <span class="c-green">' + f(F1.L, 3) + '</span> — a 69% drop.</p>' +
          '<p>That is learning. No rule about the task was written anywhere; the parameters just moved down the slope.</p>',
        scene: function () {
          return [title('Loss ' + f(F0.L, 3) + ' → ' + f(F1.L, 3), 'green'),
            theta('th2', [W1[0], W1[1], B1], 90, 'θ  (after one step)', 'green', { labels: true }),
            S.box({ key: 'fz', x: 330, y: 190, w: 250, h: 120, tone: 'purple', mono: true, size: 14, label: 'forward pass again',
              text: 'z = ' + f(F1.z, 4) + '\np = σ(z) = ' + f(F1.p, 4) }),
            S.arrow({ key: 'afz', from: 'th2', to: 'fz', tone: 'muted' }),
            S.bars({ key: 'lb', x: 660, y: 140, w: 280, h: 250, values: [F0.L, F1.L], labels: ['before', 'after 1 step'], max: 0.8, tone: 'orange', hl: 1, hlTone: 'green', digits: 4, label: 'loss' }),
            S.arrow({ key: 'afl', from: 'fz', to: 'lb', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'Gradient descent',
        title: 'Repeat, and the loss keeps falling',
        text: '<p>Training is just this loop, over and over: forward pass, loss, gradient, update.</p>' +
          '<p>Five steps with η = 0.5:</p>' +
          '<div class="formula">' + HIST.map(function (h) { return f(h.L, 3); }).join(' → ') + '</div>' +
          '<p>Notice the drops get smaller: 0.447, then 0.077, then 0.033… The loss is not just lower, it is <b>levelling off</b>. The next step explains why.</p>',
        code: 'for step in range(5):\n    p = sigmoid(w @ x + b)          # forward\n    loss = -np.log(p)               # loss\n    g = p - y                       # gradient (lesson 06)\n    w, b = w - lr * g * x, b - lr * g   # update',
        codeTitle: 'the training loop, by hand',
        scene: function () {
          return [title('Five steps of gradient descent'),
            S.bars({ key: 'lb', x: 90, y: 120, w: 560, h: 300, values: HIST.map(function (h) { return h.L; }), labels: HIST.map(function (h, i) { return i === 0 ? 'start' : 'step ' + i; }), max: 0.8, tone: 'orange', hl: 0, hlTone: 'orange', digits: 4, label: 'loss after each update' }),
            S.box({ key: 'ptab', x: 700, y: 140, w: 250, h: 230, tone: 'green', mono: true, size: 14, label: 'prediction p',
              text: HIST.map(function (h, i) { return (i === 0 ? 'start ' : 'step ' + i) + '   ' + f(h.p, 4); }).join('\n') })
          ];
        }
      },
      {
        chapter: 'Gradient descent',
        title: 'Why the steps shrink',
        text: '<p>Look at the gradient\'s starting point, <code>p − y</code>. As p climbs towards 1, the gap shrinks, so the gradient shrinks, so each step shrinks.</p>' +
          '<p>Gradient descent automatically takes big steps when it is far from good and small, careful ones as it gets close. Nobody programmed that; it falls out of the slope getting flatter.</p>' +
          '<div class="note warn">With a single training example and y = 1, this loss never reaches a bottom: pushing p closer and closer to 1 always helps a little. Real training data contains many examples pulling the weights in different directions, and the loss settles where they balance. That is why the next chapter uses a bowl that has a real minimum.</div>',
        scene: function () {
          return [title('|p − y| shrinks, so the steps shrink'),
            S.bars({ key: 'lb', x: 90, y: 120, w: 400, h: 300, values: HIST.map(function (h) { return h.L; }), labels: HIST.map(function (h, i) { return i === 0 ? 'start' : 's' + i; }), max: 0.8, tone: 'orange', digits: 3, label: 'loss', dim: true }),
            S.bars({ key: 'gb', x: 550, y: 120, w: 400, h: 300, values: HIST.map(function (h) { return Math.abs(h.g); }), labels: HIST.map(function (h, i) { return i === 0 ? 'start' : 's' + i; }), max: 0.8, tone: 'purple', digits: 3, label: 'size of the gradient |p − y|' }),
            caption('Flatter slope → smaller step. The learning rate stayed 0.5 the whole time.', 490)
          ];
        }
      },

      /* ============ chapter 5: learning rate ============ */
      {
        chapter: 'Learning rate',
        title: 'A bowl with a bottom',
        text: '<p>To see what the learning rate does, use the simplest possible loss with a real minimum: a bowl.</p>' +
          '<div class="formula">L(θ) = (θ − 2)²      ∂L/∂θ = 2(θ − 2)</div>' +
          '<p>The bottom is at θ = 2 (loss 0). We start at <span class="c-accent">θ = −1</span>, where L = 9 and the slope is 2 × (−3) = −6.</p>' +
          '<p>Same update rule as before: <code>θ ← θ − η · 2(θ − 2)</code>. Only η will change.</p>',
        scene: function () {
          return [title('L(θ) = (θ − 2)², start at θ = −1'), C5.el('c5', C5_HTML), dot('tp0', C5.sx(BOWL_START), C5.sy(bowl(BOWL_START)), 'accent', { glow: true }),
            S.text({ key: 'minl', x: C5.sx(2), y: C5.sy(0) - 28, anchor: 'bottom', text: 'minimum', size: 13, bold: true, tone: 'green', allowOverlap: true }),
            S.box({ key: 'trtab', x: 640, y: 150, w: 320, h: 200, tone: 'neutral', mono: true, size: 14, label: 'where θ lands', text: 'step 0:  θ = −1.000\n\n(no steps yet)' })
          ];
        }
      },
      {
        chapter: 'Learning rate',
        title: 'η = 0.1: steady but slow',
        text: (function () {
          var t = traj(0.1, NT);
          return '<p>With η = 0.1, the first step is <code>−1 − 0.1 × (−6) = ' + f(t[1], 2) + '</code>. Each step closes 20% of the remaining distance to the bottom.</p>' +
            '<p>After 6 steps θ = ' + f(t[NT], 3) + '. Safe, steady progress — but it would take dozens more steps to arrive. ' +
            'On a real model, "slow" means days of extra GPU time.</p>';
        })(),
        scene: function () {
          var tr = bowlTrail(0.1);
          return [title('η = 0.1 — small steps', 'neutral'), C5.el('c5', C5_HTML), trailTable(tr)].concat(tr.els);
        }
      },
      {
        chapter: 'Learning rate',
        title: 'η = 0.5: one perfect jump',
        text: '<p>With η = 0.5: <code>−1 − 0.5 × (−6) = 2</code>. Straight to the bottom in one step, and it stays there because the slope at the bottom is 0.</p>' +
          '<p>This is a special case of this particular bowl — on real losses there is no magic η that lands perfectly. But it shows the goal: the biggest step that does not overshoot.</p>',
        scene: function () {
          var tr = bowlTrail(0.5);
          return [title('η = 0.5 — straight to the minimum', 'green'), C5.el('c5', C5_HTML), trailTable(tr)].concat(tr.els);
        }
      },
      {
        chapter: 'Learning rate',
        title: 'η = 0.9: overshooting',
        text: (function () {
          var t = traj(0.9, NT);
          return '<p>With η = 0.9 the first step jumps <i>past</i> the bottom: <code>−1 − 0.9 × (−6) = ' + f(t[1], 2) + '</code>. On the other side the slope is positive, so it jumps back, and so on.</p>' +
            '<p>It zig-zags across the valley and only slowly settles (θ = ' + f(t[NT], 3) + ' after 6 steps). Too big a step wastes effort bouncing.</p>';
        })(),
        scene: function () {
          var tr = bowlTrail(0.9);
          return [title('η = 0.9 — bouncing across the valley', 'orange'), C5.el('c5', C5_HTML), trailTable(tr)].concat(tr.els);
        }
      },
      {
        chapter: 'Learning rate',
        title: 'η = 1.1: divergence',
        text: (function () {
          var t = traj(1.1, NT);
          return '<p>With η = 1.1 each jump lands <b>further</b> from the bottom than it started: θ goes −1 → ' + f(t[1], 2) + ' → ' + f(t[2], 2) + ' → ' + f(t[3], 2) + '… and the loss grows instead of shrinking.</p>' +
            '<p>This is <b>divergence</b>, and in a real network it shows up as the loss suddenly shooting up and then printing <code>nan</code>.</p>' +
            '<div class="note scale">Real LLMs use learning rates around 1e-4 to 3e-4, with a <b>warm-up</b> (start tiny, ramp up over the first few thousand steps) and a <b>decay</b> towards the end. Picking the learning rate is one of the most important — and most fiddly — decisions in training.</div>';
        })(),
        scene: function () {
          var tr = bowlTrail(1.1);
          return [title('η = 1.1 — every step makes it worse', 'red'), C5.el('c5', C5_HTML), trailTable(tr)].concat(tr.els);
        }
      },
      {
        chapter: 'Learning rate',
        title: 'Try it yourself',
        text: '<p>Drag the slider to set η, and watch the six steps redraw.</p>' +
          '<ul><li>Below 0.5: creeps towards the bottom from one side.</li><li>Exactly 0.5: one jump.</li><li>0.5 to 1: overshoots and zig-zags, but still converges.</li><li>Above 1: diverges.</li></ul>' +
          '<p>On this bowl the boundaries are exact because every step multiplies the distance to the minimum by <code>(1 − 2η)</code>. Real losses are bumpier, but the three behaviours — too slow, about right, unstable — are exactly what you see when tuning a real model.</p>',
        scene: function (S, ctx) {
          var eta = ctx.state.eta == null ? 0.3 : ctx.state.eta;
          var tr = bowlTrail(eta);
          var verdict = eta > 1 ? 'diverges' : eta === 0.5 ? 'one jump' : eta > 0.5 ? 'overshoots, converges' : 'creeps in';
          return [title('η = ' + eta.toFixed(2) + ' — ' + verdict, eta > 1 ? 'red' : 'neutral'), C5.el('c5', C5_HTML), trailTable(tr),
            S.html({ key: 'ui', x: 640, y: 390, w: 320, h: 80,
              html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">learning rate η = <span id="ev">0.30</span></div>' +
                '<input id="es" type="range" min="0.02" max="1.12" step="0.02" value="0.3" style="width:100%">' +
                '<div style="font-size:11.5px;color:var(--muted);margin-top:3px">small = slow · 0.5 = perfect · &gt; 1 = diverges</div>' })
          ].concat(tr.els);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#es'), out = el.querySelector('#ev');
          if (!s) return;
          var v = ctx.state.eta == null ? 0.3 : ctx.state.eta;
          s.value = String(v); out.textContent = v.toFixed(2);
          function onInput() { ctx.state.eta = Math.round(parseFloat(s.value) * 100) / 100; out.textContent = ctx.state.eta.toFixed(2); ctx.refresh(); }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },

      /* ============ chapter 6: real training ============ */
      {
        chapter: 'Real training',
        title: 'Many examples: average the loss',
        text: '<p>So far: one example. Real training data has millions. The loss for the whole model is the <b>average</b> loss over the examples, and so the gradient is the average of the per-example gradients.</p>' +
          '<p>Computing that over all the data before every single step would be far too slow. So each step uses a random <span class="term">mini-batch</span> — say 32 or 1,024 examples — and averages over just those. ' +
          'That is <span class="term">SGD</span>, stochastic gradient descent.</p>' +
          '<p>The batch gradient is a noisy estimate of the true one, but it is cheap, and the noise averages out over many steps. One pass through all the data is an <span class="term">epoch</span>.</p>' +
          '<div class="note scale">An LLM\'s "example" is one next-token prediction. A batch for a large model holds millions of tokens, and pre-training runs for hundreds of thousands of steps.</div>',
        code: 'for xb, yb in loader:           # mini-batches of, say, 32 examples\n    p = model(xb)\n    loss = loss_fn(p, yb)       # mean over the 32\n    ...',
        scene: function () {
          var ex = [], i;
          for (i = 0; i < 6; i++) ex.push(S.box({ key: 'ex' + i, x: 70 + i * 82, y: 160, w: 70, h: 54, tone: i < 3 ? 'accent' : 'muted', mono: true, size: 13, text: 'ex ' + (i + 1), dim: i >= 3 }));
          return [title('Average over a mini-batch, then step')].concat(ex, [
            S.text({ key: 'more', x: 575, y: 187, anchor: 'left', text: '… millions more', size: 14, tone: 'muted', italic: true }),
            S.region({ key: 'batch', x: 56, y: 130, w: 254, h: 104, title: 'mini-batch (3 here)', tone: 'orange' }),
            S.box({ key: 'avg', x: 90, y: 300, w: 400, h: 70, tone: 'orange', mono: true, size: 15, text: 'L = (L₁ + L₂ + L₃) / 3\n∇L = average of the 3 gradients' }),
            S.arrow({ key: 'aav', from: 'batch@bottom', to: 'avg@top', tone: 'orange' }),
            S.box({ key: 'upd', x: 600, y: 300, w: 330, h: 70, tone: 'purple', mono: true, size: 15, text: 'θ ← θ − η · ∇L', label: 'update' }),
            S.arrow({ key: 'aup', from: 'avg', to: 'upd', tone: 'muted', flow: true }),
            caption('Next step: a different random batch. After every example has been seen once, that is one epoch.', 460)
          ]);
        }
      },
      {
        chapter: 'Real training',
        title: 'Smarter steps: momentum and Adam',
        text: '<p>Plain gradient descent uses the same η for every parameter and forgets the past. Two improvements are almost universal:</p>' +
          '<ul><li><b>Momentum</b> keeps a running average of recent gradients, like a ball rolling downhill. It powers through small bumps and damps the zig-zag you saw at η = 0.9.</li>' +
          '<li><b>Per-parameter step sizes</b>: parameters whose gradients are consistently large get smaller steps, and rarely-updated ones get bigger steps.</li></ul>' +
          '<p><span class="term">Adam</span> (and its variant AdamW) combines both, and is what nearly every LLM is trained with.</p>' +
          '<div class="note warn">Fancier optimizers change <i>how</i> the step is taken, not <i>what</i> it is based on. They all still need the gradient — and getting that gradient for billions of parameters is the job of backpropagation, next lesson.</div>',
        scene: function () {
          return [title('Same gradient, smarter step'),
            S.box({ key: 'o1', x: 70, y: 140, w: 270, h: 150, tone: 'neutral', size: 14, label: 'SGD', text: 'θ ← θ − η · ∇L\n\none fixed step size,\nno memory' }),
            S.box({ key: 'o2', x: 365, y: 140, w: 270, h: 150, tone: 'neutral', size: 14, label: 'SGD + momentum', text: 'v ← 0.9·v + ∇L\nθ ← θ − η · v\n\nremembers the direction' }),
            S.box({ key: 'o3', x: 660, y: 140, w: 270, h: 150, tone: 'purple', size: 14, label: 'Adam / AdamW', text: 'momentum\n+ per-parameter step size\n\nthe LLM default', glow: true }),
            S.box({ key: 'gin', x: 350, y: 380, w: 300, h: 60, tone: 'orange', mono: true, bold: true, size: 16, text: '∇L  (from backprop)' }),
            S.arrow({ key: 'g1', from: 'gin@top', to: 'o1@bottom', tone: 'orange', dashed: true }),
            S.arrow({ key: 'g2', from: 'gin@top', to: 'o2@bottom', tone: 'orange', dashed: true }),
            S.arrow({ key: 'g3', from: 'gin@top', to: 'o3@bottom', tone: 'orange', dashed: true })
          ];
        }
      },
      {
        chapter: 'Real training',
        title: 'Our neuron, trained in PyTorch',
        text: '<p>Here is everything from this lesson in real PyTorch, for our exact neuron.</p>' +
          '<ul><li>Line 4: <code>requires_grad=True</code> asks PyTorch to track these as parameters.</li>' +
          '<li>Line 9: binary cross-entropy, 0.6444 on the first pass.</li>' +
          '<li>Line 10: <code>backward()</code> fills <code>w.grad</code> with <code>[−0.475, −0.950]</code> and <code>b.grad</code> with <code>−0.475</code> — the numbers from chapter 3.</li>' +
          '<li>Line 11: the SGD optimizer does <code>θ ← θ − 0.5 · ∇L</code>.</li></ul>' +
          '<p>Swap <code>SGD</code> for <code>AdamW</code> and the neuron for a transformer, and this is the skeleton of LLM training.</p>',
        scene: function () {
          return [title('The whole lesson in 12 lines'),
            S.code({ key: 'code', x: 90, y: 100, w: 600, h: 330, title: 'train_neuron.py', lang: 'py', hl: [9, 10, 11], size: 14,
              code: 'import torch\nimport torch.nn.functional as F\nx = torch.tensor([1.0, 2.0]); y = torch.tensor(1.0)\nw = torch.tensor([0.5, -0.25], requires_grad=True)\nb = torch.tensor(0.1, requires_grad=True)\nopt = torch.optim.SGD([w, b], lr=0.5)\nfor step in range(6):\n    p = torch.sigmoid(w @ x + b)        # forward\n    loss = F.binary_cross_entropy(p, y)  # 0.6444, 0.1969, ...\n    loss.backward()                      # gradients\n    opt.step()                           # θ ← θ − η∇L\n    opt.zero_grad()' }),
            S.box({ key: 'outp', x: 720, y: 130, w: 240, h: 190, tone: 'green', mono: true, size: 14, label: 'printed loss',
              text: HIST.map(function (h, i) { return 'step ' + i + ': ' + f(h.L, 4); }).join('\n') })
          ];
        }
      }
    ],

    summary: [
      'A <b>loss</b> is one number for how wrong a prediction is: 0 is perfect, bigger is worse. Training means making it smaller.',
      '<b>Cross-entropy</b> = −ln(probability given to the right answer). Our neuron: −ln(0.525) = 0.644. It explodes when the model is confidently wrong, and it is the loss every LLM trains on.',
      'The <b>gradient</b> is the slope of the loss with respect to every parameter. For sigmoid + cross-entropy, ∂L/∂z = p − y, giving ∇L = [−0.475, −0.950, −0.475].',
      '<b>Gradient descent</b>: θ ← θ − η·∇L. One step with η = 0.5 moved the weights to [0.7375, 0.225, 0.3375] and dropped the loss from 0.644 to 0.197.',
      'The <b>learning rate</b> η sets the step size: too small is slow, too big overshoots, and past a threshold training diverges.',
      'Real training averages gradients over <b>mini-batches</b> and uses optimizers like <b>Adam</b> — but all of them need the gradient, which backpropagation provides.'
    ],

    quiz: [
      {
        q: 'The right answer is "yes" (y = 1). Model A predicts p = 0.9, model B predicts p = 0.1. Which has the larger cross-entropy loss, and roughly what is it?',
        options: ['A, about 2.3', 'B, about 2.3', 'B, about 0.81', 'They are equal, because both are 0.4 away from 0.5'],
        answer: 1,
        why: 'Cross-entropy is −ln(p of the right answer). A gave the right answer 0.9 → −ln 0.9 ≈ 0.105. B gave it 0.1 → −ln 0.1 ≈ 2.303. (0.81 is B\'s squared error, (1 − 0.1)².)'
      },
      {
        q: 'A parameter\'s derivative ∂L/∂w is +0.8. What does gradient descent do to w?',
        options: ['Increases it, because the derivative is positive', 'Decreases it, because a positive slope means increasing w would increase the loss', 'Leaves it alone until the derivative is 0', 'Sets it to 0.8'],
        answer: 1,
        why: 'The update is w ← w − η·(+0.8), so w goes down. A positive slope means uphill is to the right, so downhill is to the left.'
      },
      {
        q: 'In our neuron, why is ∂L/∂w₂ (−0.950) twice ∂L/∂w₁ (−0.475)?',
        options: ['Because w₂ is negative', 'Because w₂ multiplies the input x₂ = 2, so nudging w₂ moves z twice as much as nudging w₁', 'Because the learning rate is 0.5', 'Because the bias is added after w₂'],
        answer: 1,
        why: 'Each weight\'s slope is (p − y) × its input. The shared factor p − y = −0.475 is multiplied by x₁ = 1 for w₁ and by x₂ = 2 for w₂.'
      },
      {
        q: 'Training loss goes 2.1, 1.7, 3.9, 12.4, nan. What is the most likely fix?',
        options: ['Raise the learning rate so it escapes faster', 'Lower the learning rate — the steps are overshooting and diverging', 'Switch from cross-entropy to squared error', 'Train for more epochs'],
        answer: 1,
        why: 'Loss that grows and then becomes nan is the signature of divergence: each step overshoots further than the last, exactly like η = 1.1 on the bowl. A smaller η (or warm-up) is the usual fix.'
      },
      {
        q: 'What does an LLM\'s pre-training loss actually measure?',
        options: ['How many words of the output are spelled correctly', 'The average of −ln(probability the model gave to the true next token)', 'The squared distance between output and target embeddings', 'The number of training steps taken'],
        answer: 1,
        why: 'It is cross-entropy over the vocabulary, averaged over every next-token prediction in the batch — exactly the "mat" example: −ln(0.4754) = 0.7436.'
      }
    ]
  });
})();
